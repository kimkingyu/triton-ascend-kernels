"""正式评测契约回归；CPU oracle/调度替身不代表执行了 Triton。"""

import importlib.util
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import kernel
from build_solution import EXPECTED_ARGUMENTS, build_solution
from reference import chunk_state_fwd_reference


SOLUTION_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parents[6]


def make_competition_inputs(lengths=(4, 1, 3, 0, 2), chunk_size=4):
    generator = torch.Generator().manual_seed(381)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    tokens, heads, groups, hdim, dstate = cu[-1], 4, 2, 3, 5
    x = torch.randn(tokens, heads, hdim, generator=generator).bfloat16()
    b = torch.randn(tokens, groups, dstate, generator=generator).bfloat16()
    dt = torch.rand(heads, len(lengths), chunk_size, generator=generator) * 0.1
    da = torch.randn(heads, len(lengths), chunk_size, generator=generator) * 0.3
    return {
        "B": b,
        "x": x,
        "dt": dt,
        "dA_cumsum": da,
        "cu_chunk_seqlens": torch.tensor(cu, dtype=torch.int32),
        "chunk_size": chunk_size,
    }


def einsum_oracle(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    """按正式三项收缩公式独立计算，不调用被测 reference 的 matmul 路径。"""
    chunks = len(cu_chunk_seqlens) - 1
    heads, hdim, dstate = x.shape[1], x.shape[2], B.shape[2]
    out = torch.zeros(chunks, heads, hdim, dstate, dtype=torch.float32)
    ratio = heads // B.shape[1]
    for chunk in range(chunks):
        start, end = int(cu_chunk_seqlens[chunk]), int(cu_chunk_seqlens[chunk + 1])
        for head in range(heads):
            delta = (
                dA_cumsum[head, chunk, chunk_size - 1].float()
                - dA_cumsum[head, chunk, : end - start].float()
            )
            scale = (
                torch.exp(torch.minimum(delta, torch.zeros_like(delta)))
                * dt[head, chunk, : end - start].float()
            )
            out[chunk, head] = torch.einsum(
                "kd,k,kn->dn",
                x[start:end, head].float(),
                scale,
                B[start:end, head // ratio].float(),
            )
    return out


def reference_for(inputs, **kwargs):
    return chunk_state_fwd_reference(
        inputs["x"],
        inputs["B"],
        inputs["dt"],
        inputs["dA_cumsum"],
        inputs["chunk_size"],
        inputs["cu_chunk_seqlens"],
        semantics="competition",
        **kwargs,
    )


@pytest.mark.parametrize("lengths", [(4, 4), (4, 1), (4, 1, 3, 0, 2), (0,), ()])
def test_competition_reference_matches_independent_einsum(lengths):
    inputs = make_competition_inputs(lengths)
    actual = reference_for(inputs)
    expected = einsum_oracle(**inputs)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_positive_decay_is_clamped_and_negative_decay_is_not():
    x = torch.ones(2, 1, 1, dtype=torch.bfloat16)
    b = torch.ones_like(x)
    dt = torch.ones(1, 1, 2)
    da = torch.tensor([[[0.0, math.log(2)]]])
    cu = torch.tensor([0, 2], dtype=torch.int32)
    clamped = chunk_state_fwd_reference(x, b, dt, da, 2, cu, semantics="competition")
    legacy = chunk_state_fwd_reference(x, b, dt, da, 2, cu)
    assert clamped.item() == 2.0
    assert legacy.item() == 3.0
    reversed_da = da.flip(-1)
    negative = chunk_state_fwd_reference(
        x, b, dt, reversed_da, 2, cu, semantics="competition"
    )
    torch.testing.assert_close(negative, torch.full((1, 1, 1, 1), 1.5))


def test_formal_weighted_b_is_not_rounded_to_bfloat16():
    x = torch.ones(1, 1, 1, dtype=torch.bfloat16)
    b = torch.full_like(x, 1.5)
    dt = torch.tensor([[[1.003]]])
    da = torch.zeros_like(dt)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    actual = chunk_state_fwd_reference(x, b, dt, da, 1, cu, semantics="competition")
    expected = (b.float() * dt.flatten()[0]).reshape(1, 1, 1, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.item() != expected.bfloat16().float().item()


def test_run_argument_order_is_the_formal_positional_order():
    assert list(inspect.signature(kernel.run).parameters) == EXPECTED_ARGUMENTS


@pytest.mark.parametrize("as_list", [False, True])
def test_run_dispatches_competition_and_allocates_float32(monkeypatch, as_list):
    inputs = make_competition_inputs()
    expected = einsum_oracle(**inputs)
    calls = []

    class RecordingKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                calls.append((grid, kwargs))
                kwargs["states_ptr"].copy_(expected)

            return launch

    monkeypatch.setattr(kernel, "_require_backend", lambda device: None)
    monkeypatch.setattr(kernel, "_chunk_state_fwd_kernel", RecordingKernel())
    if as_list:
        inputs["cu_chunk_seqlens"] = inputs["cu_chunk_seqlens"].tolist()
    actual = kernel.run(*(inputs[name] for name in EXPECTED_ARGUMENTS))
    assert actual.dtype == torch.float32
    assert tuple(actual.shape) == (5, 4, 3, 5)
    assert len(calls) == 1
    assert calls[0][1]["COMPETITION_MODE"] is True
    assert calls[0][1]["cu_chunk_seqlens_ptr"].dtype == torch.int32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_run_does_not_fall_back_to_cpu_reference():
    with pytest.raises(RuntimeError, match="requires an NPU/CUDA"):
        kernel.run(**make_competition_inputs())


def test_run_rejects_batched_input():
    inputs = make_competition_inputs()
    inputs["x"] = inputs["x"].unsqueeze(0)
    with pytest.raises(ValueError, match="requires packed"):
        kernel.run(**inputs)


@pytest.mark.parametrize("semantics", ["", "invalid", "COMPETITION"])
def test_unknown_semantics_is_rejected(semantics):
    inputs = make_competition_inputs()
    arguments = (
        inputs["x"],
        inputs["B"],
        inputs["dt"],
        inputs["dA_cumsum"],
        inputs["chunk_size"],
        inputs["cu_chunk_seqlens"],
    )
    with pytest.raises(ValueError, match="semantics"):
        kernel.chunk_state_fwd(*arguments, semantics=semantics)
    with pytest.raises(ValueError, match="semantics"):
        chunk_state_fwd_reference(*arguments, semantics=semantics)


def test_competition_preallocated_output_must_be_float32():
    inputs = make_competition_inputs()
    states = torch.empty(5, 4, 3, 5, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="competition states"):
        reference_for(inputs, states=states)
    with pytest.raises(TypeError, match="competition states"):
        kernel.chunk_state_fwd(
            inputs["x"],
            inputs["B"],
            inputs["dt"],
            inputs["dA_cumsum"],
            inputs["chunk_size"],
            inputs["cu_chunk_seqlens"],
            states=states,
            semantics="competition",
        )


def test_solution_embeds_exact_production_source_without_reference(tmp_path):
    output = build_solution(tmp_path / "solution.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["author"] == "kingkingyu"
    assert payload["definition"] == "chunk_state_fwd_triton"
    assert payload["spec"] == {
        "languages": ["triton"],
        "target_hardware": ["ascend910b"],
        "entry_point": "kernel.py::run",
        "destination_passing_style": False,
    }
    assert payload["sources"] == [
        {
            "path": "kernel.py",
            "content": (SOLUTION_DIR / "kernel.py").read_text(encoding="utf-8"),
        }
    ]


def test_solution_overwrite_requires_explicit_opt_in(tmp_path):
    output = tmp_path / "solution.json"
    output.write_text("keep this", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_solution(output)
    assert output.read_text(encoding="utf-8") == "keep this"
    build_solution(output, overwrite=True)
    assert json.loads(output.read_text(encoding="utf-8"))["author"] == "kingkingyu"


def test_solution_rejects_missing_entry_and_wrong_extension(tmp_path):
    (tmp_path / "kernel.py").write_text("def wrong(): pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must define run"):
        build_solution(tmp_path / "solution.json", source_dir=tmp_path)
    with pytest.raises(ValueError, match="end with .json"):
        build_solution(tmp_path / "solution.txt")


def test_solution_imports_and_dispatches_without_sources_in_sys_path(tmp_path):
    output = build_solution(tmp_path / "solution.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "kernel.py").write_text(
        payload["sources"][0]["content"], encoding="utf-8"
    )
    # 匹配评测器 spec_from_file_location 加载；不添加 sources 至 sys.path。
    script = """
import importlib.util, pathlib, sys, torch
path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('isolated_solution', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert 'reference' not in sys.modules
x = torch.ones((1,1,1), dtype=torch.bfloat16)
b = x.clone()
dt = torch.ones((1,1,1))
da = torch.zeros_like(dt)
try:
    module.run(b, x, dt, da, [0,1], 1)
except RuntimeError as error:
    assert 'requires an NPU/CUDA' in str(error)
else:
    raise AssertionError('CPU execution must not be silently accepted')
calls = []
class RecordingKernel:
    def __getitem__(self, grid):
        def launch(**kwargs):
            calls.append(kwargs)
            kwargs['states_ptr'].zero_()
        return launch
module._require_backend = lambda device: None
module._chunk_state_fwd_kernel = RecordingKernel()
output = module.run(b, x, dt, da, [0,1], 1)
assert output.dtype == torch.float32 and tuple(output.shape) == (1,1,1,1)
assert calls[0]['COMPETITION_MODE'] is True
assert 'reference' not in sys.modules
print('isolated packaging/dispatch check only; not Triton execution')
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(sources / "kernel.py")],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "not Triton execution" in completed.stdout


def test_production_source_passes_official_ast_policy_when_available():
    policy = (
        WORKSPACE
        / ".narrafork/references/ascend-kernelgen-evaluator/npu-kernelbench/src/npu_kernelbench/evaluator/anti_hack.py"
    )
    if not policy.is_file():
        pytest.skip(
            "Official evaluator source not downloaded; AST policy check not performed"
        )
    name = "_official_ast_policy_contract_test"
    spec = importlib.util.spec_from_file_location(name, policy)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        assert module.run_ast_scan([SOLUTION_DIR / "kernel.py"]) == []
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("lengths", [(4, 4), (4, 1, 3, 0, 2)])
def test_npu_formal_entry_against_independent_einsum(npu_device, lengths):
    cpu_inputs = make_competition_inputs(lengths)
    expected = einsum_oracle(**cpu_inputs)
    device_inputs = {
        name: value.to(npu_device) if isinstance(value, torch.Tensor) else value
        for name, value in cpu_inputs.items()
    }
    actual = kernel.run(**device_inputs)
    torch.npu.synchronize()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)
