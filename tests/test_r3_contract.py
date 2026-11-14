"""R3 实验配置与舍入模型回归；不冒充 NPU 性能结果。"""

import hashlib
import json
from pathlib import Path

import pytest
import torch

import kernel
from benchmark_r3 import accuracy, configure
from build_solution import build_solution, configure_source
from reference import chunk_state_fwd_reference


ROOT = Path(__file__).resolve().parents[6]


def sample():
    return (
        torch.ones(1, 1, 1, dtype=torch.bfloat16),
        torch.full((1, 1, 1), 1.5, dtype=torch.bfloat16),
        torch.tensor([[[1.003]]]),
        torch.zeros(1, 1, 1),
        1,
        torch.tensor([0, 1], dtype=torch.int32),
    )


def test_empty_guard_has_independent_stores_and_no_accumulator_result_merge():
    import ast

    tree = ast.parse(Path(kernel.__file__).read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_chunk_state_fwd_kernel"
    )
    guard = next(
        node
        for node in function.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "length"
    )
    assert guard is function.body[-1]
    assert guard.orelse
    for branch in (guard.body, guard.orelse):
        assert any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "tl"
            and node.func.attr == "store"
            for statement in branch
            for node in ast.walk(statement)
        )
    assert not any(
        isinstance(node, ast.Name) and node.id == "acc"
        for statement in guard.body
        for node in ast.walk(statement)
    )


@pytest.mark.parametrize(
    "precision,dtype",
    [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)],
)
def test_explicit_dot_rounding_model(precision, dtype):
    arguments = sample()
    output = chunk_state_fwd_reference(
        *arguments, semantics="competition", dot_precision=precision
    )
    weighted = (arguments[1].float() * arguments[2].flatten()[0]).to(dtype).float()
    assert output.dtype == torch.float32
    torch.testing.assert_close(output.flatten(), weighted.flatten(), rtol=0, atol=0)


@pytest.mark.parametrize("precision,mode", [("fp32", 0), ("bf16", 1), ("fp16", 2)])
def test_host_passes_the_requested_dot_mode(monkeypatch, precision, mode):
    calls = []

    class Recorder:
        def __getitem__(self, grid):
            def launch(**kwargs):
                calls.append(kwargs)
                kwargs["states_ptr"].zero_()

            return launch

    monkeypatch.setattr(kernel, "_require_backend", lambda device: None)
    monkeypatch.setattr(kernel, "_chunk_state_fwd_kernel", Recorder())
    output = kernel.chunk_state_fwd(
        *sample(), semantics="competition", dot_precision=precision
    )
    assert calls[0]["DOT_MODE"] == mode
    assert output.dtype == torch.float32


@pytest.mark.parametrize("precision", ["bf16", "fp16", "bad"])
def test_legacy_does_not_silently_enable_mixed_dot(precision):
    with pytest.raises(ValueError):
        kernel.chunk_state_fwd(*sample(), dot_precision=precision)
    with pytest.raises(ValueError):
        chunk_state_fwd_reference(*sample(), dot_precision=precision)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_fp64_oracle_rejects_a_conflicting_low_precision_mode(precision):
    with pytest.raises(ValueError, match="mathematical"):
        chunk_state_fwd_reference(
            *sample(),
            semantics="competition",
            mathematical=True,
            dot_precision=precision,
        )


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("blocks", [(64, 64, 32), (64, 128, 32)])
def test_candidate_manifest_configuration_is_reproducible(tmp_path, precision, blocks):
    source = Path(kernel.__file__).read_text(encoding="utf-8")
    path = build_solution(
        tmp_path / "candidate.json", dot_precision=precision, block_sizes=blocks
    )
    actual = json.loads(path.read_text(encoding="utf-8"))["sources"][0]["content"]
    assert actual == configure_source(source, precision, blocks)
    assert actual == configure(source, precision, blocks)
    assert 'RUN_DOT_PRECISION = "' + precision + '"' in actual
    assert "RUN_BLOCK_SIZES = " + str(blocks) in actual
    assert Path(kernel.__file__).read_text(encoding="utf-8") == source


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dot_precision": "bad"},
        {"block_sizes": (64, 33, 32)},
        {"block_sizes": (True, 64, 32)},
    ],
)
def test_invalid_candidate_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        configure_source(Path(kernel.__file__).read_text(encoding="utf-8"), **kwargs)


def test_frozen_r2_packet_is_not_modified():
    path = ROOT / ".narrafork/artifacts/chunk-state-solution-r2.json"
    if not path.is_file():
        pytest.skip("Frozen local experiment packet not present")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "467dcea62b17687a39aabfb276718b8815fc5155953bb906cdfcf8cb2b0de478"
    )
    # 生产默认必须对应已通过真实 NPU 验收的完整精度版本。
    # R7 静态 K + constexpr 步长 + X_TRANS：14/14 真机正确性，公开两例设备对照。
    # 历史平台50.26分属于7f6b7285；当前源码尚未提交官方评分。
    assert kernel.RUN_DOT_PRECISION == "fp32"
    assert kernel.RUN_BLOCK_SIZES == (64, 128, 32)
    assert (
        hashlib.sha256(
            Path(kernel.__file__).read_text(encoding="utf-8").encode()
        ).hexdigest()
        == "b9f61576d8a31e17a8753ab129272c580cd01623394ec237903f1b88efa8caf6"
    )


@pytest.mark.parametrize("kind", ["shape", "dtype", "nan", "wrong_value"])
def test_benchmark_guard_cannot_accept_invalid_outputs(kind):
    expected = torch.ones(2, dtype=torch.float32)
    actual = expected.clone()
    if kind == "shape":
        actual = actual[:1]
    elif kind == "dtype":
        actual = actual.bfloat16()
    elif kind == "nan":
        actual[0] = float("nan")
    else:
        actual.fill_(9)
    with pytest.raises((AssertionError, TypeError)):
        accuracy(
            actual, expected, torch.device("cpu"), {"max_atol": 0.05, "max_rtol": 0.05}
        )


def test_configuration_refactor_reproduces_the_measured_selected_source():
    base_path = ROOT / ".narrafork/artifacts/chunk-state-solution-r3b-base.json"
    if not base_path.is_file():
        pytest.skip("Frozen experiment base is not present")
    base = json.loads(base_path.read_text(encoding="utf-8"))["sources"][0]["content"]
    generated = configure(base, "fp32", (64, 128, 32))
    assert (
        hashlib.sha256(generated.encode()).hexdigest()
        == "0267bf201d47b9b4832a50ab46cac65a7462f15db7904733fa79e7256ff1e1da"
    )
    # 该用例校验 R3b 快照能否重现当时实测选定的源码；合入 X_TRANS 后
    # 生产已前进，故与冻结归档比对，而不是与活的生产文件比对。
    frozen = ROOT / ".narrafork/artifacts/chunk-state-solution.json"
    assert generated == json.loads(frozen.read_text(encoding="utf-8"))["sources"][0][
        "content"
    ]


def test_benchmark_logs_actual_matching_fields():
    tensor = torch.tensor([1.0, -2.0], dtype=torch.float32)
    report = accuracy(
        tensor.clone(),
        tensor,
        torch.device("cpu"),
        {"max_atol": 0.05, "max_rtol": 0.05},
    )
    assert report == {
        "matched_ratio": 1.0,
        "max_abs_error": 0.0,
        "required_matched_ratio": 0.99,
    }
