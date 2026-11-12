"""仅 CPU 桩测试：不把合成结果当成 NPU 回归证据。"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / "run_r4_regressions.py"
SPEC = importlib.util.spec_from_file_location("r4_driver_under_test", PATH)
r4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r4)

SOURCE = (
    'RUN_DOT_PRECISION = "fp32"\n'
    "RUN_BLOCK_SIZES = (64, 128, 32)\n"
    "def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):\n"
    "    raise AssertionError('candidate must not run on unavailable NPU')\n"
)


@pytest.fixture
def package(tmp_path):
    solution = tmp_path / "solution.json"
    definition = tmp_path / "definition.json"
    solution.write_text(
        json.dumps(
            {
                "spec": {"entry_point": "kernel.py::run"},
                "sources": [{"path": "kernel.py", "content": SOURCE}],
            }
        ),
        encoding="utf-8",
    )
    definition.write_text(
        json.dumps({"reference": "raise AssertionError('must not import')\n"}),
        encoding="utf-8",
    )
    return solution, definition, tmp_path / "report.json"


class CPUOfficialStub:
    """这里只测驱动数据流；生产 oracle 来自 definition.reference，不用本桩。"""

    def __init__(self):
        self.generated = None
        self.oracle_inputs = None
        self.oracle_calls = 0

    def make_custom_inputs(self, axes, device):
        c = axes.get("nchunks", 3)
        k = axes["chunk_size"]
        tail = axes.get("tail_len", k)
        lengths = [k] * max(0, c - 1) + ([tail] if c else [])
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        h, m, g, n = (
            axes["nheads"],
            axes["headdim"],
            axes["ngroups"],
            axes["dstate"],
        )
        self.generated = {
            "x": torch.ones(boundaries[-1], h, m, device=device),
            "B": torch.ones(boundaries[-1], g, n, device=device),
            "dt": torch.ones(h, c, k, device=device),
            "dA_cumsum": torch.zeros(h, c, k, device=device),
            "cu_chunk_seqlens": torch.tensor(
                boundaries, dtype=torch.int32, device=device
            ),
            "chunk_size": k,
        }
        return self.generated

    def run(self, **inputs):
        self.oracle_calls += 1
        self.oracle_inputs = inputs
        return stub_expected(inputs)


def stub_expected(inputs):
    """CPU 测试桩：每个 chunk 输出其长度，与生产算法无关。"""
    boundaries = inputs["cu_chunk_seqlens"]
    shape = (
        boundaries.numel() - 1,
        inputs["x"].shape[1],
        inputs["x"].shape[2],
        inputs["B"].shape[2],
    )
    lengths = (boundaries[1:] - boundaries[:-1]).to(torch.float32)
    return lengths.reshape(-1, 1, 1, 1).expand(shape).clone()


def cpu_candidate():
    def run(**inputs):
        return stub_expected(inputs)

    def chunk_state_fwd(x, B, dt, dA_cumsum, chunk_size, cu, states, **kwargs):
        states.copy_(
            stub_expected(
                {"x": x, "B": B, "cu_chunk_seqlens": cu, "chunk_size": chunk_size}
            )
        )
        return states

    return SimpleNamespace(
        run=run,
        chunk_state_fwd=chunk_state_fwd,
        RUN_DOT_PRECISION="fp32",
        RUN_BLOCK_SIZES=(64, 128, 32),
    )


def small_spec(name="tail_and_irregular_dims"):
    return next(spec for spec in r4.case_specs() if spec["name"] == name)


def test_fixed_case_set_and_r3_axes():
    specs = r4.case_specs()
    assert [spec["name"] for spec in specs] == [
        "varlen",
        "tail_and_irregular_dims",
        "empty_tail",
        "single_token",
        "chunk_size_8",
        "chunk_size_16",
        "chunk_size_32",
        "chunk_size_128",
        "nchunks0",
        "noncontiguous_seqlen_head",
        "grouped_B_shared",
        "grouped_B_per_head",
    ]
    assert specs[0]["axes"] == dict(
        nheads=128,
        headdim=64,
        ngroups=8,
        dstate=128,
        chunk_size=256,
        varlen_mode=1,
    )
    assert specs[1]["axes"]["tail_len"] == 5
    assert specs[2]["axes"]["tail_len"] == 0
    assert specs[3]["axes"]["chunk_size"] == 1
    specs[0]["axes"]["nheads"] = 0
    assert r4.case_specs()[0]["axes"]["nheads"] == 128


def test_cpu_oracle_is_separate_and_candidate_runs_twice():
    reference = CPUOfficialStub()
    candidate = cpu_candidate()
    calls = []
    original = candidate.run

    def run(**inputs):
        calls.append(inputs)
        assert reference.oracle_calls == 1
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                assert value.data_ptr() != reference.oracle_inputs[key].data_ptr()
                assert reference.oracle_inputs[key].device.type == "cpu"
        return original(**inputs)

    candidate.run = run
    row = r4.evaluate_case(
        candidate, reference, small_spec(), "cpu", torch, lambda: None
    )
    assert row["passed"], row
    assert len(calls) == 2
    assert calls[0]["x"] is calls[1]["x"]
    assert row["oracle"] == "definition.reference.run"
    assert row["metrics"]["deterministic_equal"]


@pytest.mark.parametrize(
    "name", [spec["name"] for spec in r4.case_specs() if spec["name"] != "varlen"]
)
def test_cpu_stub_exercises_each_small_case(name):
    reference = CPUOfficialStub()
    row = r4.evaluate_case(
        cpu_candidate(), reference, small_spec(name), "cpu", torch, lambda: None
    )
    assert row["passed"], row
    if name == "nchunks0":
        assert row["metrics"]["elements"] == 0
        assert reference.oracle_inputs["dt"].shape[1] == 0
        assert reference.oracle_inputs["cu_chunk_seqlens"].tolist() == [0]
    if name == "noncontiguous_seqlen_head":
        for key in ("x", "B"):
            value = reference.generated[key]
            strides = row["input_strides"][key]
            assert strides[-1] == 1
            assert strides[1] == 2 * value.shape[-1]
            assert strides[0] == 4 * value.shape[-2] * value.shape[-1]
    if name == "empty_tail":
        assert row["sentinel_prefills_verified"] == ["nan", "12345"]
        assert row["metrics"]["prefill_nan"]["empty_chunk_exact_zero"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_always_fails(bad):
    expected = torch.ones(100)
    actual = expected.clone()
    actual[0] = bad
    ok, _, issues = r4.compare_outputs(actual, expected, "cpu", (100,), torch)
    assert not ok
    assert "Non-finite" in " ".join(issues)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_wrong_dtype_fails(dtype):
    ok, _, issues = r4.compare_outputs(
        torch.ones(2, dtype=dtype), torch.ones(2), "cpu", (2,), torch
    )
    assert not ok
    assert "dtype" in " ".join(issues)


@pytest.mark.parametrize("actual", [None, {"states": 1}, torch.ones(3)])
def test_wrong_type_or_shape_fails(actual):
    assert not r4.compare_outputs(actual, torch.ones(2), "cpu", (2,), torch)[0]


def test_wrong_device_fails_without_accessing_accelerator():
    ok, _, issues = r4.compare_outputs(
        torch.ones(2), torch.ones(2), "cuda:0", (2,), torch
    )
    assert not ok
    assert "device" in " ".join(issues)


def test_public_tolerance_exact_gate_and_empty_output():
    expected = torch.zeros(100)
    actual = torch.full((100,), 0.05)
    assert r4.compare_outputs(actual, expected, "cpu", (100,), torch)[0]
    actual[0] = 0.051
    ok, metrics, _ = r4.compare_outputs(actual, expected, "cpu", (100,), torch)
    assert ok and metrics["matched_ratio"] == 0.99
    actual[1] = 0.051
    assert not r4.compare_outputs(actual, expected, "cpu", (100,), torch)[0]
    expected = torch.full((100,), 10.0)
    assert r4.compare_outputs(expected + 0.54, expected, "cpu", (100,), torch)[0]
    assert not r4.compare_outputs(expected + 0.56, expected, "cpu", (100,), torch)[0]
    ok, metrics, _ = r4.compare_outputs(
        torch.empty(0, 2), torch.empty(0, 2), "cpu", (0, 2), torch
    )
    assert ok and metrics["matched_ratio"] == 1.0


def test_nonfinite_oracle_is_not_allowed():
    assert not r4.compare_outputs(
        torch.zeros(1), torch.full((1,), float("nan")), "cpu", (1,), torch
    )[0]


def test_repeat_snapshot_catches_reused_buffer():
    candidate = cpu_candidate()
    cached = None

    def run(**inputs):
        nonlocal cached
        if cached is None:
            cached = stub_expected(inputs)
        else:
            cached.add_(0.001)
        return cached

    candidate.run = run
    row = r4.evaluate_case(
        candidate, CPUOfficialStub(), small_spec(), "cpu", torch, lambda: None
    )
    assert not row["passed"]
    assert not row["metrics"]["deterministic_equal"]


def test_empty_tail_requires_exact_zero_not_only_tolerance():
    candidate = cpu_candidate()
    original = candidate.chunk_state_fwd

    def poisoned(*args, **kwargs):
        original(*args, **kwargs)
        kwargs["states"][-1].fill_(0.001)

    candidate.chunk_state_fwd = poisoned
    row = r4.evaluate_case(
        candidate,
        CPUOfficialStub(),
        small_spec("empty_tail"),
        "cpu",
        torch,
        lambda: None,
    )
    assert not row["passed"]
    assert "exactly zero" in " ".join(row["issues"])


def test_case_exception_is_a_saved_failure():
    candidate = SimpleNamespace(run=lambda **kwargs: 1 / 0)
    row = r4.evaluate_case(
        candidate, CPUOfficialStub(), small_spec(), "cpu", torch, lambda: None
    )
    assert not row["passed"]
    assert row["error_type"] == "ZeroDivisionError"
    assert row["metrics"] == {}


def test_source_hash_and_fp32_constants(package):
    source, digest, constants = r4.read_source(package[0])
    assert source == SOURCE
    assert digest == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert constants["RUN_DOT_PRECISION"] == "fp32"
    assert r4.read_source(package[0], digest.upper())[1] == digest
    with pytest.raises(ValueError, match="SHA256"):
        r4.read_source(package[0], "0" * 64)


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data["sources"].append({"path": "other.py", "content": "pass"}),
        lambda data: data["sources"][0].update(path="../kernel.py"),
        lambda data: data["sources"][0].update(path="kernel.zip"),
        lambda data: data["sources"][0].update(content=SOURCE.replace("fp32", "bf16")),
        lambda data: data["sources"][0].update(content=SOURCE.replace("64,", "0,")),
        lambda data: data["sources"][0].update(
            content=SOURCE + 'RUN_DOT_PRECISION = "fp32"\n'
        ),
        lambda data: data["spec"].update(entry_point="other.py::run"),
    ],
)
def test_rejects_unapproved_package_source(package, change):
    payload = json.loads(package[0].read_text(encoding="utf-8"))
    change(payload)
    package[0].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        r4.read_source(package[0])


def test_importlib_loads_actual_temp_source_not_neighbor(tmp_path, monkeypatch):
    other = tmp_path / "neighbor"
    other.mkdir()
    (other / "kernel.py").write_text("ORIGIN = 'wrong'\n", encoding="utf-8")
    kernel = tmp_path / "kernel.py"
    kernel.write_text("ORIGIN = __file__\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(other))
    loaded = r4.load_module(kernel)
    assert Path(loaded.ORIGIN) == kernel


def test_torch_and_npu_are_lazy_imports(tmp_path):
    script = """
import builtins, importlib.util, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name in ('torch', 'torch_npu'):
        raise AssertionError('eager backend import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
spec = importlib.util.spec_from_file_location('isolated_r4', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert len(module.case_specs()) == 12
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(PATH)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_missing_backend_explicitly_unavailable(monkeypatch):
    original = r4.importlib.import_module

    def missing(name):
        if name == "torch_npu":
            raise ModuleNotFoundError("no torch_npu")
        return original(name)

    monkeypatch.setattr(r4.importlib, "import_module", missing)
    with pytest.raises(r4.NPUUnavailable, match="NOT_RUN.*NPU0 required"):
        r4.require_npu()


def test_unavailable_report_nonzero_and_no_candidate_import(package, monkeypatch):
    def unavailable():
        raise r4.NPUUnavailable("NOT_RUN: test has no NPU0")

    monkeypatch.setattr(r4, "require_npu", unavailable)
    assert (
        r4.main(
            [
                "--solution",
                str(package[0]),
                "--definition",
                str(package[1]),
                "--output",
                str(package[2]),
            ]
        )
        == 2
    )
    report = json.loads(package[2].read_text(encoding="utf-8"))
    assert report["state"] == "UNAVAILABLE"
    assert report["scope"] == r4.SCOPE
    assert report["suite_version"] == "r4-boundaries-v1"
    assert report["expected_case_names"] == [spec["name"] for spec in r4.case_specs()]
    assert report["source_sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert len(report["cases"]) == len(r4.case_specs())
    assert all(not case["passed"] for case in report["cases"])
    assert all(case["state"] == "NOT_RUN" for case in report["cases"])


def test_refuses_to_overwrite_output(package):
    package[2].write_text("keep existing report", encoding="utf-8")
    with pytest.raises(FileExistsError):
        r4.run_regressions(*package)
    assert package[2].read_text(encoding="utf-8") == "keep existing report"


def test_hash_failure_does_not_import_candidate_or_backend(package, monkeypatch):
    def forbidden():
        pytest.fail("Backend should not load when source hash mismatches")

    monkeypatch.setattr(r4, "require_npu", forbidden)
    report = r4.run_regressions(*package, expect_source_sha256="0" * 64)
    assert report["state"] == "FAILED"
    assert "SHA256" in " ".join(report["issues"])


def test_report_retains_exception_then_continues_all_cases(package, monkeypatch):
    # 纯 CPU 编排测试：替换底层评估，不伪造真实 NPU 通过报告。
    backend = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(r4, "require_npu", lambda: (backend, "cpu"))
    candidate = SimpleNamespace(RUN_DOT_PRECISION="fp32", RUN_BLOCK_SIZES=(64, 128, 32))
    loaded_paths = []

    def load(path):
        loaded_paths.append(path)
        return candidate

    monkeypatch.setattr(r4, "load_module", load)
    calls = []

    def evaluate(candidate, reference, spec, *args):
        # 每例执行前上一例已落盘。
        saved = json.loads(package[2].read_text(encoding="utf-8"))
        assert len(saved["cases"]) == len(calls)
        calls.append(spec["name"])
        return {
            "name": spec["name"],
            "passed": False,
            "metrics": {},
            "issues": ["synthetic CPU orchestration failure"],
            "error_type": "SyntheticFailure",
        }

    monkeypatch.setattr(r4, "evaluate_case", evaluate)
    report = r4.run_regressions(*package)
    assert report["state"] == "FAILED"
    assert calls == [spec["name"] for spec in r4.case_specs()]
    assert len(report["cases"]) == 12
    assert [path.name for path in loaded_paths] == [
        "_official_reference.py",
        "kernel.py",
    ]
    assert all(not path.exists() for path in loaded_paths)
    assert json.loads(package[2].read_text(encoding="utf-8")) == report
