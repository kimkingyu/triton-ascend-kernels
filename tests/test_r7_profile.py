"""CPU/mocks only: device-profile acceptance never relies on an event result."""

import csv
import importlib.util
import json
from contextlib import nullcontext
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import profile_r7_candidates as profile

WORKLOADS = [dict(uuid="one", tolerance=dict(max_atol=0.05, max_rtol=0.05),
    axes=dict(seqlen=256, nheads=128, headdim=64, ngroups=8, dstate=128,
              chunk_size=256, nchunks=1, tail_len=256))]


def test_cli_defaults_and_core_alias():
    args = profile.parse_args(["--candidate-dir", "c", "--output", "result.csv"])
    assert args.tags == ("baseline", "vector_fp32", "x_trans")
    assert args.cases == profile.DEFAULT_CASES and len(args.cases) == 7
    assert (args.iterations, args.warmup, args.rounds, args.device) == (10, 3, 2, "npu")
    assert args.profile_dir == Path("result_profiles")
    args = profile.parse_args(["--candidate-dir", "c", "--output", "result.csv", "--cases", "core", "--tags", "x_trans,baseline", "--device", "npu:1"])
    assert args.cases == profile.CORE_CASES and args.tags == ("baseline", "x_trans")


@pytest.mark.parametrize("extra", [
    ["--iterations", "0"], ["--iterations", "101"], ["--warmup", "-1"],
    ["--rounds", "0"], ["--rounds", "4"], ["--tags", "vector_fp32"],
    ["--tags", "baseline,baseline"], ["--cases", "a,,b"],
    ["--cases", "../outside"], ["--cases", "core,chunk_size_8"],
    ["--device", "cpu"], ["--output", "out.json"],
])
def test_cli_is_bounded_and_rejects_invalid_names(extra):
    with pytest.raises(SystemExit):
        profile.parse_args(["--candidate-dir", "c", "--output", "out.csv", *extra])


def test_default_cases_have_realistic_small_chunk_axes_and_actual_names():
    cases = profile.case_specs(WORKLOADS)
    assert [spec["name"] for spec in cases] == list(profile.DEFAULT_CASES)
    assert len(cases) == 7
    for spec in cases[:3]:
        assert spec["axes"] == dict(nheads=128, headdim=64, ngroups=8, dstate=128,
            nchunks=8, chunk_size=int(spec["name"].split("k")[-1]), tail_len=int(spec["name"].split("k")[-1]))
    assert all(spec["tolerances"] == [WORKLOADS[0]["tolerance"]] for spec in cases)
    assert profile.case_specs(WORKLOADS, ["tail_and_irregular_dims"])[0]["axes"]["chunk_size"] == 32
    assert profile.case_specs(WORKLOADS, ["chunk_size_32"])[0]["name"] == "chunk_size_32"


def test_explicit_public_cases_preserve_full_axes_and_own_tolerances():
    workloads = [
        dict(WORKLOADS[0], uuid="chunkstate-001"),
        dict(uuid="chunkstate-002", axes=dict(WORKLOADS[0]["axes"], seqlen=2048, nchunks=8),
             tolerance=dict(max_atol=0.01, max_rtol=0.02, required_matched_ratio=1.0)),
    ]
    args = profile.parse_args(["--candidate-dir", "c", "--output", "out.csv",
        "--cases", "public_chunkstate-001,public_chunkstate-002"])
    selected = profile.case_specs(workloads, args.cases)
    assert [spec["name"] for spec in selected] == list(args.cases)
    for spec, workload in zip(selected, workloads):
        assert spec["axes"] == workload["axes"]
        assert spec["tolerances"] == [workload["tolerance"]]
        assert (spec["axes"]["chunk_size"], spec["axes"]["nheads"], spec["axes"]["headdim"], spec["axes"]["dstate"]) == (256, 128, 64, 128)
    defaults = profile.case_specs(workloads)
    assert len(defaults) == 7 and not any(spec["name"].startswith("public_") for spec in defaults)


@pytest.mark.parametrize("name", ["nchunks0", "invalid_gqa_nondivisible", "all_inputs_noncontiguous", "unknown"])
def test_empty_invalid_unknown_cases_are_not_profile_scores(name):
    with pytest.raises(ValueError):
        profile.case_specs(WORKLOADS, [name])


def make_profile_stub(trace_name="kernel_details.csv", duration=0.012):
    def stub(fn, inputs, **kwargs):
        fn(*inputs)
        directory = Path(kwargs["profile_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / trace_name).write_text("Duration(us)\n120\n", encoding="utf-8")
        return SimpleNamespace(mean_ms=duration)
    return stub


def test_device_profile_uses_explicit_persistent_dir_and_reparses(tmp_path):
    calls = []
    def profiler(fn, inputs, **kwargs):
        calls.append((fn, inputs, kwargs))
        assert kwargs["warmup_runs"] == 3 and kwargs["iterations"] == 10 and kwargs["npu_id"] == 1
        directory = Path(kwargs["profile_dir"])
        (directory / "kernel_details.csv").write_text("Duration(us)\n120\n", encoding="utf-8")
        return SimpleNamespace(mean_ms=0.012)
    def parse(directory, iterations):
        calls.append((directory, iterations))
        assert Path(directory).is_dir() and iterations == 10
        return 0.012
    result = profile.verified_device_profile(lambda: None, (), tmp_path / "fresh", profiler, parse, npu_id=1)
    assert result["device_ms"] == 0.012 and len(calls) == 2
    assert Path(result["trace_dir"]).is_dir()
    assert Path(result["trace_files"]).is_file()


@pytest.mark.parametrize("parsed", [None, 0.0, -0.1, float("nan"), float("inf")])
def test_silent_event_fallback_or_invalid_parser_result_is_rejected(tmp_path, parsed):
    with pytest.raises(RuntimeError, match="rejecting event fallback"):
        profile.verified_device_profile(lambda: None, (), tmp_path / "trace", make_profile_stub(), lambda *args, **kwargs: parsed)
    assert (tmp_path / "trace/kernel_details.csv").is_file()


def test_event_result_without_device_csv_is_rejected(tmp_path):
    def event_fallback(*args, **kwargs):
        return SimpleNamespace(mean_ms=0.33)
    def parser(*args, **kwargs):
        pytest.fail("No CSV exists; do not accept even a spurious parser result")
    with pytest.raises(RuntimeError, match="No persisted device trace"):
        profile.verified_device_profile(lambda: None, (), tmp_path / "trace", event_fallback, parser)


def test_parser_exception_and_mixed_event_result_are_rejected(tmp_path):
    def broken_parse(*args, **kwargs):
        raise ValueError("bad Computing column")
    with pytest.raises(ValueError, match="bad Computing"):
        profile.verified_device_profile(lambda: None, (), tmp_path / "bad_parse", make_profile_stub(), broken_parse)
    with pytest.raises(RuntimeError, match="differs from persisted device trace"):
        profile.verified_device_profile(lambda: None, (), tmp_path / "mixed", make_profile_stub(duration=0.33), lambda *args, **kwargs: 0.012)


def test_existing_trace_directory_cannot_be_reused(tmp_path):
    with pytest.raises(ValueError, match="stale trace"):
        profile.verified_device_profile(lambda: None, (), tmp_path, lambda *args, **kwargs: pytest.fail("must not profile"), lambda *args, **kwargs: 1.0)


def test_actual_official_trace_parser_acceptance_and_none_rejection(tmp_path, monkeypatch):
    source = profile.runner.EVALUATOR_SRC / "npu_kernelbench/evaluator/performance.py"
    if not source.is_file():
        pytest.skip("Optional local official SDK source is absent")
    # Only load its pure CSV parser. No backend calls or hardware are exercised.
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    spec = importlib.util.spec_from_file_location("_r7_test_official_performance", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    result = profile.verified_device_profile(lambda: None, (), tmp_path / "valid", make_profile_stub(), module.parse_kernel_durations)
    assert result["device_ms"] == 0.012
    def malformed(*args, **kwargs):
        directory = Path(kwargs["profile_dir"])
        (directory / "step_trace_time.csv").write_text("Computing\nnot-a-number\n", encoding="utf-8")
        return SimpleNamespace(mean_ms=0.33)
    with pytest.raises(RuntimeError, match="rejecting event fallback"):
        profile.verified_device_profile(lambda: None, (), tmp_path / "invalid", malformed, module.parse_kernel_durations)


def test_round_speedup_and_signed_baseline_drift():
    row = profile.round_comparison(1.0, 1.2, 0.55)
    assert row["speedup"] == pytest.approx(2)
    assert row["baseline_drift_ratio"] == pytest.approx(1.2)
    assert row["baseline_drift_percent"] == pytest.approx(20)
    assert profile.round_comparison(1, 2, 1, identity=True)["speedup"] == 1
    with pytest.raises(ValueError):
        profile.round_comparison(1, float("nan"), 1)


def test_two_round_order_correctness_first_drift_and_summary():
    calls, emitted = [], []
    candidates = dict(baseline="B", vector_fp32="V", x_trans="X")
    specs = [dict(name="one", tolerances=[{}])]
    def check(module, spec, context):
        calls.append(("check", module))
        return {}
    def measure(module, spec, context, round_index, phase, tag):
        calls.append((round_index, phase, module))
        return dict(device_ms=1.0 if phase == "before" else 1.2 if phase == "after" else 0.55)
    rows = profile.run_profile_matrix(candidates, specs, lambda spec: None, check, measure, emit=emitted.append)
    assert rows == emitted
    assert calls == [("check", "B"), ("check", "V"), ("check", "X"),
        (1, "before", "B"), (1, "candidate", "V"), (1, "candidate", "X"), (1, "after", "B"), ("check", "B"),
        (2, "before", "B"), (2, "candidate", "X"), (2, "candidate", "V"), (2, "after", "B"), ("check", "B")]
    cases = [row for row in rows if row["kind"] == "case"]
    assert len(cases) == 3 and all(row["status"] == "PASS" for row in cases)
    assert cases[1]["speedup"] == pytest.approx(2)
    assert cases[1]["max_abs_baseline_drift_percent"] == pytest.approx(20)
    summaries = profile.summarize(rows, candidates, 1)
    assert summaries[1]["arithmetic_mean_speedup"] == pytest.approx(2)
    assert all(row["scope"] == "local_device_profile_not_official_score" for row in rows + summaries)


def test_failed_trace_does_not_disappear_and_suppresses_all_suite_averages():
    candidates = dict(baseline="B", vector_fp32="V", x_trans="X")
    specs = [dict(name="first", tolerances=[{}]), dict(name="second", tolerances=[{}])]
    def measure(module, spec, context, round_index, phase, tag):
        if module == "V" and spec["name"] == "first" and round_index == 1:
            raise RuntimeError("trace parser returned None")
        return dict(device_ms=1.0)
    rows = profile.run_profile_matrix(candidates, specs, lambda spec: None, lambda *args: {}, measure)
    failures = [row for row in rows if row["kind"] == "profile" and row["status"] == "ERROR"]
    assert len(failures) == 1 and "parser returned None" in failures[0]["error"]
    cases = [row for row in rows if row["kind"] == "case"]
    assert len(cases) == 6
    assert cases[1]["status"] == "FAIL" and "speedup" not in cases[1]
    assert cases[-2]["status"] == "PASS"  # Later candidate/case remains visible.
    summaries = profile.summarize(rows, candidates, 2)
    assert all("arithmetic_mean_speedup" not in row and not row["suite_passed"] for row in summaries)


@pytest.mark.parametrize("failure", ["prepare", "baseline", "candidate", "import"])
def test_failed_correctness_import_or_oracle_never_creates_invalid_score(failure):
    candidates = dict(baseline="B", vector_fp32=RuntimeError("import failure") if failure == "import" else "V", x_trans="X")
    measured, checked = [], []
    def prepare(spec):
        if failure == "prepare":
            raise RuntimeError("oracle failed")
    def check(module, spec, context):
        checked.append(module)
        if (failure == "baseline" and module == "B") or (failure == "candidate" and module == "V"):
            raise AssertionError("wrong output")
        return {}
    def measure(module, *args):
        measured.append(module)
        return dict(device_ms=1.0)
    rows = profile.run_profile_matrix(candidates, [dict(name="one", tolerances=[{}])], prepare, check, measure)
    assert len([row for row in rows if row["kind"] == "correctness" and not row.get("phase")]) == 3
    assert len([row for row in rows if row["kind"] == "case"]) == 3
    if failure in ("prepare", "baseline"):
        assert not measured
    else:
        assert "V" not in measured and "X" in measured
    assert all("arithmetic_mean_speedup" not in row for row in profile.summarize(rows, candidates, 1))


def test_baseline_after_failure_invalidates_whole_round():
    def measure(module, spec, context, index, phase, tag):
        if phase == "after":
            raise RuntimeError("missing baseline trace")
        return dict(device_ms=1.0)
    rows = profile.run_profile_matrix(dict(baseline="B", vector_fp32="V"), [dict(name="one", tolerances=[{}])], lambda spec: None, lambda *args: {}, measure)
    cases = [row for row in rows if row["kind"] == "case"]
    assert all(row["status"] == "FAIL" and "speedup" not in row for row in cases)
    assert all(row["status"] == "ERROR" for row in rows if row["kind"] == "round")


def test_baseline_nan_after_profiling_invalidates_relative_scores():
    baseline_checks = []
    def check(module, *args):
        if module == "B":
            baseline_checks.append(module)
            if len(baseline_checks) == 2:
                raise AssertionError("Non-finite baseline after profiling")
        return {}
    candidates = dict(baseline="B", vector_fp32="V")
    rows = profile.run_profile_matrix(candidates, [dict(name="one", tolerances=[{}])], lambda spec: None,
        check, lambda *args: dict(device_ms=1.0))
    unstable = [row for row in rows if row.get("phase") == "after_round" and row["status"] == "FAIL"]
    assert len(unstable) == 1 and "Non-finite" in unstable[0]["error"]
    assert all(row["status"] == "FAIL" and "speedup" not in row for row in rows if row["kind"] == "case")
    assert all("arithmetic_mean_speedup" not in row for row in profile.summarize(rows, candidates, 1))


def test_summary_arithmetic_mean_and_missing_cases():
    rows = [dict(kind="case", candidate="baseline", status="PASS", speedup=value) for value in (1, 9)]
    assert profile.summarize(rows, ["baseline"], 2)[0]["arithmetic_mean_speedup"] == 5
    assert "arithmetic_mean_speedup" not in profile.summarize(rows[:1], ["baseline"], 2)[0]
    assert not profile.summarize([], ["baseline"], 0)[0]["suite_passed"]


def test_actual_official_production_shape_inputs_and_cpu_oracle():
    import torch
    definition = profile.runner.TOPIC / "definition.json"
    if not definition.is_file():
        pytest.skip("Optional official definition fixture is absent")
    namespace = {}
    exec(json.loads(definition.read_text(encoding="utf-8"))["reference"], namespace)
    reference = SimpleNamespace(**namespace)
    for spec in profile.case_specs(WORKLOADS, profile.CORE_CASES):
        inputs, expected = profile.runner.prepare_case(reference, spec, torch.device("cpu"), torch)
        assert tuple(inputs["x"].shape) == (8 * spec["axes"]["chunk_size"], 128, 64)
        assert tuple(expected.shape) == (8, 128, 64, 128)
        assert bool(torch.isfinite(expected).all())


@pytest.mark.parametrize("failure", [None, "fallback", "output"])
def test_main_csv_complete_pipeline_and_fallback_exit_code(tmp_path, monkeypatch, failure):
    directory = tmp_path / "candidates"
    directory.mkdir()
    for tag in profile.DEFAULT_TAGS:
        (directory / (tag + ".py")).write_text("def run(): pass", encoding="utf-8")
    monkeypatch.setattr(profile.runner, "check_baseline", lambda path: profile.runner.BASELINE_SHA256)
    monkeypatch.setattr(profile.runner, "load_official", lambda args: (None, WORKLOADS, None, None, lambda paths: []))
    fake_torch = SimpleNamespace(no_grad=nullcontext)
    monkeypatch.setattr(profile.runner, "require_npu", lambda device: (fake_torch, SimpleNamespace(index=0)))
    monkeypatch.setattr(profile.runner, "load_candidate", lambda path: SimpleNamespace(run=lambda **inputs: path.stem))
    monkeypatch.setattr(profile.runner, "prepare_case", lambda *args: ({}, None))
    monkeypatch.setattr(profile.runner, "correctness_check", lambda *args: {})
    checked_outputs = []
    def check_output(actual, *args):
        checked_outputs.append(actual)
        assert actual in profile.DEFAULT_TAGS
        if failure == "output" and actual == "vector_fp32":
            raise AssertionError("Non-finite actual profiled output")
        return None, {}
    monkeypatch.setattr(profile.runner, "check_output", check_output)
    monkeypatch.setattr(profile.runner, "clone_inputs", lambda *args: {})
    def parse(directory, iterations):
        return None if failure == "fallback" and directory.endswith("candidate_vector_fp32") else 0.012
    monkeypatch.setattr(profile, "load_performance", lambda root: (make_profile_stub(), parse))
    output = tmp_path / "result.csv"
    result = profile.main(["--candidate-dir", str(directory), "--output", str(output), "--cases", "chunk_size_8"])
    assert result == int(failure is not None)
    assert len(checked_outputs) == (6 if failure == "fallback" else 8)
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    profiles = [row for row in rows if row["kind"] == "profile"]
    assert len(profiles) == 8
    assert all(Path(row["trace_dir"]).is_dir() for row in profiles)
    assert len(list((tmp_path / "result_profiles").rglob("kernel_details.csv"))) == 8
    summaries = [row for row in rows if row["kind"] == "summary"]
    assert len(summaries) == 3
    if failure is not None:
        assert all(not row["arithmetic_mean_speedup"] for row in summaries)
        assert len([row for row in profiles if row["status"] == "ERROR"]) == 2
    else:
        assert all(float(row["arithmetic_mean_speedup"]) == 1.0 for row in summaries)


def test_flat_bundle_profile_help_without_npu(tmp_path):
    for source in (Path(profile.__file__), Path(profile.runner.__file__), Path(profile.runner.regressions.__file__)):
        shutil.copyfile(source, tmp_path / source.name)
    result = subprocess.run([sys.executable, "-B", str(tmp_path / "profile_r7_candidates.py"), "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--profile-dir" in result.stdout and "--iterations" in result.stdout


def test_startup_failure_is_csv_error_nonzero_and_no_average(tmp_path):
    output = tmp_path / "result.csv"
    assert profile.main(["--candidate-dir", str(tmp_path / "missing"), "--output", str(output)]) == 1
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and all(row["status"] == "ERROR" for row in rows)
    assert all(not row["arithmetic_mean_speedup"] for row in rows)
