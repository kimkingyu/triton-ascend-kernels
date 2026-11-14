"""R7 runner contract tests; CPU/mocks only, never require an NPU."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import run_r7_candidates as runner


WORKLOADS = [
    dict(uuid="one", axes={}, tolerance=dict(max_atol=0.05, max_rtol=0.05)),
    dict(uuid="two", axes={}, tolerance=dict(max_atol=0.01, max_rtol=0.02)),
]


def test_default_paths_support_shallow_flat_bundle_and_repository():
    for directory in (Path("/r7-flat"), Path("/opt/atomgit/r7-work-001")):
        root, topic, evaluator = runner.default_paths(directory)
        assert root == directory.resolve()
        assert topic == root / "topic"
        assert evaluator == root / "evaluator/src"
    root, topic, evaluator = runner.default_paths(runner.HERE)
    assert root == runner.ROOT
    assert topic == runner.TOPIC and evaluator == runner.EVALUATOR_SRC


def test_flat_bundle_help_runs_in_subprocess_without_npu(tmp_path):
    for source in (Path(runner.__file__), Path(runner.regressions.__file__)):
        shutil.copyfile(source, tmp_path / source.name)
    result = subprocess.run(
        [sys.executable, "-B", str(tmp_path / "run_r7_candidates.py"), "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--candidate-dir" in result.stdout and "--evaluator-src" in result.stdout
    assert not list(tmp_path.glob("*.csv"))


def test_cli_defaults_and_optional_flags():
    args = runner.parse_args(["--candidate-dir", "candidates", "--output", "out.csv"])
    assert (args.device, args.repeats, args.warmup) == ("npu", 7, 3)
    assert not args.correctness_only and not args.include_public
    args = runner.parse_args(["--candidate-dir", "c", "--output", "out.csv", "--correctness-only", "--include-public", "--device", "npu:2", "--warmup", "0"])
    assert args.correctness_only and args.include_public and args.warmup == 0


@pytest.mark.parametrize("extra", [
    ["--repeats", "0"], ["--repeats", "-1"], ["--warmup", "-1"],
    ["--device", "cpu"], ["--device", "npu:-1"], ["--output", "out.json"],
])
def test_cli_rejects_bad_parameters(extra):
    with pytest.raises(SystemExit):
        runner.parse_args(["--candidate-dir", "c", "--output", "out.csv", *extra])


def test_discovery_handles_both_layouts_and_duplicates(tmp_path):
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/kernel.py").write_text("def run(): pass")
    (tmp_path / "candidate.py").write_text("def run(): pass")
    (tmp_path / "_private.py").write_text("raise RuntimeError('not a candidate')")
    paths = runner.discover_candidates(tmp_path)
    assert list(paths) == ["baseline", "candidate"]
    assert paths["baseline"].name == "kernel.py"
    (tmp_path / "baseline.py").write_text("def run(): pass")
    with pytest.raises(ValueError, match="Ambiguous"):
        runner.discover_candidates(tmp_path)


def test_baseline_requires_full_frozen_hash(tmp_path):
    path = tmp_path / "baseline.py"
    path.write_text("# not frozen")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        runner.check_baseline(path)
    frozen = runner.ROOT / ".narrafork/artifacts/submission-r4-001/kernel.py"
    if frozen.is_file():
        assert runner.check_baseline(frozen) == runner.BASELINE_SHA256


def test_candidate_modules_are_independently_imported(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text("state = []\ndef run():\n    state.append(1)\n    return len(state)\n")
    first, second = runner.load_candidate(path), runner.load_candidate(path)
    assert first.__name__ != second.__name__
    assert first.run() == second.run() == 1
    assert first.run() == 2


def test_default_case_coverage_and_no_large_public():
    specs = runner.case_specs(WORKLOADS)
    assert {8, 16, 32, 128, 256} <= {spec["axes"]["chunk_size"] for spec in specs}
    names = {spec["name"] for spec in specs}
    assert {"empty_tail", "nchunks0", "all_inputs_noncontiguous", "grouped_B_shared", "invalid_gqa_nondivisible", "tail_and_irregular_dims"} <= names
    assert len(specs) <= 12 and specs[0]["name"] == "single_token"
    assert not any(name.startswith("public_") for name in names)
    assert max(spec["axes"]["nheads"] for spec in specs) < 128
    assert all(spec["tolerances"] == [row["tolerance"] for row in WORKLOADS] for spec in specs)
    assert len(runner.case_specs(WORKLOADS, True)) == len(specs) + 2


def test_interleaved_timing_warmup_and_median():
    calls = []
    baseline = lambda: calls.append("B")
    candidate = lambda: calls.append("C")
    values = iter([10, 5, 7, 12, 8, 4])
    def measure(fn):
        fn()
        return next(values)
    base_ms, candidate_ms = runner.interleaved_timing(baseline, candidate, 3, 1, measure, lambda: None)
    assert calls == ["B", "C", "C", "B", "B", "C", "C", "B"]
    assert base_ms == 5 and candidate_ms == 10


def test_matrix_keeps_failures_import_errors_and_later_cases():
    specs = [dict(name="one"), dict(name="two")]
    modules = dict(baseline="baseline", fail="fail", broken=RuntimeError("import failure"), good="good")
    calls, emitted = [], []
    def check(module, spec, context):
        calls.append(("check", spec["name"], module))
        if module == "fail" and spec["name"] == "one":
            raise AssertionError("wrong answer")
        return {}
    def timing(baseline, candidate, spec, context):
        calls.append(("time", spec["name"], candidate))
        return 10, 5
    rows = runner.run_matrix(modules, specs, lambda spec: None, check, timing, emit=emitted.append)
    assert rows == emitted and len(rows) == 8
    assert [row["status"] for row in rows] == ["PASS", "FAIL", "ERROR", "PASS", "PASS", "PASS", "ERROR", "PASS"]
    assert "wrong answer" in rows[1]["error"]
    assert "import failure" in rows[2]["error"]
    assert calls.index(("check", "one", "good")) < calls.index(("time", "one", "baseline"))
    assert rows[3]["speedup"] == 2
    summaries = runner.summarize(rows, modules, len(specs))
    assert summaries[1]["status"] == "FAIL"
    assert "arithmetic_mean_speedup" not in summaries[1]
    assert summaries[3]["arithmetic_mean_speedup"] == 2


def test_preparation_failure_has_full_matrix():
    def prepare(spec):
        raise RuntimeError("oracle failed")
    rows = runner.run_matrix(dict(baseline="b", one="c"), [dict(name="first"), dict(name="second")], prepare, lambda *args: {}, lambda *args: (1, 1))
    assert len(rows) == 4 and all(row["status"] == "ERROR" for row in rows)
    assert all("oracle failed" in row["error"] for row in rows)


def test_baseline_failure_blocks_relative_timing_not_candidate_checks():
    checked = []
    def check(module, spec, context):
        checked.append(module)
        if module == "b":
            raise AssertionError("bad baseline")
        return {}
    def forbidden(*args):
        pytest.fail("must not time invalid baseline")
    rows = runner.run_matrix(dict(baseline="b", one="c"), [dict(name="first")], lambda spec: None, check, forbidden)
    assert checked == ["b", "c"]
    assert [row["status"] for row in rows] == ["FAIL", "ERROR"]


def test_correctness_only_and_invalid_contract_case_never_timed():
    def forbidden(*args):
        pytest.fail("timing is not applicable")
    modules = dict(baseline="b", one="c")
    for specs, only in [([dict(name="normal")], True), ([dict(name="invalid", expect_error=True)], False)]:
        rows = runner.run_matrix(modules, specs, lambda spec: None, lambda *args: {}, forbidden, only)
        assert all(row["status"] == "PASS" and "speedup" not in row for row in rows)


def test_failed_timing_is_error_and_does_not_drop_following_candidates():
    def timing(baseline, candidate, *args):
        if candidate == "bad":
            raise RuntimeError("event unavailable")
        return 10, 5
    rows = runner.run_matrix(dict(baseline="b", bad="bad", good="ok"), [dict(name="first")], lambda spec: None, lambda *args: {}, timing)
    assert [row["status"] for row in rows] == ["PASS", "ERROR", "PASS"]


def test_summary_is_arithmetic_not_geometric_and_rejects_missing_rows():
    rows = [dict(candidate="one", status="PASS", speedup=1), dict(candidate="one", status="PASS", speedup=9)]
    summary = runner.summarize(rows, ["one"], 2)[0]
    assert summary["arithmetic_mean_speedup"] == 5
    assert summary["scope"] == runner.SCOPE
    incomplete = runner.summarize(rows[:1], ["one"], 2)[0]
    assert incomplete["status"] == "FAIL" and "arithmetic_mean_speedup" not in incomplete


def test_clone_preserves_noncontiguous_strides_and_separates_storage():
    value = torch.randn(8, 6, 7)[::2, ::2, ::2]
    cloned = runner.clone_inputs(dict(x=value, chunk_size=8), torch)
    assert cloned["x"].stride() == value.stride()
    assert torch.equal(value, cloned["x"])
    cloned["x"].zero_()
    assert not torch.equal(value, cloned["x"])
    assert cloned["chunk_size"] == 8


def test_official_checker_receives_exact_tolerance_and_catches_failure():
    tolerances = [row["tolerance"] for row in WORKLOADS]
    received = []
    def compute(actual, expected, tolerance):
        received.append(vars(tolerance))
        return SimpleNamespace(max_absolute_error=0.0, max_relative_error=0.0), len(received) == 2
    x = torch.ones(2)
    with pytest.raises(AssertionError, match="Official compute_error_stats"):
        runner.check_output(x, x, dict(x=x), torch, SimpleNamespace, compute, tolerances)
    assert received == tolerances


def test_actual_official_small_inputs_and_cpu_oracle():
    definition = runner.TOPIC / "definition.json"
    if not definition.is_file():
        pytest.skip("Optional local official input fixture is absent")
    reference = ModuleType("_r7_test_reference")
    exec(json.loads(definition.read_text(encoding="utf-8"))["reference"], reference.__dict__)
    workloads = [json.loads(line) for line in (runner.TOPIC / "workload.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for spec in runner.case_specs(workloads):
        inputs, expected = runner.prepare_case(reference, spec, torch.device("cpu"), torch)
        lengths = inputs["cu_chunk_seqlens"].diff()
        assert bool((lengths >= 0).all()) and bool((lengths <= inputs["chunk_size"]).all())
        if spec.get("expect_error"):
            assert inputs["x"].shape[1] % inputs["B"].shape[1] != 0
        else:
            assert expected.dtype == torch.float32 and bool(torch.isfinite(expected).all())
        if spec.get("all_strided"):
            assert all(not value.is_contiguous() for value in inputs.values() if isinstance(value, torch.Tensor))


def test_repeated_correctness_rejects_mutation(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    inputs = dict(x=torch.ones(2), cu_chunk_seqlens=torch.tensor([0, 2]))
    def run(**values):
        values["x"].zero_()
        return torch.ones(2)
    checker = lambda *args: (SimpleNamespace(max_absolute_error=0.0, max_relative_error=0.0), False)
    with pytest.raises(AssertionError, match="mutated input"):
        runner.correctness_check(SimpleNamespace(run=run), dict(tolerances=[{}]), inputs, torch.ones(2), torch, SimpleNamespace, checker)
    assert bool((inputs["x"] == 1).all())


def test_startup_failure_creates_csv_and_returns_nonzero(tmp_path, monkeypatch):
    paths = {}
    for tag in ("baseline", "one"):
        path = tmp_path / (tag + ".py")
        path.write_text("def run(): pass")
        paths[tag] = path
    monkeypatch.setattr(runner, "discover_candidates", lambda path: paths)
    output = tmp_path / "out.csv"
    assert runner.main(["--candidate-dir", str(tmp_path), "--output", str(output)]) == 1
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and all(row["status"] == "ERROR" for row in rows)
    assert all("SHA256 mismatch" in row["error"] for row in rows)
    assert not list(tmp_path.glob("*.json"))
