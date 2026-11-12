"""CPU contracts for R4 generation/orchestration, not NPU compilation or timing."""

import ast
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import build_r4_candidates as builder
import run_r4_candidates as runner


@pytest.fixture
def built(tmp_path):
    directory = tmp_path / "候选 集合"
    manifest = builder.build_candidates(directory)
    return directory, manifest


@pytest.mark.parametrize("spec", builder.SPECS, ids=[s[0] for s in builder.SPECS])
def test_six_transforms_preserve_contract(spec):
    original = (builder.HERE / "kernel.py").read_text(encoding="utf-8")
    result = builder.transform_source(original, spec)
    tree = ast.parse(result)
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    assert constants["RUN_DOT_PRECISION"] == "fp32"
    assert constants["RUN_BLOCK_SIZES"] == spec[1]
    run = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"
    )
    assert [a.arg for a in run.args.args] == [
        "B",
        "x",
        "dt",
        "dA_cumsum",
        "cu_chunk_seqlens",
        "chunk_size",
    ]
    low = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_chunk_state_fwd_kernel"
    )
    guard = next(
        n
        for n in low.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "length == 0"
    )
    for branch in (guard.body, guard.orelse):
        assert any(
            isinstance(n, ast.Call) and ast.unparse(n.func) == "tl.store"
            for statement in branch
            for n in ast.walk(statement)
        )
    assert "valid_k = k < length - offset" in result
    assert "to(tl.int64)" in result
    assert 'input_precision="ieee"' in result
    assert "tf32" not in result
    runtime_strides = [
        a
        for a in low.args.args
        if a.arg.startswith("stride_") and ast.unparse(a.annotation) == "tl.int64"
    ]
    assert len(runtime_strides) == (0 if spec[3] else 11)
    if spec[0] == "r3b_control":
        assert result == original


def test_manifest_and_no_source_modifications(built):
    directory, manifest = built
    assert len(manifest["candidates"]) == 6
    assert manifest["npu_tested"] is False
    assert manifest["official_ast_checked"] is False
    assert (
        hashlib.sha256((builder.HERE / "kernel.py").read_bytes()).hexdigest()
        == builder.R3B_SHA256
    )
    records = runner.validate_candidates(directory)
    for record in records:
        assert record["state"] == "NOT_RUN"
        assert runner.digest(directory / record["kernel"]) == record["source_sha256"]
        assert record["dot_precision"] == "fp32"


def test_unknown_source_or_spec_fails():
    original = (builder.HERE / "kernel.py").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="verified R3b"):
        builder.transform_source(original + "\n", builder.SPECS[0])
    with pytest.raises(ValueError, match="Unknown candidate"):
        builder.transform_source(original, ("new", (64, 128, 32), False, False))
    with pytest.raises(ValueError, match="one exact"):
        builder.replace_once("same same", "same", "different")


def test_build_no_overwrite_and_dry_run(tmp_path):
    dest = tmp_path / "dry"
    result = builder.build_candidates(dest, dry_run=True)
    assert result["state"] == "DRY_RUN_NOT_EXECUTED"
    assert not dest.exists()
    dest.mkdir()
    with pytest.raises(FileExistsError):
        builder.build_candidates(dest)
    with pytest.raises(ValueError, match="parent"):
        builder.build_candidates(tmp_path / "missing/subdir")


@pytest.mark.parametrize("tamper", ["source", "embedded", "path", "count", "order"])
def test_runner_rejects_manifest_or_source_tamper(built, tamper):
    directory, manifest = built
    first = manifest["candidates"][0]
    if tamper == "source":
        (directory / first["kernel"]).write_text("pass")
    elif tamper == "embedded":
        p = directory / first["solution"]
        payload = json.loads(p.read_text(encoding="utf-8"))
        payload["sources"][0]["content"] = "pass"
        p.write_text(json.dumps(payload))
        first["solution_sha256"] = runner.digest(p)
    elif tamper == "path":
        first["solution"] = "../outside.json"
    elif tamper == "count":
        manifest["candidates"].pop()
    else:
        manifest["candidates"].reverse()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        runner.validate_candidates(directory)


@pytest.mark.parametrize(
    "length,chunk,tile",
    [
        (0, 32, 32),
        (1, 8, 128),
        (5, 32, 64),
        (32, 32, 16),
        (138, 256, 64),
        (256, 256, 128),
    ],
)
def test_fixed_loop_mask_keeps_same_valid_k(length, chunk, tile):
    dynamic = [
        offset + k
        for offset in range(0, length, tile)
        for k in range(tile)
        if k < length - offset
    ]
    fixed = [
        offset + k
        for offset in range(0, chunk, tile)
        for k in range(tile)
        if k < length - offset
    ]
    assert dynamic == fixed == list(range(length))
    # CPU mathematical check only: test masking, never pretend to run the Triton kernel.
    gen = torch.Generator().manual_seed(123)
    x, b, scale = (
        torch.randn(length, 3, generator=gen),
        torch.randn(length, 5, generator=gen),
        torch.randn(length, generator=gen),
    )
    expected = x.T @ (b * scale[:, None])
    actual = torch.zeros(3, 5)
    for offset in range(0, chunk, tile):
        end = min(offset + tile, length)
        if offset < end:
            actual += x[offset:end].T @ (b[offset:end] * scale[offset:end, None])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_runner_dry_run_does_not_spawn(built, tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner, "run_owned", lambda *a, **k: pytest.fail("no child processes")
    )
    args = SimpleNamespace(
        candidates=built[0],
        sdk=tmp_path,
        topic=tmp_path,
        output_dir=tmp_path / "results",
        python=sys.executable,
        budget_seconds=3600,
        dry_run=True,
    )
    result = runner.evaluate(args)
    assert result["state"] == "DRY_RUN_NOT_EXECUTED"
    assert not args.output_dir.exists()
    args.budget_seconds = 3601
    with pytest.raises(ValueError, match="Budget"):
        runner.evaluate(args)


def test_owned_process_failure_and_timeout(tmp_path):
    result = runner.run_owned(
        [sys.executable, "-c", "raise SystemExit(3)"],
        tmp_path,
        tmp_path / "failed.log",
        10,
    )
    assert result == {"state": "EXITED", "returncode": 3}
    timed = runner.run_owned(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        tmp_path,
        tmp_path / "timeout.log",
        0.1,
    )
    assert timed["state"] == "TIMEOUT"
    assert (
        runner.run_owned([], tmp_path, tmp_path / "unused.log", 0)["state"] == "NOT_RUN"
    )
    assert not (tmp_path / "unused.log").exists()


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "wrong_source", "wrong_suite", "failed_case"]
)
def test_incomplete_boundary_report_rejected(tmp_path, mutation):
    report = {
        "state": "PASSED",
        "source_sha256": "expected",
        "issues": [],
        "suite_version": "r4-boundaries-v1",
        "expected_case_names": sorted(runner.EXPECTED_REGRESSIONS),
        "cases": [
            {"name": n, "passed": True} for n in sorted(runner.EXPECTED_REGRESSIONS)
        ],
    }
    if mutation == "missing":
        report["cases"].pop()
    elif mutation == "duplicate":
        report["cases"][-1] = report["cases"][0]
    elif mutation == "wrong_source":
        report["source_sha256"] = "other"
    elif mutation == "wrong_suite":
        report["suite_version"] = "old"
    else:
        report["cases"][0]["passed"] = False
    path = tmp_path / "regressions.json"
    runner.save(path, report)
    assert not runner.regression_check(
        path, {"source_sha256": "expected"}, {"returncode": 0}
    )["passed"]


@pytest.mark.parametrize("scenario", ["passes", "failed_official", "budget"])
def test_cpu_simulated_serial_round(built, tmp_path, monkeypatch, scenario):
    directory, manifest = built
    topic = tmp_path / "topic"
    topic.mkdir()
    official_topic = (
        builder.HERE.parents[4]
        / ".narrafork/references/triton-competition-official/公开案例题/Mamba-2 分块状态算子"
    )
    for filename in runner.TOPIC_HASHES:
        (topic / filename).write_bytes((official_topic / filename).read_bytes())
    args = SimpleNamespace(
        candidates=directory,
        sdk=tmp_path,
        topic=topic,
        output_dir=tmp_path / "round",
        python=sys.executable,
        budget_seconds=3600,
        dry_run=False,
    )
    clock = [0.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner.sys, "platform", "linux")

    def fake_plan(sdk, topic, solution, output, **kwargs):
        return {
            "expected_uuids": ["chunkstate-001", "chunkstate-002"],
            "definition": "test",
            "solution": "candidate",
            "source_sha256": kwargs["expected_source_sha256"],
        }

    monkeypatch.setattr(runner, "prepare_run", fake_plan)
    calls = []

    def fake_owned(command, cwd, log, timeout):
        calls.append(command)
        Path(log).write_text("CPU fixture only, not a real NPU measurement")
        get = lambda key: command[command.index(key) + 1]
        sha = get("--expect-source-sha256")
        if command[1].endswith("run_r4_regressions.py"):
            runner.save(
                get("--output"),
                {
                    "state": "PASSED",
                    "issues": [],
                    "source_sha256": sha,
                    "suite_version": "r4-boundaries-v1",
                    "expected_case_names": sorted(runner.EXPECTED_REGRESSIONS),
                    "cases": [
                        {"name": name, "passed": True}
                        for name in sorted(runner.EXPECTED_REGRESSIONS)
                    ],
                },
            )
            if scenario == "budget":
                clock[0] = 3601
        else:
            out = Path(get("--output-dir"))
            (out / "inputs").mkdir(parents=True)
            (out / "inputs/kernel.py").write_bytes(
                Path(get("--solution")).with_name("kernel.py").read_bytes()
            )
            for filename in ("report.html", "official.log"):
                (out / filename).write_text("CPU test fixture")
            plan = {"config": runner.DEFAULT_CONFIG, "source_sha256": sha}
            runner.save(
                out / "run.json",
                {
                    "state": "PASSED",
                    "cli_returncode": 0,
                    "official_cli_started": True,
                    "issues": [],
                    "plan": plan,
                },
            )
            rows = []
            for uuid in ("chunkstate-001", "chunkstate-002"):
                evaluation = {
                    "status": "PASSED",
                    "correctness": {
                        "max_relative_error": 0,
                        "max_absolute_error": 0,
                        "has_nan": False,
                        "has_inf": False,
                    },
                    "performance": {
                        "latency_ms": 1,
                        "reference_latency_ms": 2,
                        "speedup_factor": 2,
                        "durations": [1],
                    },
                }
                if scenario == "failed_official":
                    evaluation = {"status": "RUNTIME_ERROR"}
                rows.append(
                    {
                        "definition": "test",
                        "solution": "candidate",
                        "workload": {"uuid": uuid},
                        "evaluation": evaluation,
                    }
                )
            (out / "traces.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        return {"state": "EXITED", "returncode": 0}

    monkeypatch.setattr(runner, "run_owned", fake_owned)
    report = runner.evaluate(args)
    assert report["recommended"] is None
    assert (args.output_dir / "r4-evidence.zip").is_file()
    if scenario == "passes":
        assert report["state"] == "COMPLETED"
        assert len(calls) == 14  # six regression+official pairs and two confirmations
        assert len(report["confirmation"]) == 2
    elif scenario == "failed_official":
        assert report["state"] == "COMPLETED_WITH_FAILURES"
        assert all(r["state"] == "FAILED" for r in report["candidates"])
        assert not report["shortlist"]
    else:
        assert report["state"] == "PARTIAL"
        assert len(calls) == 1
        assert sum(r["state"] == "NOT_RUN" for r in report["candidates"]) == 5


def test_shortlist_is_not_adoption():
    good = {
        "tag": "fp32_k64",
        "state": "PASSED",
        "official": {
            "cases": [{"performance": {"speedup_factor": x}} for x in (1.3, 1.4)]
        },
    }
    failed = {"tag": "fp32_k128", "state": "FAILED"}
    assert runner.shortlist([good, failed]) == [
        {"tag": "fp32_k64", "min_public_speedup": 1.3}
    ]


def test_package_keeps_nested_csv_not_huge_trace(tmp_path):
    output = tmp_path / "results"
    profile = output / "fp32_k64/official/work/problem/profile/sol"
    profile.mkdir(parents=True)
    (profile / "trace_view.json").write_text("large trace omitted")
    (profile / "step_trace_time.csv").write_text("Computing\n100\n")
    (output / "summary.json").write_text("{}")
    artifact = runner.package_results(output)
    with zipfile.ZipFile(artifact["path"]) as z:
        assert not any(n.endswith("trace_view.json") for n in z.namelist())
        assert any(n.endswith("step_trace_time.csv") for n in z.namelist())
        hashes = json.loads(z.read("sha256-manifest.json"))
        assert all(
            hashlib.sha256(z.read(n)).hexdigest() == h for n, h in hashes.items()
        )
