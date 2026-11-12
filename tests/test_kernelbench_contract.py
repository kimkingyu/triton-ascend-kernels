"""仅用临时模拟报告核验启动器；不产生真实 NPU 成绩。"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_kernelbench as runner


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "含 空格 的路径"
    sdk = root / "official sdk"
    (sdk / "src/npu_kernelbench/cli").mkdir(parents=True)
    (sdk / "pyproject.toml").write_text("[project]\nname='npu-kernelbench'\n")
    (sdk / "src/npu_kernelbench/cli/main.py").write_text("# official test fixture\n")
    topic = root / "题目"
    topic.mkdir()
    runner.write_json(topic / "definition.json", {"name": "test_definition"})
    (topic / "workload.jsonl").write_text(
        "\n".join(json.dumps({"uuid": uuid}) for uuid in ("case-1", "case-2")) + "\n"
    )
    content = "def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):\n    pass\n"
    solution = root / "solution.json"
    runner.write_json(
        solution,
        {
            "name": "test_solution",
            "definition": "test_definition",
            "spec": {
                "entry_point": "kernel.py::run",
                "destination_passing_style": False,
            },
            "sources": [{"path": "kernel.py", "content": content}],
        },
    )
    return sdk, topic, solution, root / "results"


def plan_for(inputs, **kwargs):
    return runner.prepare_run(*inputs, **kwargs)


def trace(uuid="case-1", status="PASSED"):
    return {
        "definition": "test_definition",
        "solution": "test_solution",
        "workload": {"uuid": uuid},
        "evaluation": {
            "status": status,
            "correctness": {
                "max_relative_error": 0.0,
                "max_absolute_error": 0.0,
                "has_nan": False,
                "has_inf": False,
            },
            "performance": {
                "latency_ms": 1.0,
                "reference_latency_ms": 2.0,
                "speedup_factor": 2.0,
                "durations": [1.0, 1.0],
            },
        },
    }


def save_traces(path, traces):
    # NaN 测试有意构造非法 JSON 数值，仅保留在 pytest 临时目录。
    path.write_text("\n".join(json.dumps(row) for row in traces), encoding="utf-8")


def validate(path):
    return runner.validate_traces(
        path, ["case-1", "case-2"], "test_definition", "test_solution"
    )


def test_command_and_exact_defaults(inputs):
    plan = plan_for(inputs)
    command = plan["command"]
    assert command[:6] == [
        "uv",
        "run",
        "--project",
        str(inputs[0]),
        "--no-sync",
        "npu-kernelbench",
    ]
    assert "--resume" not in command
    assert "--limit" not in command
    assert "--enable-anti-hack" not in command
    assert "--definition" in command
    assert command[command.index("--solution") + 1] == str(
        inputs[3] / "inputs/solution.json"
    )
    assert plan["config"]["enable_anti_hack"] == ["ast_scan", "kernel_signature"]
    assert plan["config"]["benchmark_reference"] is True
    assert (
        plan["config"]["warmup_runs"],
        plan["config"]["iterations"],
        plan["config"]["seed"],
    ) == (5, 10, 200)
    assert plan["expected_uuids"] == ["case-1", "case-2"]
    command = plan_for(inputs, launcher="python", python="/tmp/env with spaces/python")[
        "command"
    ]
    assert command[:3] == [
        "/tmp/env with spaces/python",
        "-m",
        "npu_kernelbench.cli.main",
    ]


def test_dry_run_is_side_effect_free(inputs, monkeypatch):
    plan = plan_for(inputs)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **k: pytest.fail("must not launch")
    )
    result = runner.execute(plan, dry_run=True)
    assert result["state"] == "DRY_RUN_NOT_EXECUTED"
    assert result["official_cli_started"] is False
    assert not inputs[3].exists()


@pytest.mark.parametrize("index", [0, 1, 2])
def test_missing_input(inputs, index):
    path = (inputs[0] / "pyproject.toml", inputs[1] / "workload.jsonl", inputs[2])[
        index
    ]
    path.unlink()
    with pytest.raises(ValueError, match="Missing input file"):
        plan_for(inputs)


def test_refuse_existing_output_and_missing_parent(inputs):
    inputs[3].mkdir()
    with pytest.raises(ValueError, match="overwrite"):
        plan_for(inputs)
    altered = (*inputs[:3], inputs[3] / "absent/new")
    with pytest.raises(ValueError, match="parent"):
        plan_for(altered)


@pytest.mark.parametrize(
    "field,value",
    [("entry_point", "kernel.py::wrong"), ("destination_passing_style", True)],
)
def test_bad_entry(inputs, field, value):
    payload = runner.read_json(inputs[2])
    payload["spec"][field] = value
    runner.write_json(inputs[2], payload)
    with pytest.raises(ValueError):
        plan_for(inputs)


def test_hash_and_signature_and_sources(inputs):
    with pytest.raises(ValueError, match="SHA-256"):
        plan_for(inputs, expected_source_sha256="0" * 64)
    payload = runner.read_json(inputs[2])
    payload["sources"][0]["content"] = "def run(x): pass"
    runner.write_json(inputs[2], payload)
    with pytest.raises(ValueError, match="signature"):
        plan_for(inputs)
    payload["sources"].append({"path": "reference.py", "content": "pass"})
    runner.write_json(inputs[2], payload)
    with pytest.raises(ValueError, match="one embedded"):
        plan_for(inputs)


def test_demo_uses_only_official_sample(inputs):
    sdk, topic, solution, output = inputs
    with pytest.raises(ValueError, match="official matmul"):
        plan_for(inputs, demo=True)
    demo = sdk / "tests/samples/matmul_triton"
    demo.mkdir(parents=True)
    for filename in ("definition.json", "workload.jsonl"):
        (demo / filename).write_bytes((topic / filename).read_bytes())
    payload = runner.read_json(solution)
    payload["spec"]["entry_point"] = "kernel.py::matmul"
    runner.write_json(demo / "solution.json", payload)
    plan = runner.prepare_run(sdk, demo, demo / "solution.json", output, demo=True)
    assert plan["command"][-2:] == ["--limit", "2"]
    with pytest.raises(ValueError, match="sample solution"):
        runner.prepare_run(sdk, demo, solution, output, demo=True)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [trace()],
        [trace(), trace()],
        [trace(), trace("case-3")],
        [trace(), trace("case-2", "RUNTIME_ERROR")],
    ],
)
def test_bad_coverage_or_failed_status(tmp_path, rows):
    path = tmp_path / "traces.jsonl"
    save_traces(path, rows)
    assert validate(path)["passed"] is False


@pytest.mark.parametrize(
    "line", ["not json", "{}", "[]", '{"workload":null}', '{"workload":{"uuid":12}}']
)
def test_malformed_trace(tmp_path, line):
    path = tmp_path / "bad.jsonl"
    path.write_text(line)
    assert validate(path)["passed"] is False


def test_missing_trace(tmp_path):
    assert validate(tmp_path / "absent.jsonl")["passed"] is False


@pytest.mark.parametrize(
    "key", ["latency_ms", "reference_latency_ms", "speedup_factor", "durations"]
)
@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, None, "1"])
def test_invalid_performance(tmp_path, key, bad):
    rows = [trace(), trace("case-2")]
    rows[0]["evaluation"]["performance"][key] = [bad] if key == "durations" else bad
    path = tmp_path / "traces.jsonl"
    save_traces(path, rows)
    assert validate(path)["passed"] is False


@pytest.mark.parametrize(
    "key,bad",
    [
        ("max_absolute_error", float("nan")),
        ("max_relative_error", -1),
        ("max_absolute_error", None),
        ("has_nan", True),
        ("has_inf", True),
        ("has_nan", 0),
    ],
)
def test_invalid_correctness(tmp_path, key, bad):
    rows = [trace(), trace("case-2")]
    rows[0]["evaluation"]["correctness"][key] = bad
    path = tmp_path / "traces.jsonl"
    save_traces(path, rows)
    assert validate(path)["passed"] is False


def test_trace_identity_and_success(tmp_path):
    rows = [trace(), trace("case-2")]
    path = tmp_path / "traces.jsonl"
    save_traces(path, rows)
    result = validate(path)
    assert result["passed"] is True
    assert result["cases"][0]["correctness"]["max_absolute_error"] == 0
    assert result["cases"][0]["performance"]["speedup_factor"] == 2
    rows[0]["definition"] = "other_definition"
    save_traces(path, rows)
    assert validate(path)["passed"] is False


def mock_process(
    monkeypatch,
    plan,
    *,
    status="PASSED",
    cli_returncode=0,
    preflight_returncode=0,
    missing_artifact=False,
):
    calls = []
    output = Path(plan["output"])

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs["env"]["PYTHONPATH"].startswith(str(Path(plan["sdk"]) / "src"))
        if "-c" in command:
            environment = {
                "cli_file": str(Path(plan["sdk"]) / "src/npu_kernelbench/cli/main.py"),
                "python": "test-only",
            }
            kwargs["stdout"].write(json.dumps(environment).encode())
            kwargs["stderr"].write(b"preflight stderr preserved\n")
            return SimpleNamespace(returncode=preflight_returncode)
        assert command == plan["command"]
        kwargs["stdout"].write(b"mock official console; NOT REAL NPU RESULTS\n")
        kwargs["stderr"].write(b"mock stderr\n")
        save_traces(output / "traces.jsonl", [trace(status=status), trace("case-2")])
        (output / "official.log").write_text("mock official log")
        if not missing_artifact:
            (output / "report.html").write_text("<p>pytest mock, not an NPU result</p>")
        return SimpleNamespace(returncode=cli_returncode)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(
        runner, "git_info", lambda path: {"revision": None, "status": None}
    )
    return calls


@pytest.mark.parametrize(
    "status,code,expected",
    [("PASSED", 0, "PASSED"), ("RUNTIME_ERROR", 0, "FAILED"), ("PASSED", 1, "FAILED")],
)
def test_execute_and_archive(inputs, monkeypatch, status, code, expected):
    plan = plan_for(inputs, launcher="python")
    calls = mock_process(monkeypatch, plan, status=status, cli_returncode=code)
    result = runner.execute(plan)
    assert result["state"] == expected
    assert result["official_cli_started"] is True
    assert len(calls) == 2
    assert runner.read_json(inputs[3] / "run.json")["state"] == expected
    assert "NOT REAL NPU" in (inputs[3] / "stdout.log").read_text()
    assert (inputs[3] / "stderr.log").read_text() == "mock stderr\n"
    assert (inputs[3] / "inputs/solution.json").read_bytes() == inputs[2].read_bytes()
    assert "stdout.log" in result["artifact_sha256"]
    assert result["profiler_csv_files"] == []
    assert "fallback" not in result["state"].lower()
    with pytest.raises(FileExistsError):
        runner.execute(plan)


def test_import_failure_preserves_logs(inputs, monkeypatch):
    plan = plan_for(inputs)
    calls = mock_process(monkeypatch, plan, preflight_returncode=1)
    result = runner.execute(plan)
    assert result["state"] == "FAILED"
    assert result["official_cli_started"] is False
    assert len(calls) == 1
    assert (
        inputs[3] / "preflight.stderr.log"
    ).read_text() == "preflight stderr preserved\n"


def test_missing_executable_preserves_failure(inputs, monkeypatch):
    plan = plan_for(inputs)
    monkeypatch.setattr(runner, "git_info", lambda path: {})

    def missing(*args, **kwargs):
        raise FileNotFoundError("uv unavailable")

    monkeypatch.setattr(runner.subprocess, "run", missing)
    result = runner.execute(plan)
    assert result["state"] == "FAILED"
    assert result["official_cli_started"] is False
    assert "uv unavailable" in result["issues"][0]
    assert (inputs[3] / "run.json").is_file()


def test_input_changed_after_prepare(inputs):
    plan = plan_for(inputs)
    inputs[2].write_text("{}")
    result = runner.execute(plan)
    assert result["state"] == "FAILED"
    assert "Input changed" in result["issues"][0]
    assert not result["official_cli_started"]


def test_missing_html_is_incomplete(inputs, monkeypatch):
    plan = plan_for(inputs)
    mock_process(monkeypatch, plan, missing_artifact=True)
    assert runner.execute(plan)["state"] == "FAILED"


def test_current_production_source_passes_unmodified_official_ast():
    root = Path(__file__).resolve().parents[6]
    scanner = (
        root
        / ".narrafork/references/ascend-kernelgen-evaluator/npu-kernelbench/src/npu_kernelbench/evaluator/anti_hack.py"
    )
    if not scanner.is_file():
        pytest.skip("Official evaluator checkout is not present")
    spec = importlib.util.spec_from_file_location("official_ast_contract_test", scanner)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        kernel = Path(__file__).resolve().parents[1] / "kernel.py"
        assert module.run_ast_scan([kernel]) == []
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("CLI unavailable"),
        subprocess.TimeoutExpired("official eval", 2700),
    ],
)
def test_cli_spawn_failure_or_timeout_not_mistaken_for_success(
    inputs, monkeypatch, failure
):
    plan = plan_for(inputs)
    calls = mock_process(monkeypatch, plan)
    fake = runner.subprocess.run

    def fail_cli(command, **kwargs):
        if "-c" in command:
            return fake(command, **kwargs)
        kwargs["stderr"].write(b"spawn or timeout diagnostic\n")
        raise failure

    monkeypatch.setattr(runner.subprocess, "run", fail_cli)
    result = runner.execute(plan)
    assert result["state"] == "FAILED"
    assert result["official_cli_attempted"] is True
    assert result["official_cli_started"] is isinstance(
        failure, subprocess.TimeoutExpired
    )
    assert "diagnostic" in (inputs[3] / "stderr.log").read_text()


def test_main_dry_run_and_bad_input(inputs, capsys):
    sdk, topic, solution, output = inputs
    args = [
        "--sdk",
        str(sdk),
        "--topic",
        str(topic),
        "--solution",
        str(solution),
        "--output-dir",
        str(output),
        "--dry-run",
    ]
    assert runner.main(args) == 0
    assert "DRY_RUN_NOT_EXECUTED" in capsys.readouterr().out
    assert not output.exists()
    solution.unlink()
    assert runner.main(args) == 2
    assert "Preflight failed" in capsys.readouterr().err
