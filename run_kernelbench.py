"""调用未改动的官方 CLI；不计算替代评分，不上传或提交作品。"""

import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_CONFIG = {
    "warmup_runs": 5,
    "iterations": 10,
    "seed": 200,
    "timeout": 600,
    "compile_timeout": 120,
    "benchmark_reference": True,
    "runner": "persistent",
    "npu_ids": [0],
    "enable_anti_hack": ["ast_scan", "kernel_signature"],
}
EXPECTED_ARGUMENTS = ["B", "x", "dt", "dA_cumsum", "cu_chunk_seqlens", "chunk_size"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def git_info(path):
    """只读；离线源码包可无 .git，内容哈希仍会记录。"""
    result = {}
    for key, args in (
        ("revision", ["rev-parse", "HEAD"]),
        ("status", ["status", "--short"]),
    ):
        try:
            proc = subprocess.run(
                ["git", "-C", str(path), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            result[key] = proc.stdout.strip() if proc.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            result[key] = None
    return result


def prepare_run(
    sdk,
    topic,
    solution,
    output,
    *,
    launcher="uv",
    python=None,
    uv="uv",
    demo=False,
    expected_source_sha256=None,
):
    """只检查输入与构建命令；不创建目录、不探测 NPU。"""
    sdk, topic, solution, output = map(
        lambda p: Path(p).resolve(), (sdk, topic, solution, output)
    )
    if launcher not in ("uv", "python"):
        raise ValueError("launcher must be uv or python")
    for path in (
        sdk / "pyproject.toml",
        sdk / "src/npu_kernelbench/cli/main.py",
        topic / "definition.json",
        topic / "workload.jsonl",
        solution,
    ):
        if not path.is_file():
            raise ValueError(f"Missing input file: {path}")
    if output.exists():
        raise ValueError(f"Refusing to overwrite existing result directory: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Output parent must already exist: {output.parent}")
    definition = read_json(topic / "definition.json")
    payload = read_json(solution)
    workloads = [
        json.loads(line)
        for line in (topic / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if demo:
        if topic != (sdk / "tests/samples/matmul_triton").resolve():
            raise ValueError("--demo only accepts the official matmul_triton sample")
        if solution != topic / "solution.json":
            raise ValueError("--demo must use the official sample solution")
        workloads = workloads[:2]
    uuids = [row["uuid"] for row in workloads]
    if not uuids or len(set(uuids)) != len(uuids):
        raise ValueError("Workloads must have unique, nonempty UUIDs")
    if any(not isinstance(uuid, str) or not uuid for uuid in uuids):
        raise ValueError("Invalid workload UUID")
    if payload.get("definition") != definition.get("name"):
        raise ValueError("Solution definition does not match problem")
    sources = payload.get("sources", [])
    if len(sources) != 1 or sources[0].get("path") != "kernel.py":
        raise ValueError("Expected exactly one embedded source: kernel.py")
    content = sources[0]["content"]
    tree = ast.parse(content, filename="kernel.py")
    if not demo:
        if payload.get("spec", {}).get("entry_point") != "kernel.py::run":
            raise ValueError("Expected entry point kernel.py::run")
        if payload.get("spec", {}).get("destination_passing_style", False) is not False:
            raise ValueError("Expected return-value entry, not destination passing")
        entries = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run"
        ]
        if (
            len(entries) != 1
            or [arg.arg for arg in entries[0].args.args] != EXPECTED_ARGUMENTS
        ):
            raise ValueError("Unexpected run signature")
    source_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if expected_source_sha256 and source_hash != expected_source_sha256:
        raise ValueError("Embedded source SHA-256 mismatch")
    runtime = [str(python or sys.executable)]
    if launcher == "uv":
        runtime = [str(uv), "run", "--project", str(sdk), "--no-sync"]
    paths = {
        "definition": str(output / "inputs/definition.json"),
        "workload": str(output / "inputs/workload.jsonl"),
        "solution": str(output / "inputs/solution.json"),
    }
    command = [
        *runtime,
        *(
            ["npu-kernelbench"]
            if launcher == "uv"
            else ["-m", "npu_kernelbench.cli.main"]
        ),
        "eval",
        "--definition",
        paths["definition"],
        "--workload",
        paths["workload"],
        "--solution",
        paths["solution"],
        "--config",
        str(output / "config.json"),
        "--work-dir",
        str(output / "work"),
        "--profile-dir",
        str(output / "profile"),
        "--log-file",
        str(output / "official.log"),
        "--output",
        str(output / "traces.jsonl"),
        "--html",
        str(output / "report.html"),
        "--verbose",
    ]
    if demo:
        command += ["--limit", "2"]
    return {
        "sdk": str(sdk),
        "topic": str(topic),
        "solution_path": str(solution),
        "output": str(output),
        "launcher": launcher,
        "runtime": runtime,
        "command": command,
        "config": dict(DEFAULT_CONFIG),
        "expected_uuids": uuids,
        "definition": definition["name"],
        "solution": payload["name"],
        "source_sha256": source_hash,
        "demo": demo,
        "input_sha256": {
            "definition.json": sha256(topic / "definition.json"),
            "workload.jsonl": sha256(topic / "workload.jsonl"),
            "solution.json": sha256(solution),
        },
    }


def finite_number(value, *, positive=False):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def validate_traces(path, expected_uuids, definition, solution):
    """读取官方结果，不因 CLI exit=0 就宣称通过；不计算汇总得分。"""
    issues, cases, seen = [], [], []
    if not Path(path).is_file():
        return {
            "passed": False,
            "cases": [],
            "issues": ["Missing official traces.jsonl"],
        }
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            trace = json.loads(line)
            uuid = trace["workload"]["uuid"]
            if not isinstance(uuid, str):
                raise ValueError("UUID must be a string")
            seen.append(uuid)
            if (
                trace.get("definition") != definition
                or trace.get("solution") != solution
            ):
                issues.append(f"{uuid}: trace identity mismatch")
            evaluation = trace.get("evaluation") or {}
            case = {"uuid": uuid, "status": evaluation.get("status")}
            cases.append(case)
            if case["status"] != "PASSED":
                issues.append(f"{uuid}: {case['status']}")
                continue
            correctness = evaluation.get("correctness") or {}
            performance = evaluation.get("performance") or {}
            for key in ("max_relative_error", "max_absolute_error"):
                if not finite_number(correctness.get(key)):
                    issues.append(f"{uuid}: invalid correctness.{key}")
            for key in ("has_nan", "has_inf"):
                if correctness.get(key) is not False:
                    issues.append(f"{uuid}: correctness.{key} is not false")
            for key in ("latency_ms", "reference_latency_ms", "speedup_factor"):
                if not finite_number(performance.get(key), positive=True):
                    issues.append(f"{uuid}: invalid performance.{key}")
            durations = performance.get("durations")
            if (
                not isinstance(durations, list)
                or not durations
                or any(not finite_number(value, positive=True) for value in durations)
            ):
                issues.append(f"{uuid}: invalid performance.durations")
            # 非有限值不会进入派生 JSON；原始行保持原样供排查。
            if all(
                finite_number(correctness.get(key))
                for key in ("max_relative_error", "max_absolute_error")
            ) and all(
                isinstance(correctness.get(key), bool) for key in ("has_nan", "has_inf")
            ):
                case["correctness"] = {
                    key: correctness.get(key)
                    for key in (
                        "max_relative_error",
                        "max_absolute_error",
                        "has_nan",
                        "has_inf",
                    )
                }
            if all(
                finite_number(performance.get(key), positive=True)
                for key in ("latency_ms", "reference_latency_ms", "speedup_factor")
            ):
                case["performance"] = {
                    key: performance[key]
                    for key in ("latency_ms", "reference_latency_ms", "speedup_factor")
                }
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            issues.append(f"Line {number}: invalid trace ({error})")
    duplicates = [uuid for uuid, count in Counter(seen).items() if count > 1]
    if duplicates:
        issues.append(f"Duplicate UUIDs: {duplicates}")
    if set(seen) != set(expected_uuids):
        issues.append(
            f"Workload coverage mismatch: expected={expected_uuids}, actual={seen}"
        )
    return {"passed": not issues, "cases": cases, "issues": issues}


def execute(plan, *, dry_run=False):
    if dry_run:
        return {"state": "DRY_RUN_NOT_EXECUTED", "official_cli_started": False, **plan}
    output, sdk = Path(plan["output"]), Path(plan["sdk"])
    # 原子拒绝已有目录，包括失败记录；调用者必须另选新的轮次。
    output.mkdir(exist_ok=False)
    result = {
        "state": "PREPARING",
        "official_cli_started": False,
        "official_cli_attempted": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
        "issues": [],
    }
    write_json(output / "run.json", result)
    try:
        inputs = output / "inputs"
        inputs.mkdir()
        for filename, source in (
            ("definition.json", Path(plan["topic"]) / "definition.json"),
            ("workload.jsonl", Path(plan["topic"]) / "workload.jsonl"),
            ("solution.json", Path(plan["solution_path"])),
        ):
            shutil.copyfile(source, inputs / filename)
            if sha256(inputs / filename) != plan["input_sha256"][filename]:
                raise ValueError(f"Input changed since preflight: {filename}")
        source = read_json(inputs / "solution.json")["sources"][0]["content"]
        (inputs / "kernel.py").write_bytes(source.encode("utf-8"))
        write_json(output / "config.json", plan["config"])
        result["provenance"] = {
            "sdk_git": git_info(sdk),
            "topic_git": git_info(plan["topic"]),
            "sdk_sha256": {
                str(path.relative_to(sdk)).replace("\\", "/"): sha256(path)
                for path in sorted((sdk / "src/npu_kernelbench").rglob("*.py"))
            },
            "pyproject_sha256": sha256(sdk / "pyproject.toml"),
        }
        env = os.environ.copy()
        # CLI 及其 worker 均载入指定官方源码，而非另一个已安装版本。
        env["PYTHONPATH"] = str(sdk / "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        probe = (
            "import importlib.metadata as m,json,os,platform,sys; "
            "import npu_kernelbench.cli.main as cli; "
            "versions={d.metadata['Name']:d.version for d in m.distributions()}; "
            "print(json.dumps({'python':sys.version,'executable':sys.executable,"
            "'platform':platform.platform(),'cli_file':cli.__file__,'packages':versions,"
            "'cann':{k:os.environ.get(k) for k in "
            "['ASCEND_HOME_PATH','ASCEND_TOOLKIT_HOME','ASCEND_OPP_PATH']}}))"
        )
        prefix = plan["runtime"] + (["python"] if plan["launcher"] == "uv" else [])
        with (output / "preflight.stdout.log").open("wb") as stdout, (
            output / "preflight.stderr.log"
        ).open("wb") as stderr:
            proc = subprocess.run(
                [*prefix, "-c", probe],
                cwd=sdk,
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=120,
            )
        if proc.returncode:
            raise RuntimeError(
                f"Official CLI import preflight exited {proc.returncode}"
            )
        environment = read_json(output / "preflight.stdout.log")
        if (
            Path(environment["cli_file"]).resolve()
            != (sdk / "src/npu_kernelbench/cli/main.py").resolve()
        ):
            raise RuntimeError("Resolved CLI does not match requested official SDK")
        result["environment"] = environment
        result["state"] = "RUNNING"
        write_json(output / "run.json", result)
        with (output / "stdout.log").open("wb") as stdout, (output / "stderr.log").open(
            "wb"
        ) as stderr:
            # 官方单例超时600秒；父层总超时留足冷编译与报告解析时间。
            result["official_cli_attempted"] = True
            write_json(output / "run.json", result)
            proc = subprocess.run(
                plan["command"],
                cwd=sdk,
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=1200 * len(plan["expected_uuids"]) + 300,
            )
        result["official_cli_started"] = True
        result["cli_returncode"] = proc.returncode
        checked = validate_traces(
            output / "traces.jsonl",
            plan["expected_uuids"],
            plan["definition"],
            plan["solution"],
        )
        result["trace_validation"] = checked
        result["issues"].extend(checked["issues"])
        if proc.returncode:
            result["issues"].append(f"Official CLI exited {proc.returncode}")
        for filename in ("report.html", "official.log"):
            if not (output / filename).is_file():
                result["issues"].append(f"Missing official artifact: {filename}")
        result["state"] = "PASSED" if not result["issues"] else "FAILED"
    except Exception as error:
        if (
            isinstance(error, subprocess.TimeoutExpired)
            and result["official_cli_attempted"]
        ):
            result["official_cli_started"] = True
        result["state"] = "FAILED"
        result["issues"].append(f"{type(error).__name__}: {error}")
    finally:
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        result["profiler_csv_files"] = [
            str(path.relative_to(output)).replace("\\", "/")
            for path in sorted((output / "profile").rglob("*.csv"))
        ]
        result["timing_evidence_note"] = (
            "CSV inventory alone does not prove which timing path was used. "
            "Official profiler may fall back to NPU Event; inspect original logs/CSV."
        )
        result["artifact_sha256"] = {
            str(path.relative_to(output)).replace("\\", "/"): sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "run.json"
        }
        write_json(output / "run.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--topic", type=Path, required=True)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--launcher", choices=("uv", "python"), default="uv")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--expect-source-sha256")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = prepare_run(
            args.sdk,
            args.topic,
            args.solution,
            args.output_dir,
            launcher=args.launcher,
            python=args.python,
            uv=args.uv,
            demo=args.demo,
            expected_source_sha256=args.expect_source_sha256,
        )
        print("Official command:", subprocess.list2cmdline(plan["command"]), flush=True)
        result = execute(plan, dry_run=args.dry_run)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result["state"] in ("PASSED", "DRY_RUN_NOT_EXECUTED") else 1
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        print(f"Preflight failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
