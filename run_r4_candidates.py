"""Serial, bounded NPU evaluation of six frozen-source FP32 candidates; never adopt."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from build_r4_candidates import (
    HERE,
    R3B_SHA256,
    SPECS,
    candidate_records,
    r3b_source_bytes,
)
from run_kernelbench import DEFAULT_CONFIG, prepare_run, validate_traces

TOPIC_HASHES = {
    "definition.json": "a603fc1988d4ff3f4c5f3e665d8aa1d05ce87f49d07202e2902da046c37f8707",
    "workload.jsonl": "1f58d6a9867369b672d725162165eca4b899ca1d4fce4beea7da3f163d75bb25",
}
EXPECTED_REGRESSIONS = {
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
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def validate_candidates(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    baseline = r3b_source_bytes()
    if hashlib.sha256(baseline).hexdigest() != R3B_SHA256:
        raise ValueError("Frozen R3b baseline identity changed")
    expected = candidate_records(baseline.decode("utf-8"))
    records = manifest.get("candidates", [])
    if manifest.get("baseline_source_sha256") != R3B_SHA256 or len(records) != 6:
        raise ValueError("Expected exactly six verified R4 candidates")
    for entry, known in zip(records, expected):
        tag = known["tag"]
        if entry.get("tag") != tag:
            raise ValueError("Unexpected candidate order or tag")
        if (
            entry.get("solution") != f"{tag}/solution.json"
            or entry.get("kernel") != f"{tag}/kernel.py"
        ):
            raise ValueError("Unexpected candidate paths")
        solution = directory / entry["solution"]
        kernel = directory / entry["kernel"]
        if not solution.resolve().is_relative_to(
            directory
        ) or not kernel.resolve().is_relative_to(directory):
            raise ValueError("Candidate path escaped package")
        if (
            digest(kernel) != known["source_sha256"]
            or entry.get("source_sha256") != known["source_sha256"]
        ):
            raise ValueError(f"Candidate source hash mismatch: {tag}")
        payload = read_json(solution)
        if payload.get("sources") != [
            {"path": "kernel.py", "content": known["source"]}
        ]:
            raise ValueError(f"Embedded candidate source mismatch: {tag}")
        if entry.get("solution_sha256") != digest(solution):
            raise ValueError(f"Candidate package hash mismatch: {tag}")
    return records


def run_owned(command, cwd, log, timeout):
    """Only terminate the process group created for this one call on timeout."""
    if timeout <= 0:
        return {"state": "NOT_RUN", "reason": "budget exhausted"}
    with Path(log).open("xb") as stream:
        stream.write((json.dumps(command, ensure_ascii=False) + "\n").encode("utf-8"))
        stream.flush()
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"),
        )
        try:
            rc = proc.wait(timeout=timeout)
            return {"state": "EXITED", "returncode": rc}
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                # A worker may remain after its parent exits: this is still our group.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait()
            return {"state": "TIMEOUT", "reason": "owned subprocess budget exceeded"}


def official_check(directory, plan, process):
    issues = []
    if process.get("returncode") != 0:
        issues.append(f"Official launcher process: {process}")
    path = directory / "run.json"
    run = read_json(path) if path.is_file() else {}
    if run.get("state") != "PASSED" or run.get("cli_returncode") != 0:
        issues.append("Official run is missing or not PASSED")
    if run.get("official_cli_started") is not True or run.get("issues") != []:
        issues.append("Official execution not confirmed clean")
    if run.get("plan", {}).get("config") != DEFAULT_CONFIG:
        issues.append("Effective official config changed")
    checked = validate_traces(
        directory / "traces.jsonl",
        plan["expected_uuids"],
        plan["definition"],
        plan["solution"],
    )
    issues.extend(checked["issues"])
    if run.get("plan", {}).get("source_sha256") != plan["source_sha256"]:
        issues.append("Evaluated source differs from requested candidate")
    for filename in ("report.html", "official.log", "inputs/kernel.py"):
        if not (directory / filename).is_file():
            issues.append(f"Missing official artifact: {filename}")
    if (directory / "inputs/kernel.py").is_file() and digest(
        directory / "inputs/kernel.py"
    ) != plan["source_sha256"]:
        issues.append("Staged kernel hash mismatch")
    return {"passed": not issues, "issues": issues, "cases": checked["cases"]}


def regression_check(path, entry, process):
    report = read_json(path) if Path(path).is_file() else {}
    cases = report.get("cases", [])
    names = [case.get("name") for case in cases]
    passed = (
        process.get("returncode") == 0
        and report.get("state") == "PASSED"
        and report.get("source_sha256") == entry["source_sha256"]
        and report.get("suite_version") == "r4-boundaries-v1"
        and set(report.get("expected_case_names", [])) == EXPECTED_REGRESSIONS
        and not report.get("issues")
        and len(names) == len(EXPECTED_REGRESSIONS)
        and set(names) == EXPECTED_REGRESSIONS
        and all(case.get("passed") is True for case in cases)
    )
    return {"passed": passed, "report_state": report.get("state"), "process": process}


def shortlist(records):
    """A provisional ordering only, not official aggregate scoring or adoption."""
    values = []
    for entry in records:
        if entry.get("state") != "PASSED":
            continue
        cases = entry["official"]["cases"]
        speeds = [case["performance"]["speedup_factor"] for case in cases]
        if len(speeds) != 2 or not all(math.isfinite(x) and x > 0 for x in speeds):
            continue
        values.append({"tag": entry["tag"], "min_public_speedup": min(speeds)})
    return sorted(values, key=lambda x: x["min_public_speedup"], reverse=True)


def package_results(output):
    """Keep CSV/log/input evidence without huge trace_view JSON or venv files."""
    archive = output / "r4-evidence.zip"
    hashes = {}
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob("*")):
            if not path.is_file() or path.is_symlink() or path == archive:
                continue
            rel = path.relative_to(output)
            if "__pycache__" in rel.parts or path.name == "trace_view.json":
                continue
            if path.suffix.lower() not in (
                ".json",
                ".jsonl",
                ".csv",
                ".log",
                ".html",
                ".py",
            ):
                continue
            hashes[rel.as_posix()] = digest(path)
            z.write(path, rel.as_posix())
        z.writestr("sha256-manifest.json", json.dumps(hashes, indent=2))
    return {"path": str(archive), "sha256": digest(archive), "file_count": len(hashes)}


def evaluate(args):
    output, candidates, sdk, topic = map(
        lambda p: Path(p).resolve(),
        (args.output_dir, args.candidates, args.sdk, args.topic),
    )
    if not 0 < args.budget_seconds <= 3600:
        raise ValueError("Budget must be greater than zero and at most 3600 seconds")
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Output must be a fresh directory with an existing parent")
    records = validate_candidates(candidates)
    if args.dry_run:
        return {
            "state": "DRY_RUN_NOT_EXECUTED",
            "candidates": records,
            "npu_executed": False,
        }
    if sys.platform != "linux":
        raise ValueError("Real R4 execution requires Linux NPU; use --dry-run locally")
    for filename, expected in TOPIC_HASHES.items():
        # Git checkout may use CRLF on Windows; anchor to frozen Git blob LF bytes.
        normalized = (topic / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(normalized).hexdigest() != expected:
            raise ValueError(f"Official topic content changed: {filename}")
    output.mkdir()
    started = time.monotonic()
    deadline = started + args.budget_seconds
    report = {
        "state": "RUNNING",
        "budget_seconds": args.budget_seconds,
        "production_modified": False,
        "recommended": None,
        "scope": "six FP32 experiments; public official tests plus separate boundary regression",
        "candidates": [{"tag": e["tag"], "state": "NOT_RUN"} for e in records],
        "confirmation": [],
        "issues": [],
    }
    save(output / "summary.json", report)

    def official(entry, directory, log):
        plan = prepare_run(
            sdk,
            topic,
            candidates / entry["solution"],
            directory,
            launcher="python",
            python=args.python,
            expected_source_sha256=entry["source_sha256"],
        )
        if plan["expected_uuids"] != ["chunkstate-001", "chunkstate-002"]:
            raise ValueError("This round requires both original public cases in order")
        cmd = [
            args.python,
            str(HERE / "run_kernelbench.py"),
            "--sdk",
            str(sdk),
            "--topic",
            str(topic),
            "--solution",
            str(candidates / entry["solution"]),
            "--output-dir",
            str(directory),
            "--launcher",
            "python",
            "--python",
            args.python,
            "--expect-source-sha256",
            entry["source_sha256"],
        ]
        process = run_owned(cmd, HERE, log, deadline - time.monotonic())
        return official_check(directory, plan, process)

    try:
        for index, entry in enumerate(records):
            if time.monotonic() >= deadline:
                report["issues"].append(
                    "Budget exhausted; remaining candidates NOT_RUN"
                )
                break
            row = report["candidates"][index]
            row.update(source_sha256=entry["source_sha256"], state="RUNNING")
            dest = output / entry["tag"]
            dest.mkdir()
            save(output / "summary.json", report)
            try:
                cmd = [
                    args.python,
                    str(HERE / "run_r4_regressions.py"),
                    "--solution",
                    str(candidates / entry["solution"]),
                    "--definition",
                    str(topic / "definition.json"),
                    "--output",
                    str(dest / "regressions.json"),
                    "--expect-source-sha256",
                    entry["source_sha256"],
                ]
                proc = run_owned(
                    cmd,
                    HERE,
                    dest / "regressions.log",
                    min(600, deadline - time.monotonic()),
                )
                row["regressions"] = regression_check(
                    dest / "regressions.json", entry, proc
                )
                if row["regressions"]["passed"] and time.monotonic() < deadline:
                    row["official"] = official(
                        entry, dest / "official", dest / "official-driver.log"
                    )
                    row["state"] = "PASSED" if row["official"]["passed"] else "FAILED"
                else:
                    row["state"] = "FAILED"
            except Exception as error:
                row.update(state="FAILED", error=f"{type(error).__name__}: {error}")
            save(output / "summary.json", report)
            print(json.dumps({"tag": entry["tag"], "state": row["state"]}), flush=True)
            if row.get("regressions", {}).get("report_state") in (
                "UNAVAILABLE",
                "NOT_RUN",
            ):
                report["issues"].append("NPU unavailable; remaining candidates NOT_RUN")
                break
        report["shortlist"] = shortlist(report["candidates"])
        leader = next(
            (
                v
                for v in report["shortlist"]
                if v["tag"] != SPECS[0][0] and v["min_public_speedup"] > 1.2
            ),
            None,
        )
        baseline_passed = report["candidates"][0]["state"] == "PASSED"
        if leader and baseline_passed:
            for tag in (SPECS[0][0], leader["tag"]):
                if time.monotonic() >= deadline:
                    break
                entry = next(e for e in records if e["tag"] == tag)
                confirmed = official(
                    entry,
                    output / ("confirm-" + tag),
                    output / ("confirm-" + tag + ".log"),
                )
                report["confirmation"].append({"tag": tag, **confirmed})
                save(output / "summary.json", report)
        if any(e["state"] == "NOT_RUN" for e in report["candidates"]):
            report["state"] = "PARTIAL"
        elif all(e["state"] == "PASSED" for e in report["candidates"]):
            report["state"] = "COMPLETED"
        else:
            report["state"] = "COMPLETED_WITH_FAILURES"
        report[
            "adoption_note"
        ] = "No automatic adoption; inspect both rounds, all regressions, and original evidence"
    except Exception as error:
        report["state"] = "FAILED"
        report["issues"].append(f"{type(error).__name__}: {error}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        save(output / "summary.json", report)
        archive = package_results(output)
        save(output / "return.json", archive)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--topic", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--budget-seconds", type=int, default=3600)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["state"] in ("DRY_RUN_NOT_EXECUTED", "COMPLETED") else 1
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"R4 preflight failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
