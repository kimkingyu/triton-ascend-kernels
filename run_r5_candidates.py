"""R5 候选的串行有界 NPU 评测；复用 R4 的官方 CLI 驱动与边界回归，不自动采纳。"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from build_r5_candidates import SPECS, TEMPLATE, TEMPLATE_SHA256, transform_source
from run_r4_candidates import (
    TOPIC_HASHES,
    digest,
    official_check,
    package_results,
    read_json,
    EXPECTED_REGRESSIONS,
    run_owned,
    save,
    shortlist,
)
from run_kernelbench import prepare_run

HERE = Path(__file__).resolve().parent


def validate_candidates(directory, template=TEMPLATE):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    raw = Path(template).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Template differs from frozen R5 source")
    if (
        manifest.get("production_kernel_modified") is not False
        or manifest.get("npu_tested") is not False
        or manifest.get("state") != "BUILT_NOT_NPU_TESTED"
    ):
        raise ValueError("Unexpected candidate manifest state")
    if manifest.get("template_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Candidate package was built from a different template")
    records = manifest.get("candidates", [])
    if len(records) != len(SPECS):
        raise ValueError("Expected exactly {} R5 candidates".format(len(SPECS)))
    source = raw.decode("utf-8")
    validated = []
    for entry, spec in zip(records, SPECS):
        tag = spec[0]
        expected_source = transform_source(source, spec)
        expected_hash = hashlib.sha256(expected_source.encode("utf-8")).hexdigest()
        if entry.get("tag") != tag:
            raise ValueError("Unexpected candidate order or tag")
        if (entry.get("scale_mode"), entry.get("x_load"), entry.get("block_sizes")) != (
            spec[1],
            spec[2],
            list(spec[3]),
        ):
            raise ValueError("Candidate metadata differs from frozen spec")
        if (
            entry.get("solution") != tag + "/solution.json"
            or entry.get("kernel") != tag + "/kernel.py"
        ):
            raise ValueError("Unexpected candidate paths")
        solution = directory / entry["solution"]
        kernel = directory / entry["kernel"]
        if not solution.resolve().is_relative_to(
            directory
        ) or not kernel.resolve().is_relative_to(directory):
            raise ValueError("Candidate path escaped package")
        if (
            digest(kernel) != expected_hash
            or entry.get("source_sha256") != expected_hash
        ):
            raise ValueError("Candidate source hash mismatch: " + tag)
        payload = read_json(solution)
        if payload.get("sources") != [
            {"path": "kernel.py", "content": expected_source}
        ]:
            raise ValueError("Embedded candidate source mismatch: " + tag)
        if entry.get("solution_sha256") != digest(solution):
            raise ValueError("Candidate package hash mismatch: " + tag)
        validated.append(dict(entry))
    return validated


def package_r5_results(output):
    """Keep R5 evidence distinctly named instead of inheriting R4's archive label."""
    result = package_results(output)
    archive = Path(result["path"])
    r5_archive = archive.with_name("r5-evidence.zip")
    archive.replace(r5_archive)
    result["path"] = str(r5_archive)
    result["sha256"] = digest(r5_archive)
    return result


def regression_check(path, entry, process):
    report = read_json(path) if Path(path).is_file() else {}
    cases = report.get("cases", [])
    names = [case.get("name") for case in cases]
    expected_constants = {
        "RUN_R5_SCALE_MODE": entry["scale_mode"],
        "RUN_R5_X_LOAD": entry["x_load"],
        "RUN_R5_BLOCK_SIZES": entry["block_sizes"],
    }
    passed = (
        process.get("returncode") == 0
        and report.get("state") == "PASSED"
        and report.get("source_sha256") == entry["source_sha256"]
        and report.get("suite_version") == "r5-boundaries-v1"
        and report.get("constants") == expected_constants
        and set(report.get("expected_case_names", [])) == EXPECTED_REGRESSIONS
        and not report.get("issues")
        and len(names) == len(EXPECTED_REGRESSIONS)
        and set(names) == EXPECTED_REGRESSIONS
        and all(case.get("passed") is True for case in cases)
    )
    return {"passed": passed, "report_state": report.get("state"), "process": process}


def evaluate(args):
    output, candidates, sdk, topic = map(
        lambda p: Path(p).resolve(),
        (args.output_dir, args.candidates, args.sdk, args.topic),
    )
    if not 0 < args.budget_seconds <= 5400:
        raise ValueError("Budget must be greater than zero and at most 5400 seconds")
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
        raise ValueError("Real R5 execution requires Linux NPU; use --dry-run locally")
    for filename, expected in TOPIC_HASHES.items():
        normalized = (topic / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(normalized).hexdigest() != expected:
            raise ValueError("Official topic content changed: " + filename)
    output.mkdir()
    started = time.monotonic()
    deadline = started + args.budget_seconds
    report = {
        "state": "RUNNING",
        "round": "r5",
        "budget_seconds": args.budget_seconds,
        "production_modified": False,
        "scope": "cube-fused experiments; public official cases plus boundary regression",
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
            row.update(
                source_sha256=entry["source_sha256"],
                scale_mode=entry.get("scale_mode"),
                x_load=entry.get("x_load"),
                block_sizes=entry.get("block_sizes"),
                state="RUNNING",
            )
            dest = output / entry["tag"]
            dest.mkdir()
            save(output / "summary.json", report)
            try:
                cmd = [
                    args.python,
                    str(HERE / "run_r5_regressions.py"),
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
                    min(900, deadline - time.monotonic()),
                )
                row["regressions"] = regression_check(
                    dest / "regressions.json", entry, proc
                )
                if row["regressions"]["passed"] and time.monotonic() < deadline:
                    row["official"] = official(
                        entry, dest / "official", dest / "official-driver.log"
                    )
                    row["state"] = "PASSED" if row["official"]["passed"] else "FAILED"
                elif row["regressions"]["passed"]:
                    row["state"] = "PARTIAL"
                    row["reason"] = "Budget exhausted before official execution"
                else:
                    row["state"] = "FAILED"
            except Exception as error:
                row.update(
                    state="FAILED", error="{}: {}".format(type(error).__name__, error)
                )
            save(output / "summary.json", report)
            print(json.dumps({"tag": entry["tag"], "state": row["state"]}), flush=True)
            if row.get("regressions", {}).get("report_state") in (
                "UNAVAILABLE",
                "NOT_RUN",
            ):
                report["issues"].append("NPU unavailable; remaining candidates NOT_RUN")
                break
        report["experimental_shortlist"] = shortlist(report["candidates"])
        report["shortlist"] = shortlist(
            [row for row in report["candidates"] if row.get("scale_mode") == "fp32_dot"]
        )
        report["precision_policy"] = (
            "BF16 modes are numerical/performance experiments only; passing tolerance "
            "does not certify compliance with the FP32 multiply-add requirement"
        )
        leader = next(
            (
                v
                for v in report["experimental_shortlist"]
                if v["min_public_speedup"] > 1.2
            ),
            None,
        )
        if leader:
            # 冠军候选重测一次，确认不是单次抖动；仍不等于采纳。
            entry = next(e for e in records if e["tag"] == leader["tag"])
            if time.monotonic() < deadline:
                confirmed = official(
                    entry,
                    output / ("confirm-" + leader["tag"]),
                    output / ("confirm-" + leader["tag"] + ".log"),
                )
                report["confirmation"].append({"tag": leader["tag"], **confirmed})
        if any(e["state"] in ("NOT_RUN", "PARTIAL") for e in report["candidates"]):
            report["state"] = "PARTIAL"
        elif all(e["state"] == "PASSED" for e in report["candidates"]):
            report["state"] = "COMPLETED"
        else:
            report["state"] = "COMPLETED_WITH_FAILURES"
        report[
            "adoption_note"
        ] = "No automatic adoption; a human reviews regressions and original evidence"
    except Exception as error:
        report["state"] = "FAILED"
        report["issues"].append("{}: {}".format(type(error).__name__, error))
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        save(output / "summary.json", report)
        save(output / "return.json", package_r5_results(output))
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
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, "R5 preflight failed: {}\n".format(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["state"] in ("DRY_RUN_NOT_EXECUTED", "COMPLETED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
