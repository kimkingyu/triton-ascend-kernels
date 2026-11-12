#!/usr/bin/env python3
"""Check returned evidence without running any returned Python or accelerator code."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import zipfile

try:
    from . import run_kernelbench as runner
except ImportError:
    import run_kernelbench as runner

SOURCE_SHA256 = "0267bf201d47b9b4832a50ab46cac65a7462f15db7904733fa79e7256ff1e1da"
PHASES = ("demo-official-001", "chunk-official-001")
PROTECTED = {"torch", "torch-npu", "triton-ascend", "numpy"}
DEFAULT_BUNDLE = (
    Path(__file__).resolve().parents[5]
    / ".narrafork/artifacts/kernelbench-ready-bundle.zip"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_json(archive, name):
    return json.loads(archive.read(name))


def safe_inventory(archive):
    seen, total = set(), 0
    for info in archive.infolist():
        name = info.filename
        path = PurePosixPath(name)
        if (
            not name
            or name in seen
            or "\\" in info.orig_filename
            or "\x00" in info.orig_filename
            or name.rstrip("/") != path.as_posix()
            or path.as_posix() == "."
            or ":" in name
            or path.is_absolute()
            or ".." in path.parts
            or stat.S_ISLNK(info.external_attr >> 16)
        ):
            raise ValueError(f"Unsafe/duplicate ZIP entry: {name}")
        total += info.file_size
        if info.file_size > 2 * 1024**3 or total > 4 * 1024**3:
            raise ValueError("ZIP expansion exceeds safety limit")
        seen.add(name)
    return {info.filename for info in archive.infolist() if not info.is_dir()}


def validate_environment(probe, integrity):
    issues = []
    device = probe.get("device_name")
    if (
        probe.get("npu_available") is not True
        or not isinstance(device, str)
        or not re.search(r"ascend|910|310", device, re.I)
    ):
        issues.append("No recorded available Ascend NPU/device identity")
    smi = probe.get("npu_smi", {})
    if smi.get("returncode") != 0 or not smi.get("stdout", "").strip():
        issues.append("Missing successful npu-smi info evidence")
    if not isinstance(probe.get("cann_environment"), dict):
        issues.append("Missing CANN environment probe")
    before, after = integrity.get("before", {}), integrity.get("after", {})
    if (
        not isinstance(before, dict)
        or not isinstance(after, dict)
        or set(before) != PROTECTED
        or before != after
        or before != integrity.get("venv_before")
        or before != probe.get("libraries")
        or integrity.get("unchanged") is not True
    ):
        issues.append("Protected library before/after snapshots differ or are missing")
    else:
        for name, entry in before.items():
            if (
                not isinstance(entry, dict)
                or not entry.get("version")
                or not entry.get("module_version")
                or not entry.get("module_file")
                or not re.fullmatch(
                    r"[0-9a-f]{64}", str(entry.get("module_sha256", ""))
                )
            ):
                issues.append(f"Incomplete protected library fingerprint: {name}")
            if (
                isinstance(entry, dict)
                and entry.get("record_sha256") is not None
                and not re.fullmatch(r"[0-9a-f]{64}", str(entry["record_sha256"]))
            ):
                issues.append(f"Invalid RECORD fingerprint: {name}")
    return issues


def check_stage(archive, trusted, phase, kernel_sha256):
    issues = []
    prefix = phase + "/"
    demo = phase == PHASES[0]
    result = {
        "passed": False,
        "state": "MISSING",
        "issues": issues,
        "profiler_csv_files": sorted(
            name
            for name in archive.namelist()
            if name.startswith(prefix)
            and "profile" in PurePosixPath(name).parts[1:-1]
            and name.lower().endswith(".csv")
        ),
    }
    required = (
        "run.json",
        "traces.jsonl",
        "official.log",
        "report.html",
        "stdout.log",
        "stderr.log",
        "config.json",
        "inputs/kernel.py",
        "inputs/definition.json",
        "inputs/workload.jsonl",
        "inputs/solution.json",
    )
    missing = [name for name in required if prefix + name not in archive.namelist()]
    if missing:
        issues.append(f"Missing official artifacts: {missing}")
    if prefix + "run.json" not in archive.namelist():
        return result
    try:
        run = load_json(archive, prefix + "run.json")
        result["state"] = run.get("state")
        if (
            run.get("state") != "PASSED"
            or run.get("official_cli_started") is not True
            or run.get("official_cli_attempted") is not True
            or type(run.get("cli_returncode")) is not int
            or run.get("cli_returncode") != 0
            or run.get("issues") != []
        ):
            issues.append(
                "run.json does not record an issue-free successful official execution"
            )
        plan = run["plan"]
        topic = (
            "evaluator/npu-kernelbench/tests/samples/matmul_triton" if demo else "topic"
        )
        solution_path = topic + "/solution.json" if demo else "candidate/solution.json"
        definition = load_json(trusted, topic + "/definition.json")
        solution = load_json(trusted, solution_path)
        workloads = [
            json.loads(line)
            for line in trusted.read(topic + "/workload.jsonl").decode().splitlines()
            if line.strip()
        ]
        expected = [row["uuid"] for row in (workloads[:2] if demo else workloads)]
        if (
            len(expected) != 2
            or plan.get("expected_uuids") != expected
            or plan.get("definition") != definition["name"]
            or plan.get("solution") != solution["name"]
            or plan.get("demo") is not demo
            or plan.get("launcher") != "python"
        ):
            issues.append("Evaluation plan differs from trusted public two-case inputs")
        for filename, trusted_name in (
            ("definition.json", topic + "/definition.json"),
            ("workload.jsonl", topic + "/workload.jsonl"),
            ("solution.json", solution_path),
        ):
            content = archive.read(prefix + "inputs/" + filename)
            if content != trusted.read(trusted_name) or plan.get(
                "input_sha256", {}
            ).get(filename) != digest(content):
                issues.append(f"Input/plan SHA-256 mismatch: {filename}")
        source = archive.read(prefix + "inputs/kernel.py")
        embedded = solution["sources"][0]["content"].encode()
        if source != embedded or plan.get("source_sha256") != digest(source):
            issues.append("Evaluated kernel differs from embedded official solution")
        if not demo and digest(source) != kernel_sha256:
            issues.append(
                "Evaluated inputs/kernel.py differs from local production kernel.py"
            )
        if (
            load_json(archive, prefix + "config.json") != runner.DEFAULT_CONFIG
            or plan.get("config") != runner.DEFAULT_CONFIG
        ):
            issues.append("Evaluation config differs from production runner defaults")
        # Do not import or execute the returned runner; use this local trusted one.
        with tempfile.TemporaryDirectory(prefix="verify-official-traces-") as directory:
            traces = Path(directory) / "traces.jsonl"
            if prefix + "traces.jsonl" in archive.namelist():
                traces.write_bytes(archive.read(prefix + "traces.jsonl"))
            result["trace_validation"] = runner.validate_traces(
                traces, expected, definition["name"], solution["name"]
            )
        issues.extend(result["trace_validation"]["issues"])
        # Validate all retained artifacts against the runner's own inventory.
        hashes = run.get("artifact_sha256")
        if not isinstance(hashes, dict):
            issues.append("Missing run.json artifact inventory")
        else:
            for relative in hashes:
                retained = (
                    PurePosixPath(relative).suffix.lower()
                    in {".json", ".jsonl", ".log", ".html", ".csv", ".py"}
                    or "inputs" in PurePosixPath(relative).parts
                )
                if retained and prefix + relative not in archive.namelist():
                    issues.append(
                        f"Missing retained artifact listed by run.json: {relative}"
                    )
            for name in archive.namelist():
                if (
                    not name.startswith(prefix)
                    or name.endswith("/")
                    or name == prefix + "run.json"
                ):
                    continue
                relative = name[len(prefix) :]
                if hashes.get(relative) != digest(archive.read(name)):
                    issues.append(f"run.json artifact hash mismatch: {relative}")
        provenance = run.get("provenance", {})
        sdk_prefix = "evaluator/npu-kernelbench/"
        sdk_hashes = {
            name[len(sdk_prefix) :]: digest(trusted.read(name))
            for name in trusted.namelist()
            if name.startswith(sdk_prefix + "src/npu_kernelbench/")
            and name.endswith(".py")
        }
        if provenance.get("sdk_sha256") != sdk_hashes or provenance.get(
            "pyproject_sha256"
        ) != digest(trusted.read(sdk_prefix + "pyproject.toml")):
            issues.append("SDK provenance differs from trusted bundle")
        env_packages = run.get("environment", {}).get("packages", {})
        result["environment_packages"] = env_packages
    except (KeyError, TypeError, ValueError, AttributeError, UnicodeError) as error:
        issues.append(f"Invalid stage evidence: {type(error).__name__}: {error}")
    result["passed"] = not issues
    return result


def verify_return(
    path,
    *,
    bundle=DEFAULT_BUNDLE,
    kernel=Path(__file__).with_name("kernel.py"),
    expected_sha256=None,
):
    report = {
        "passed": False,
        "state": "FAILED",
        "issues": [],
        "stages": {},
        "profiler_csv_files": [],
        "evidence_note": "Checks recorded evidence and consistency only; unsigned self-reported NPU/library probes are not independent hardware attestation. No score is inferred.",
    }
    try:
        report["return_sha256"] = runner.sha256(path)
        if expected_sha256 and report["return_sha256"] != expected_sha256.lower():
            raise ValueError("Return archive SHA-256 mismatch")
        kernel_sha256 = runner.sha256(kernel)
        report["production_source_sha256"] = kernel_sha256
        if kernel_sha256 != SOURCE_SHA256:
            raise ValueError(
                "Local production kernel differs from the pinned production source"
            )
        with zipfile.ZipFile(path) as archive, zipfile.ZipFile(bundle) as trusted:
            names = safe_inventory(archive)
            report["profiler_csv_files"] = sorted(
                name
                for name in names
                if any(name.startswith(phase + "/") for phase in PHASES)
                and "profile" in PurePosixPath(name).parts[1:-1]
                and name.lower().endswith(".csv")
            )
            if archive.testzip() is not None:
                raise ValueError("Corrupt return ZIP")
            hashes = load_json(archive, "sha256-manifest.json")["files_sha256"]
            if set(hashes) != names - {"sha256-manifest.json"}:
                raise ValueError("Return inventory differs from SHA-256 manifest")
            for name, expected in hashes.items():
                if digest(archive.read(name)) != expected:
                    raise ValueError(f"Return member SHA-256 mismatch: {name}")
            probe = load_json(archive, "env_probe.json")
            integrity = load_json(archive, "library_integrity.json")
            report["environment_issues"] = validate_environment(probe, integrity)
            report["issues"].extend(report["environment_issues"])
            if archive.read("manifest.json") != trusted.read("manifest.json"):
                report["issues"].append(
                    "Cloud bundle manifest differs from local trusted bundle"
                )
            for phase in PHASES:
                checked = check_stage(archive, trusted, phase, kernel_sha256)
                report["stages"][phase] = checked
                report["issues"].extend(
                    f"{phase}: {issue}" for issue in checked["issues"]
                )
                packages = checked.get("environment_packages", {})
                normalized = {
                    name.lower().replace("_", "-"): value
                    for name, value in packages.items()
                }
                for name, fingerprint in integrity.get("before", {}).items():
                    if normalized.get(name) != fingerprint.get("version"):
                        report["issues"].append(
                            f"{phase}: runtime protected version mismatch: {name}"
                        )
            report["passed"] = not report["issues"] and all(
                report["stages"][phase]["passed"] for phase in PHASES
            )
            report["state"] = "PASSED" if report["passed"] else "FAILED"
    except (
        OSError,
        zipfile.BadZipFile,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        UnicodeError,
    ) as error:
        report["issues"].append(f"{type(error).__name__}: {error}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument(
        "--kernel", type=Path, default=Path(__file__).with_name("kernel.py")
    )
    parser.add_argument("--expect-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = verify_return(
        args.archive,
        bundle=args.bundle,
        kernel=args.kernel,
        expected_sha256=args.expect_sha256,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
