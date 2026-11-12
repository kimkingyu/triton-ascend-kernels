#!/usr/bin/env python3
"""Stream official chunk profiler CSVs; never extract or read trace_view.json.

Only the Python standard library is required. Bare step-trace headers deliberately
retain an unknown unit. The /1000 comparison is an explicit arithmetic check of
this evaluator's reported metric, not an assertion of end-to-end latency.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile


PREFIX = "chunk-official-001/"
FILES = ("kernel_details", "step_trace_time", "op_statistic", "api_statistic")
KERNEL_METRICS = (
    "Duration(us)",
    "aiv_scalar_time(us)",
    "aiv_scalar_ratio",
    "aic_mac_time(us)",
)
NOTES = [
    "Official Computing-based performance is not end-to-end wall-clock latency.",
    "Bare Computing/Free headers provide no explicit unit; /1000 is checked "
    "against traces latency_ms, not silently treated as a header unit.",
    "Hardware counters remain separate; no counter addition, wall-time "
    "partition, causal diagnosis, or misconduct inference is made.",
    "Ratio statistics are unweighted row statistics, not duration-weighted ratios.",
]


def warn(warnings, message):
    """Deduplicate warnings, including repeated bad cells in large tables."""
    warnings.add(message)


def number(value, warnings, context):
    """Return a finite nonnegative measurement or None, with a warning."""
    try:
        if isinstance(value, bool) or value is None or str(value).strip() == "":
            raise ValueError
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError
        return result
    except (TypeError, ValueError, OverflowError):
        warn(warnings, context + ": missing/invalid/nonfinite/negative numeric value")
        return None


def accumulator():
    return {"count": 0, "missing": 0, "total": 0.0, "min": None, "max": None}


def accumulate(state, value):
    if value is None:
        state["missing"] += 1
        return
    state["count"] += 1
    state["total"] += value
    state["min"] = value if state["min"] is None else min(state["min"], value)
    state["max"] = value if state["max"] is None else max(state["max"], value)


def statistics(state, warnings, context, additive=True):
    """Incomplete aggregates are null rather than misleading partial totals."""
    valid = bool(state["count"]) and not state["missing"]
    if not math.isfinite(state["total"]):
        warn(warnings, context + ": aggregate overflow")
        valid = False
    result = {
        "valid_count": state["count"],
        "missing_count": state["missing"],
        "mean": state["total"] / state["count"] if valid else None,
        "min": state["min"] if valid else None,
        "max": state["max"] if valid else None,
    }
    if additive:
        result["sum"] = state["total"] if valid else None
    return result


def header_unit(header):
    match = re.search(r"\((us|ms|ns|%)\)$", header)
    return match.group(1) if match else None


def require_columns(headers, required, warnings, context):
    for column in required:
        if column not in headers:
            warn(warnings, context + ": missing column " + column)


def summarize_kernels(headers, rows):
    """Pure streaming reduction over DictReader-like rows, grouped by step/type."""
    warnings = set()
    require_columns(
        headers,
        ("Step Id", "Device_id", "Type") + KERNEL_METRICS,
        warnings,
        "kernel_details",
    )
    totals = {key: accumulator() for key in KERNEL_METRICS}
    types, steps = {}, {}
    count = 0
    for row in rows:
        count += 1
        kind = row.get("Type") or "<missing>"
        if kind == "<missing>":
            warn(warnings, "kernel_details: missing Type value")
        types.setdefault(
            kind,
            {
                "kernel_count": 0,
                "metrics": {key: accumulator() for key in KERNEL_METRICS},
            },
        )
        types[kind]["kernel_count"] += 1
        step = (row.get("Device_id") or "<missing>", row.get("Step Id") or "<missing>")
        if "<missing>" in step:
            warn(warnings, "kernel_details: missing device/step value")
        steps.setdefault(
            step,
            {
                "device_id": step[0],
                "step": step[1],
                "kernel_count": 0,
                "type_counts": {},
            },
        )
        steps[step]["kernel_count"] += 1
        by_type = steps[step]["type_counts"]
        by_type[kind] = by_type.get(kind, 0) + 1
        for key in KERNEL_METRICS:
            value = number(row.get(key), warnings, "kernel_details: " + key)
            accumulate(totals[key], value)
            accumulate(types[kind]["metrics"][key], value)

    def finish(values):
        return {
            key: {
                "header": key,
                "unit": header_unit(key),
                "statistics": statistics(
                    state, warnings, key, additive=not key.endswith("_ratio")
                ),
            }
            for key, state in values.items()
        }

    metrics = finish(totals)
    for group in types.values():
        group["metrics"] = finish(group["metrics"])
    if not count:
        warn(warnings, "kernel_details: empty table")
    return {
        "headers": list(headers),
        "kernel_count": count,
        "step_count": len(steps) if "Step Id" in headers else None,
        "steps": [steps[key] for key in sorted(steps)],
        "types": types,
        "metrics": metrics,
        "warnings": sorted(warnings),
    }


def summarize_steps(headers, rows):
    """Keep Computing and Free independent and preserve the literal headers."""
    warnings = set()
    require_columns(
        headers, ("Device_id", "Step", "Computing", "Free"), warnings, "step_trace_time"
    )
    states = {key: accumulator() for key in ("Computing", "Free")}
    samples, seen = [], set()
    for row in rows:
        sample = {"device_id": row.get("Device_id"), "step": row.get("Step")}
        key = (sample["device_id"], sample["step"])
        if not all(key):
            warn(warnings, "step_trace_time: missing device/step value")
        if key in seen:
            warn(warnings, "step_trace_time: duplicate device/step")
        seen.add(key)
        for metric, state in states.items():
            value = number(row.get(metric), warnings, "step_trace_time: " + metric)
            sample[metric] = value
            accumulate(state, value)
        samples.append(sample)
    metrics = {}
    for key, state in states.items():
        unit = header_unit(key)
        if unit is None:
            warn(warnings, "step_trace_time: " + key + " header has no explicit unit")
        metrics[key] = {
            "header": key,
            "unit": unit,
            "statistics": statistics(state, warnings, key),
        }
    return {
        "headers": list(headers),
        "sample_count": len(samples),
        "samples": samples,
        "metrics": metrics,
        "warnings": sorted(warnings),
    }


def summarize_statistic(headers, rows, category):
    """Retain the small official op/API table without adding unlike counters."""
    warnings = set()
    numeric = (
        (
            "Count",
            "Total Time(us)",
            "Min Time(us)",
            "Avg Time(us)",
            "Max Time(us)",
            "Ratio(%)",
        )
        if category == "op_statistic"
        else ("Time(us)", "Count", "Avg(us)", "Min(us)", "Max(us)", "Variance")
    )
    require_columns(headers, numeric, warnings, category)
    output = []
    for row in rows:
        result = {key: value for key, value in row.items() if key not in numeric}
        for key in numeric:
            result[key] = number(row.get(key), warnings, category + ": " + key)
        output.append(result)
    return {
        "headers": list(headers),
        "units": {key: header_unit(key) for key in numeric},
        "rows": output,
        "warnings": sorted(warnings),
    }


def compare_performance(steps, performance, role):
    """Validate the required ten-sample mean/1000 check; never fabricate units."""
    warnings = set()
    field = "reference_latency_ms" if role == "ref" else "latency_ms"
    reported = number(performance.get(field), warnings, "traces: " + field)
    mean = steps["metrics"]["Computing"]["statistics"]["mean"]
    converted = mean / 1000 if mean is not None else None
    ten = steps["sample_count"] == 10
    if not ten:
        warn(warnings, "Computing comparison requires exactly 10 samples")
    duplicate = "step_trace_time: duplicate device/step" in steps["warnings"]
    match = (
        None
        if converted is None or reported is None
        else math.isclose(converted, reported, rel_tol=1e-9, abs_tol=1e-6)
    )
    if match is False:
        warn(warnings, "Computing mean / 1000 does not match " + field)
    sample_match = None
    if role == "sol":
        durations = performance.get("durations")
        if not isinstance(durations, list) or len(durations) != 10:
            warn(warnings, "traces: durations requires 10 samples")
        else:
            values = [
                number(value, warnings, "traces: durations") for value in durations
            ]
            samples = [row["Computing"] for row in steps["samples"]]
            sample_match = len(samples) == 10 and all(
                a is not None
                and b is not None
                and math.isclose(a / 1000, b, rel_tol=1e-9, abs_tol=1e-6)
                for a, b in zip(samples, values)
            )
            if not sample_match:
                warn(warnings, "Computing / 1000 samples differ from traces durations")
    passed = ten and not duplicate and match is True
    if role == "sol":
        passed = passed and sample_match is True
    return {
        "passed": passed,
        "sample_count": steps["sample_count"],
        "conversion_basis": "official_parser_assumed_us",
        "conversion_rule": "performance.parse_kernel_durations: raw / 1000",
        "computing_raw_mean_div_1000": converted,
        "trace_field": field,
        "trace_latency_ms": reported,
        "mean_matches": match,
        "duration_samples_match": sample_match,
        "warnings": sorted(warnings),
    }


def csv_summary(archive, name, category):
    with archive.open(name) as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text:
            reader = csv.DictReader(text)
            headers = reader.fieldnames or []
            if len(set(headers)) != len(headers):
                raise ValueError("Duplicate CSV columns: " + name)
            if category == "kernel_details":
                return summarize_kernels(headers, reader)
            if category == "step_trace_time":
                return summarize_steps(headers, reader)
            return summarize_statistic(headers, reader, category)


def reject_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def analyze_zip(archive):
    """Analyze an open ZipFile; only exact allow-listed profiler files are opened."""
    names = [item.filename for item in archive.infolist() if not item.is_dir()]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive member names")
    trace_name = PREFIX + "traces.jsonl"
    if trace_name not in names:
        raise ValueError("Missing official chunk traces.jsonl")
    traces = {}
    with archive.open(trace_name) as binary:
        for raw in binary:
            if not raw.strip():
                continue
            row = json.loads(raw, parse_constant=reject_constant)
            case = row["workload"]["uuid"]
            if not isinstance(case, str) or not re.fullmatch(r"[\w-]+", case):
                raise ValueError("Invalid workload UUID")
            if case in traces:
                raise ValueError("Duplicate trace workload: " + case)
            performance = row.get("evaluation", {}).get("performance")
            if not isinstance(performance, dict):
                raise ValueError("Missing trace performance: " + case)
            traces[case] = performance
    if not traces:
        raise ValueError("Empty official chunk traces: cannot validate performance")
    selected = {}
    warnings = set()
    for name in names:
        path = PurePosixPath(name)
        if not name.startswith(PREFIX) or ".." in path.parts:
            continue
        if path.name not in {category + ".csv" for category in FILES}:
            continue
        if path.parent.name != "ASCEND_PROFILER_OUTPUT":
            continue
        parts = path.parts
        if "profile" not in parts:
            continue
        index = parts.index("profile")
        if index + 4 != len(parts) - 1:
            continue
        case_role = parts[index + 1]
        for case in traces:
            for role in ("ref", "sol"):
                if case_role != case + "_" + role:
                    continue
                category = path.stem
                key = (case, role, category)
                if key in selected:
                    raise ValueError("Ambiguous profiler CSV: " + str(key))
                selected[key] = name
    cases = {}
    for case, performance in traces.items():
        cases[case] = {}
        for role in ("ref", "sol"):
            result = {"sources": {}}
            for category in FILES:
                name = selected.get((case, role, category))
                result["sources"][category] = name
                result[category] = (
                    csv_summary(archive, name, category) if name else None
                )
                if name is None:
                    warn(warnings, f"{case}/{role}: missing {category}.csv")
                else:
                    warnings.update(
                        f"{case}/{role}: {message}"
                        for message in result[category]["warnings"]
                    )
            steps = result["step_trace_time"]
            result["performance_check"] = (
                compare_performance(steps, performance, role)
                if steps is not None
                else None
            )
            if result["performance_check"]:
                warnings.update(
                    f"{case}/{role}: {message}"
                    for message in result["performance_check"]["warnings"]
                )
            cases[case][role] = result
    checks = [
        role["performance_check"] for case in cases.values() for role in case.values()
    ]
    return {
        "schema_version": 1,
        "scope": PREFIX,
        "notes": NOTES,
        "performance_consistent": all(check and check["passed"] for check in checks),
        "cases": cases,
        "warnings": sorted(warnings),
    }


def analyze_archive(path, expect_sha256=None):
    """Hash the archive incrementally before opening or reading any ZIP member."""
    if expect_sha256 is not None and not re.fullmatch(
        r"[0-9a-fA-F]{64}", expect_sha256
    ):
        raise ValueError("Expected SHA256 must contain 64 hexadecimal characters")
    with open(path, "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        actual = digest.hexdigest()
        if expect_sha256 is not None and actual != expect_sha256.lower():
            raise ValueError("Archive SHA256 mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            result = analyze_zip(archive)
    result["archive_sha256"] = actual
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expect-sha256")
    parser.add_argument(
        "--output", type=Path, help="Write a NEW JSON file exclusively; default: stdout"
    )
    args = parser.parse_args(argv)
    try:
        if args.output is not None and args.output.exists():
            raise ValueError("Refusing to overwrite output: " + str(args.output))
        result = analyze_archive(args.archive, args.expect_sha256)
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(text)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as output:
                output.write(text)
        return 0 if result["performance_consistent"] else 1
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
