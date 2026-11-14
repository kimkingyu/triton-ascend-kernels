"""R7 持久化设备 trace 对照；拒绝官方 profiler 的静默 event fallback。"""

import argparse
import ast
import csv
import hashlib
import importlib
import math
import re
import statistics
from pathlib import Path

import run_r7_candidates as runner

SCOPE = "local_device_profile_not_official_score"
CORE_CASES = ("main_k8", "main_k16", "main_k32")
DEFAULT_CASES = CORE_CASES + (
    "chunk_size_8", "chunk_size_32", "chunk_size_128", "chunk_size_256",
)
DEFAULT_TAGS = ("baseline", "vector_fp32", "x_trans")
FIELDS = (
    "kind", "scope", "candidate", "case", "round", "phase", "status",
    "device_ms", "profile_returned_ms", "baseline_before_ms", "baseline_after_ms",
    "baseline_drift_ratio", "baseline_drift_percent", "max_abs_baseline_drift_percent",
    "speedup", "arithmetic_mean_speedup", "rounds_expected", "rounds_completed",
    "cases_expected", "cases_passed", "suite_passed", "trace_dir", "trace_files",
    "source_sha256", "baseline_sha256", "device", "iterations", "warmup",
    "max_absolute_error", "max_relative_error", "tolerance", "error",
)


def comma_names(value):
    names = tuple(part.strip() for part in value.split(","))
    if not names or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        raise argparse.ArgumentTypeError("require nonempty comma-separated names")
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError("duplicate names are not accepted")
    return names


def bounded_int(minimum, maximum):
    def parse(value):
        number = int(value)
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be in [{minimum}, {maximum}]")
        return number
    return parse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluator-src", type=Path, default=runner.EVALUATOR_SRC)
    parser.add_argument("--workload", type=Path, default=runner.TOPIC / "workload.jsonl")
    parser.add_argument("--definition", type=Path, default=runner.TOPIC / "definition.json")
    parser.add_argument("--tags", type=comma_names, default=DEFAULT_TAGS)
    parser.add_argument("--cases", type=comma_names, default=DEFAULT_CASES, help="comma names; core selects main_k8/main_k16/main_k32; public_<workload uuid> selects an explicit public case")
    parser.add_argument("--iterations", type=bounded_int(1, 100), default=10)
    parser.add_argument("--warmup", type=bounded_int(0, 20), default=3)
    parser.add_argument("--rounds", type=bounded_int(1, 3), default=2)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--profile-dir", type=Path, help="fresh persistent trace root; default <CSV stem>_profiles")
    args = parser.parse_args(argv)
    if "baseline" not in args.tags or len(args.tags) < 2:
        parser.error("--tags requires baseline and at least one candidate")
    args.tags = ("baseline",) + tuple(tag for tag in args.tags if tag != "baseline")
    if args.cases == ("core",):
        args.cases = CORE_CASES
    elif "core" in args.cases:
        parser.error("core must be used alone")
    if args.device != "npu" and not (args.device.startswith("npu:") and args.device[4:].isdigit()):
        parser.error("--device requires npu or npu:<index>")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be CSV")
    if args.profile_dir is None:
        args.profile_dir = args.output.with_name(args.output.stem + "_profiles")
    return args


def case_specs(workloads, names=DEFAULT_CASES):
    """Reuse official-generation boundaries; extend only this profiler's input suite."""
    available = {spec["name"]: spec for spec in runner.case_specs(workloads, include_public=True)}
    tolerances = [row["tolerance"] for row in workloads]
    # R7 runner intentionally merged this boundary into tail_and_irregular_dims.
    # Retain its historical name here for explicit --cases selection.
    for spec in runner.regressions.case_specs():
        if spec["name"] == "chunk_size_32":
            available[spec["name"]] = dict(spec, tolerances=tolerances)
    for chunk_size in (8, 16, 32):
        tag = "main_k" + str(chunk_size)
        available[tag] = dict(
            name=tag,
            axes=dict(nheads=128, headdim=64, ngroups=8, dstate=128,
                      nchunks=8, chunk_size=chunk_size, tail_len=chunk_size),
            tolerances=tolerances,
        )
    selected = []
    for name in names:
        if name not in available:
            raise ValueError("Unknown profiling case: " + name)
        spec = available[name]
        if spec.get("zero_chunks") or spec.get("expect_error") or spec.get("all_strided"):
            raise ValueError("No formal device score for empty/invalid or last-dimension-strided stress case: " + name)
        selected.append(spec)
    return selected


def load_performance(source_root):
    module = importlib.import_module("npu_kernelbench.evaluator.performance")
    if not Path(module.__file__).resolve().is_relative_to(Path(source_root).resolve()):
        raise ValueError("Official performance checker imported from unexpected source")
    return module.profile_kernel, module.parse_kernel_durations


def verified_device_profile(fn, inputs, trace_dir, profile_kernel, parse_kernel_durations,
                            *, npu_id=0, iterations=10, warmup=3):
    """The separately parsed persisted trace is mandatory, never result.mean_ms alone."""
    trace_dir = Path(trace_dir).resolve()
    if trace_dir.exists():
        raise ValueError("Refusing existing/stale trace directory: " + str(trace_dir))
    trace_dir.parent.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir()
    result = profile_kernel(
        fn, inputs, npu_id=npu_id, warmup_runs=warmup,
        iterations=iterations, profile_dir=str(trace_dir),
    )
    # Same file families and parser as the official SDK; no alternate timing formula.
    files = sorted([*trace_dir.glob("**/step_trace_time.csv"),
                    *trace_dir.glob("**/kernel_details.csv")])
    if not files or any(not path.is_file() or not path.resolve().is_relative_to(trace_dir) for path in files):
        raise RuntimeError("No persisted device trace CSV; event fallback is not a device score")
    device_ms = parse_kernel_durations(str(trace_dir), iterations=iterations)
    if device_ms is None or not math.isfinite(device_ms) or device_ms <= 0:
        raise RuntimeError("Official device trace parser returned no valid duration; rejecting event fallback")
    returned_ms = float(result.mean_ms)
    if not math.isfinite(returned_ms) or not math.isclose(device_ms, returned_ms, rel_tol=1e-9, abs_tol=1e-12):
        raise RuntimeError("Profiler result differs from persisted device trace; rejecting fallback/mixed timing")
    return dict(device_ms=device_ms, profile_returned_ms=returned_ms,
                trace_dir=str(trace_dir), trace_files=";".join(str(path) for path in files))


def round_comparison(before, after, candidate, *, identity=False):
    values = (before, after, candidate)
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("Round timings must be positive finite device durations")
    anchor = statistics.mean((before, after))
    return dict(
        device_ms=anchor if identity else candidate,
        baseline_before_ms=before, baseline_after_ms=after,
        baseline_drift_ratio=after / before,
        baseline_drift_percent=100 * (after / before - 1),
        speedup=1.0 if identity else anchor / candidate,
    )


def run_profile_matrix(candidates, specs, prepare, check, profile, *, rounds=2, emit=None):
    """Keep every check/trace/round, including failures; no hidden retries or event results."""
    if not 1 <= rounds <= 3 or "baseline" not in candidates:
        raise ValueError("Expected baseline and 1..3 explicit rounds")
    rows = []
    tags = ["baseline"] + [tag for tag in candidates if tag != "baseline"]
    def record(kind, tag, spec, **values):
        row = dict(kind=kind, scope=SCOPE, candidate=tag, case=spec["name"], **values)
        rows.append(row)
        if emit:
            emit(row)
        return row
    for spec in specs:
        checks = {}
        try:
            context = prepare(spec)
            preparation_error = None
        except Exception as error:
            context, preparation_error = None, error
        for tag in tags:
            try:
                if preparation_error is not None:
                    raise preparation_error
                if isinstance(candidates[tag], Exception):
                    raise candidates[tag]
                metrics = check(candidates[tag], spec, context)
                checks[tag] = record("correctness", tag, spec, status="PASS", tolerance=repr(spec["tolerances"]), **metrics)
            except Exception as error:
                checks[tag] = record("correctness", tag, spec,
                    status="FAIL" if isinstance(error, AssertionError) else "ERROR",
                    error=type(error).__name__ + ": " + str(error))
        round_rows = {tag: [] for tag in tags}
        if checks["baseline"]["status"] == "PASS":
            for index in range(1, rounds + 1):
                def attempt(tag, phase):
                    try:
                        measurement = profile(candidates[tag], spec, context, index, phase, tag)
                        if not math.isfinite(measurement["device_ms"]) or measurement["device_ms"] <= 0:
                            raise ValueError("Invalid device measurement")
                        return record("profile", tag, spec, round=index, phase=phase, status="PASS", **measurement)
                    except Exception as error:
                        return record("profile", tag, spec, round=index, phase=phase,
                            status="ERROR", trace_dir=getattr(error, "trace_dir", ""),
                            error=type(error).__name__ + ": " + str(error))
                before = attempt("baseline", "before")
                order = tags[1:] if index % 2 else list(reversed(tags[1:]))
                measured = {}
                for tag in order:
                    if checks[tag]["status"] == "PASS":
                        measured[tag] = attempt(tag, "candidate")
                after = attempt("baseline", "after")
                try:
                    metrics = check(candidates["baseline"], spec, context)
                    stable = record("correctness", "baseline", spec, round=index,
                        phase="after_round", status="PASS", **metrics)
                except Exception as error:
                    stable = record("correctness", "baseline", spec, round=index,
                        phase="after_round", status="FAIL" if isinstance(error, AssertionError) else "ERROR",
                        error=type(error).__name__ + ": " + str(error))
                for tag in tags:
                    try:
                        if checks[tag]["status"] != "PASS":
                            raise RuntimeError("Correctness failed; no device score")
                        session = before if tag == "baseline" else measured[tag]
                        if stable["status"] != "PASS":
                            raise RuntimeError("Baseline became unstable after profiling; no relative score")
                        if any(row["status"] != "PASS" for row in (before, after, session)):
                            raise RuntimeError("Missing valid device trace in this round")
                        comparison = round_comparison(before["device_ms"], after["device_ms"], session["device_ms"], identity=tag == "baseline")
                        row = record("round", tag, spec, round=index, status="PASS", **comparison)
                    except Exception as error:
                        row = record("round", tag, spec, round=index, status="ERROR", error=str(error))
                    round_rows[tag].append(row)
        for tag in tags:
            completed = [row for row in round_rows[tag] if row["status"] == "PASS"]
            passed = checks[tag]["status"] == "PASS" and len(completed) == rounds
            values = dict(status="PASS" if passed else "FAIL", rounds_expected=rounds, rounds_completed=len(completed))
            if passed:
                values.update(device_ms=statistics.mean(row["device_ms"] for row in completed),
                              speedup=statistics.mean(row["speedup"] for row in completed),
                              max_abs_baseline_drift_percent=max(abs(row["baseline_drift_percent"]) for row in completed))
            else:
                values["error"] = "Correctness or required device-profile round failed; no case average"
            record("case", tag, spec, **values)
    return rows


def summarize(rows, tags, case_count):
    cases = [row for row in rows if row["kind"] == "case"]
    suite_passed = case_count > 0 and len(cases) == len(tags) * case_count and all(row["status"] == "PASS" for row in cases)
    summaries = []
    for tag in tags:
        selected = [row for row in cases if row["candidate"] == tag]
        complete = case_count > 0 and len(selected) == case_count and all(row["status"] == "PASS" for row in selected)
        row = dict(kind="summary", scope=SCOPE, candidate=tag, case="ALL",
                   status="PASS" if complete else "FAIL", suite_passed=suite_passed,
                   cases_expected=case_count, cases_passed=sum(value["status"] == "PASS" for value in selected))
        if suite_passed and selected:
            row["arithmetic_mean_speedup"] = statistics.mean(value["speedup"] for value in selected)
        else:
            row["error"] = "At least one suite case failed/missing; all suite averages suppressed"
        summaries.append(row)
    return summaries


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Require a fresh CSV in an existing directory")
    if args.profile_dir.exists() or not args.profile_dir.parent.is_dir():
        raise ValueError("Require a fresh profile directory with an existing parent")
    hashes = {}
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        def emit(row):
            writer.writerow(dict(row, source_sha256=hashes.get(row["candidate"], ""),
                baseline_sha256=hashes.get("baseline", ""), device=args.device,
                iterations=args.iterations, warmup=args.warmup))
            stream.flush()
            if row["kind"] in ("profile", "case"):
                print(row["kind"], row["case"], row.get("round", ""), row["candidate"], row.get("phase", ""), row["status"], row.get("device_ms", ""), row.get("error", ""), flush=True)
        try:
            discovered = runner.discover_candidates(args.candidate_dir)
            if any(tag not in discovered for tag in args.tags):
                raise ValueError("Requested candidate tags are missing: " + ",".join(tag for tag in args.tags if tag not in discovered))
            paths = {tag: discovered[tag] for tag in args.tags}
            hashes.update({tag: hashlib.sha256(path.read_bytes()).hexdigest() for tag, path in paths.items()})
            runner.check_baseline(paths["baseline"])
            reference, workloads, tolerance_type, compute_stats, scan = runner.load_official(args)
            specs = case_specs(workloads, args.cases)
            torch, device = runner.require_npu(args.device)
            profile_kernel, parse_kernel_durations = load_performance(args.evaluator_src)
            modules = {}
            for tag, path in paths.items():
                try:
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                    violations = scan([path.resolve()])
                    if violations:
                        raise AssertionError("Official L1 AST scan: " + "; ".join(violations))
                    modules[tag] = runner.load_candidate(path)
                except Exception as error:
                    modules[tag] = error
            args.profile_dir.mkdir()
            def prepare(spec):
                return runner.prepare_case(reference, spec, device, torch)
            def check(module, spec, context):
                return runner.correctness_check(module, spec, *context, torch, tolerance_type, compute_stats)
            def profile(module, spec, context, round_index, phase, tag):
                inputs = runner.clone_inputs(context[0], torch)
                trace_dir = args.profile_dir / spec["name"] / f"round_{round_index}" / (phase + "_" + tag)
                # Use exactly the run entry point on the checked input, not a special kernel path.
                last_output = [None]
                def invoke():
                    last_output[0] = module.run(**inputs)
                    return last_output[0]
                try:
                    with torch.no_grad():
                        measurement = verified_device_profile(invoke, (), trace_dir,
                            profile_kernel, parse_kernel_durations, npu_id=device.index,
                            iterations=args.iterations, warmup=args.warmup)
                    # Check the actual final profiled output outside the trace region.
                    # Holding one output adds no reference computation to device timing.
                    _, metrics = runner.check_output(last_output[0], context[1], inputs,
                        torch, tolerance_type, compute_stats, spec["tolerances"])
                    measurement.update(metrics)
                    return measurement
                except Exception as error:
                    error.trace_dir = str(trace_dir.resolve())
                    raise
            rows = run_profile_matrix(modules, specs, prepare, check, profile, rounds=args.rounds, emit=emit)
            summaries = summarize(rows, args.tags, len(specs))
        except Exception as error:
            summaries = [dict(kind="summary", scope=SCOPE, candidate=tag, case="STARTUP",
                status="ERROR", suite_passed=False, error=type(error).__name__ + ": " + str(error)) for tag in args.tags]
        for row in summaries:
            emit(row)
            print(row["candidate"], row["status"], row.get("arithmetic_mean_speedup", ""), row.get("error", ""))
    print(SCOPE + "; persistent traces: " + str(args.profile_dir.resolve()))
    return 0 if all(row["status"] == "PASS" and row["suite_passed"] for row in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
