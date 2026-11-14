"""R7 同输入 NPU 对照；只输出 CSV，local relative 不是官方成绩。"""

import argparse
import ast
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import statistics
import sys
import types
import uuid
from pathlib import Path

import run_r4_regressions as regressions

def default_paths(directory):
    """Resolve repository checkout or a standalone flat bundle without depth assumptions."""
    directory = Path(directory).resolve()
    suffix = Path("competitions/01_official/2026TritonAscendOpDevChallenge/03_chunk_state_fwd/kingkingyu")
    root = next((parent for parent in directory.parents if parent / suffix == directory), directory)
    if root == directory:
        return root, directory / "topic", directory / "evaluator/src"
    topic = root / ".narrafork/references/triton-competition-official/公开案例题/Mamba-2 分块状态算子"
    evaluator = root / ".narrafork/references/ascend-kernelgen-evaluator/npu-kernelbench/src"
    return root, topic, evaluator


HERE = Path(__file__).resolve().parent
ROOT, TOPIC, EVALUATOR_SRC = default_paths(HERE)
BASELINE_SHA256 = "7f6b7285fd3af71ff2f073ef8d5d71a29691f2dc59db47b4275b53777e997750"
SCOPE = "local_relative_arithmetic_mean_not_official_score"
FIELDS = (
    "kind", "scope", "candidate", "case", "status", "source_sha256",
    "baseline_sha256", "device", "warmup", "repeats", "event_median_ms",
    "baseline_event_median_ms", "speedup", "arithmetic_mean_speedup",
    "cases_expected", "cases_passed", "max_absolute_error", "max_relative_error",
    "tolerance", "error",
)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh CSV path")
    parser.add_argument("--device", default="npu", help="npu or npu:<index>; no CPU fallback")
    parser.add_argument("--repeats", type=positive_int, default=7)
    parser.add_argument("--warmup", type=nonnegative_int, default=3)
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--include-public", action="store_true")
    parser.add_argument("--evaluator-src", type=Path, default=EVALUATOR_SRC)
    parser.add_argument("--workload", type=Path, default=TOPIC / "workload.jsonl")
    parser.add_argument("--definition", type=Path, default=TOPIC / "definition.json")
    args = parser.parse_args(argv)
    if args.device != "npu" and not (
        args.device.startswith("npu:") and args.device[4:].isdigit()
    ):
        parser.error("--device requires npu or npu:<index>")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV file")
    return args


def discover_candidates(directory):
    """Accept isolated tag/kernel.py or flat tag.py; never import during discovery."""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError("Candidate directory does not exist: " + str(directory))
    paths = {}
    for path in sorted(directory.glob("*.py")):
        if not path.name.startswith("_"):
            paths[path.stem] = path
    for path in sorted(directory.glob("*/kernel.py")):
        tag = path.parent.name
        if tag in paths:
            raise ValueError("Ambiguous candidate tag: " + tag)
        paths[tag] = path
    if "baseline" not in paths or len(paths) < 2:
        raise ValueError("Need baseline/kernel.py (or baseline.py) and at least one candidate")
    return {tag: paths[tag] for tag in sorted(paths, key=lambda tag: (tag != "baseline", tag))}


def check_baseline(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != BASELINE_SHA256:
        raise ValueError("Frozen baseline SHA256 mismatch: " + digest)
    return digest


def load_candidate(path):
    # Distinct module names keep Triton globals and JIT caches independent.
    name = "_r7_candidate_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        if not callable(getattr(module, "run", None)):
            raise ValueError("Candidate has no callable run")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_official(args):
    source_root = args.evaluator_src.resolve()
    if not (source_root / "npu_kernelbench/evaluator/correctness.py").is_file():
        raise ValueError("Official evaluator source missing: " + str(source_root))
    sys.path.insert(0, str(source_root))
    correctness = importlib.import_module("npu_kernelbench.evaluator.correctness")
    anti_hack = importlib.import_module("npu_kernelbench.evaluator.anti_hack")
    workload_module = importlib.import_module("npu_kernelbench.data.workload")
    # An already-imported SDK from elsewhere must not silently change the checks.
    for module in (correctness, anti_hack, workload_module):
        if not Path(module.__file__).resolve().is_relative_to(source_root):
            raise ValueError("Official checker imported from unexpected source")
    workloads = [json.loads(line) for line in args.workload.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not workloads or any("tolerance" not in row for row in workloads):
        raise ValueError("Official workloads/tolerances missing")
    definition = json.loads(args.definition.read_text(encoding="utf-8"))
    source = definition["reference"]
    module = types.ModuleType("_r7_official_reference_" + uuid.uuid4().hex)
    sys.modules[module.__name__] = module
    exec(compile(source, str(args.definition) + "::reference", "exec"), module.__dict__)
    return module, workloads, workload_module.ToleranceSpec, correctness.compute_error_stats, anti_hack.run_ast_scan


def case_specs(workloads, include_public=False):
    """Bounded boundary suite; non-divisible feature tiles are valid, H%G is not."""
    tolerances = [row["tolerance"] for row in workloads]
    # Apply every actual official tolerance to extra cases, not an invented loose gate.
    cases = []
    for spec in regressions.case_specs():
        if spec["name"] in ("varlen", "chunk_size_32", "grouped_B_per_head", "noncontiguous_seqlen_head"):
            # Tail/irregular covers K=32; all-strided covers the strided layout.
            # Keep the default suite bounded instead of repeating equivalent axes.
            continue
        spec["tolerances"] = tolerances
        cases.append(spec)
    base = dict(nheads=4, headdim=13, ngroups=2, dstate=17)
    cases.append(dict(name="chunk_size_256", axes=dict(base, chunk_size=256, nchunks=3, tail_len=5), tolerances=tolerances))
    cases.append(dict(name="varlen_small", axes=dict(base, chunk_size=256, varlen_mode=1), tolerances=tolerances))
    cases.append(dict(name="all_inputs_noncontiguous", axes=dict(base, chunk_size=16, nchunks=3, tail_len=5), all_strided=True, tolerances=tolerances))
    cases.append(dict(name="invalid_gqa_nondivisible", axes=dict(base, chunk_size=16, nchunks=3, tail_len=5), invalid_gqa=True, expect_error=True, tolerances=tolerances))
    cases.sort(key=lambda spec: (spec["name"] != "single_token", spec["axes"].get("nchunks", 4) * spec["axes"]["chunk_size"] * spec["axes"]["nheads"]))
    if include_public:
        for row in workloads:
            cases.append(dict(name="public_" + row["uuid"], axes=row["axes"], tolerances=[row["tolerance"]]))
    names = [spec["name"] for spec in cases]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate case names")
    return cases


def require_npu(device):
    torch = importlib.import_module("torch")
    importlib.import_module("torch_npu")
    device = torch.device("npu:0" if device == "npu" else device)
    if not torch.npu.is_available() or device.index >= torch.npu.device_count():
        raise RuntimeError("Requested NPU unavailable; no fallback")
    torch.npu.set_device(device)
    torch.npu.synchronize()
    return torch, device


def clone_inputs(inputs, torch):
    """Preserve noncontiguous strides, including holes, and separate candidate storage."""
    result = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            target = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=value.device)
            target.copy_(value)
            result[key] = target
        else:
            result[key] = value
    return result


def prepare_case(reference, spec, device, torch):
    inputs = regressions.make_inputs(reference, spec, device, torch)
    if spec.get("all_strided"):
        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor):
                target = torch.empty_strided(value.shape, tuple(stride * 2 for stride in value.stride()), dtype=value.dtype, device=value.device)
                target.copy_(value)
                inputs[key] = target
    if spec.get("invalid_gqa"):
        # H=4, G=3 is invalid; no numerical oracle or speedup is applicable.
        inputs["B"] = inputs["B"].repeat(1, 2, 1)[:, :3, :].contiguous()
        return inputs, None
    cpu_inputs = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
    with torch.no_grad():
        expected = reference.run(**cpu_inputs)
    return inputs, expected


def check_output(actual, expected, inputs, torch, tolerance_type, compute_stats, tolerances):
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        raise AssertionError("Output and oracle must be tensors")
    if actual.shape != expected.shape or actual.dtype != torch.float32 or actual.device != inputs["x"].device:
        raise AssertionError("Output shape/dtype/device mismatch")
    cpu = actual.detach().cpu().clone()
    if not bool(torch.isfinite(cpu).all()) or not bool(torch.isfinite(expected).all()):
        raise AssertionError("Non-finite output/oracle")
    metrics = {"max_absolute_error": 0.0, "max_relative_error": 0.0}
    for tolerance in tolerances:
        stats, exceeds = compute_stats(cpu, expected, tolerance_type(**tolerance))
        metrics["max_absolute_error"] = max(metrics["max_absolute_error"], stats.max_absolute_error)
        metrics["max_relative_error"] = max(metrics["max_relative_error"], stats.max_relative_error)
        if exceeds:
            raise AssertionError("Official compute_error_stats failed: " + str(stats))
    return cpu, metrics


def correctness_check(module, spec, inputs, expected, torch, tolerance_type, compute_stats):
    private = clone_inputs(inputs, torch)
    frozen = {key: value.detach().cpu().clone() for key, value in private.items() if isinstance(value, torch.Tensor)}
    if spec.get("expect_error"):
        try:
            module.run(**private)
            torch.npu.synchronize()
        except (ValueError, TypeError):
            return {}
        raise AssertionError("Invalid non-divisible GQA must raise ValueError/TypeError")
    first = None
    metrics = {}
    for _ in range(2):
        with torch.no_grad():
            actual = module.run(**private)
        torch.npu.synchronize()
        cpu, metrics = check_output(actual, expected, private, torch, tolerance_type, compute_stats, spec["tolerances"])
        if first is not None and not torch.equal(first, cpu):
            raise AssertionError("Repeated identical-input results differ")
        first = cpu
        for key, value in frozen.items():
            if not torch.equal(value, private[key].detach().cpu()):
                raise AssertionError("Candidate mutated input: " + key)
        boundaries = inputs["cu_chunk_seqlens"].detach().cpu().tolist()
        for index, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
            if left == right and not bool((cpu[index] == 0).all()):
                raise AssertionError("Empty chunk must be exactly zero")
    return metrics


def event_interval(fn, torch):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    output = fn()  # Keep output alive until the end event has completed.
    end.record()
    end.synchronize()
    interval = float(start.elapsed_time(end))
    del output
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("NPU event interval must be positive and finite")
    return interval


def interleaved_timing(baseline_fn, candidate_fn, repeats, warmup, measure, synchronize):
    """AB, BA, AB... for warmups and samples; medians are event milliseconds."""
    functions = {"baseline": baseline_fn, "candidate": candidate_fn}
    samples = {"baseline": [], "candidate": []}
    for index in range(warmup + repeats):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        for name in order:
            if index < warmup:
                functions[name]()
            else:
                samples[name].append(measure(functions[name]))
        synchronize()
    medians = tuple(statistics.median(samples[name]) for name in ("baseline", "candidate"))
    if not all(math.isfinite(value) and value > 0 for value in medians):
        raise ValueError("Invalid event timing")
    return medians


def run_matrix(candidates, specs, prepare, check, time_pair, correctness_only=False, emit=None):
    """Backend-injected control flow: every candidate/case gets a visible row."""
    rows = []
    for spec in specs:
        current = []
        try:
            context = prepare(spec)
            preparation_error = None
        except Exception as error:
            context, preparation_error = None, error
        for tag, candidate in candidates.items():
            row = dict(kind="case", scope=SCOPE, candidate=tag, case=spec["name"], status="PASS", tolerance=repr(spec.get("tolerances", [])))
            try:
                if preparation_error is not None:
                    raise preparation_error
                if isinstance(candidate, Exception):
                    raise candidate
                row.update(check(candidate, spec, context))
            except AssertionError as error:
                row.update(status="FAIL", error=str(error))
            except Exception as error:
                row.update(status="ERROR", error=type(error).__name__ + ": " + str(error))
            current.append(row)
        # Correctness for every candidate precedes all timing on this case.
        for row in current:
            if row["status"] == "PASS" and not correctness_only and not spec.get("expect_error"):
                if current[0]["status"] != "PASS":
                    row.update(status="ERROR", error="Same-case baseline failed; no valid relative timing")
                else:
                    try:
                        base_ms, candidate_ms = time_pair(candidates["baseline"], candidates[row["candidate"]], spec, context)
                        if not all(math.isfinite(value) and value > 0 for value in (base_ms, candidate_ms)):
                            raise ValueError("Invalid pair timing")
                        if row["candidate"] == "baseline":
                            candidate_ms = base_ms  # Identity baseline has relative speedup exactly 1.
                        row.update(event_median_ms=candidate_ms, baseline_event_median_ms=base_ms, speedup=base_ms / candidate_ms)
                    except Exception as error:
                        row.update(status="ERROR", error=type(error).__name__ + ": " + str(error))
            rows.append(row)
            if emit:
                emit(row)
    return rows


def summarize(rows, tags, expected_count, correctness_only=False):
    summaries = []
    for tag in tags:
        cases = [row for row in rows if row["candidate"] == tag]
        complete = len(cases) == expected_count and all(row["status"] == "PASS" for row in cases)
        summary = dict(kind="summary", scope=SCOPE, candidate=tag, case="ALL", status="PASS" if complete else "FAIL", cases_expected=expected_count, cases_passed=sum(row["status"] == "PASS" for row in cases))
        speeds = [row["speedup"] for row in cases if "speedup" in row]
        if complete and speeds and not correctness_only:
            summary["arithmetic_mean_speedup"] = statistics.mean(speeds)
        if not complete:
            summary["error"] = "Incomplete/failed cases retained; no partial-suite average"
        summaries.append(summary)
    return summaries


def main(argv=None):
    args = parse_args(argv)
    candidates = discover_candidates(args.candidate_dir)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Output must be a fresh CSV in an existing directory")
    # Open evidence before checking dependencies so startup failures do not disappear.
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        hashes = {tag: hashlib.sha256(path.read_bytes()).hexdigest() for tag, path in candidates.items()}
        def emit(row):
            writer.writerow(dict(row, source_sha256=hashes[row["candidate"]], baseline_sha256=hashes["baseline"], device=args.device, warmup=args.warmup, repeats=args.repeats))
            stream.flush()
        try:
            check_baseline(candidates["baseline"])
            reference, workloads, tolerance_type, compute_stats, scan = load_official(args)
            specs = case_specs(workloads, args.include_public)
            modules = {}
            for tag, path in candidates.items():
                try:
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                    violations = scan([path.resolve()])
                    if violations:
                        raise AssertionError("Official L1 AST scan: " + "; ".join(violations))
                    modules[tag] = load_candidate(path)
                except Exception as error:
                    modules[tag] = error
            torch, device = require_npu(args.device)
            def prepare(spec):
                return prepare_case(reference, spec, device, torch)
            def check(module, spec, context):
                return correctness_check(module, spec, *context, torch, tolerance_type, compute_stats)
            def time_pair(baseline, candidate, spec, context):
                inputs, _ = context
                base_inputs, candidate_inputs = clone_inputs(inputs, torch), clone_inputs(inputs, torch)
                with torch.no_grad():
                    return interleaved_timing(lambda: baseline.run(**base_inputs), lambda: candidate.run(**candidate_inputs), args.repeats, args.warmup, lambda fn: event_interval(fn, torch), torch.npu.synchronize)
            rows = run_matrix(modules, specs, prepare, check, time_pair, args.correctness_only, emit)
            summaries = summarize(rows, modules, len(specs), args.correctness_only)
        except Exception as error:
            # Startup is not a candidate/case pass; retain one explicit row per candidate.
            summaries = [dict(kind="summary", scope=SCOPE, candidate=tag, case="STARTUP", status="ERROR", error=type(error).__name__ + ": " + str(error)) for tag in candidates]
        for row in summaries:
            emit(row)
            print(row["candidate"], row["status"], row.get("arithmetic_mean_speedup", ""), row.get("error", ""))
    print(SCOPE + "; NPU event intervals include host dispatch gaps; median ms per case")
    return 0 if all(row["status"] == "PASS" for row in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
