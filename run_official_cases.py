"""在真实 NPU 上核对公开案例并保存同步端到端计时；不是官方评分器。"""

import argparse
import importlib.metadata
import importlib.util
import json
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_cases(solution_path, topic, output, warmup=3, repeats=10):
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup/repeats must be positive")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    report = {
        "scope": "real NPU; synchronized end-to-end timing, not official scoring",
        "cases": [],
    }
    try:
        import torch
        import torch_npu  # noqa: F401; registers the NPU backend

        torch.npu.set_device(0)
        report["device"] = torch.npu.get_device_name(0)
        report["versions"] = {}
        for name in ("torch", "torch-npu", "triton-ascend"):
            report["versions"][name] = importlib.metadata.version(name)
        solution = json.loads(Path(solution_path).read_text(encoding="utf-8"))
        definition = json.loads(
            (Path(topic) / "definition.json").read_text(encoding="utf-8")
        )
        workloads = [
            json.loads(line)
            for line in (Path(topic) / "workload.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        if solution["spec"]["entry_point"] != "kernel.py::run":
            raise ValueError("Unexpected entry point")
        with tempfile.TemporaryDirectory(prefix="kingkingyu_sources_") as tmp:
            root = Path(tmp)
            for source in solution["sources"]:
                if source["path"] != "kernel.py":
                    raise ValueError(
                        "This harness accepts the single kernel.py production package only"
                    )
                (root / "kernel.py").write_text(source["content"], encoding="utf-8")
            (root / "_reference.py").write_text(
                definition["reference"], encoding="utf-8"
            )
            candidate = load_module("kingkingyu_real_npu_solution", root / "kernel.py")
            reference = load_module(
                "kingkingyu_official_reference", root / "_reference.py"
            )
            for workload in workloads:
                torch.manual_seed(137)
                inputs = reference.make_custom_inputs(workload["axes"], "npu:0")
                expected = reference.run(**inputs)
                actual = candidate.run(**inputs)
                torch.npu.synchronize()
                difference = (actual - expected).abs()
                tolerance = workload["tolerance"]
                bound = tolerance["max_atol"] + tolerance["max_rtol"] * expected.abs()
                finite = torch.isfinite(actual) & torch.isfinite(expected)
                matched = finite & (difference <= bound)
                ratio = float(matched.float().mean().item())
                required = tolerance.get("required_matched_ratio", 0.99)
                result = {
                    "uuid": workload["uuid"],
                    "shape": list(actual.shape),
                    "dtype": str(actual.dtype),
                    "matched_ratio": ratio,
                    "required_matched_ratio": required,
                    "max_abs_error": float(difference.max().item()),
                    "correct": ratio >= required,
                }
                report["cases"].append(result)
                print(json.dumps(result), flush=True)
                if actual.dtype != torch.float32 or ratio < required:
                    raise AssertionError(
                        "Candidate did not meet the public case precision requirement"
                    )
                for _ in range(warmup):
                    candidate.run(**inputs)
                torch.npu.synchronize()
                samples = []
                for _ in range(repeats):
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    candidate.run(**inputs)
                    torch.npu.synchronize()
                    samples.append((time.perf_counter() - start) * 1000)
                result.update(
                    warmup=warmup,
                    repeats=repeats,
                    median_ms=statistics.median(samples),
                    min_ms=min(samples),
                    max_ms=max(samples),
                )
                print(json.dumps(result), flush=True)
        report["success"] = True
    except Exception as error:
        report["success"] = False
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report["success"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--topic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    success = run_cases(
        args.solution, args.topic, args.output, args.warmup, args.repeats
    )
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
