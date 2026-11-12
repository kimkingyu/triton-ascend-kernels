"""有界真实 NPU 修复对照：reference / 冻结 R2 / 大 tile 的 FP32、BF16 候选。"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import statistics
import tempfile
import time
import traceback
from pathlib import Path

import torch

from run_official_cases import load_module


def accuracy(actual, expected, device, tolerance):
    if not isinstance(actual, torch.Tensor):
        raise TypeError("Candidate must return a tensor")
    if (
        actual.shape != expected.shape
        or actual.dtype != torch.float32
        or actual.device != device
    ):
        raise AssertionError("Output shape/dtype/device mismatch")
    actual_cpu, expected_cpu = actual.detach().cpu(), expected.detach().cpu()
    if not torch.isfinite(actual_cpu).all() or not torch.isfinite(expected_cpu).all():
        raise AssertionError("Non-finite output")
    diff = (actual_cpu - expected_cpu).abs()
    bound = tolerance["max_atol"] + tolerance["max_rtol"] * expected_cpu.abs()
    ratio = float((diff <= bound).float().mean())
    result = {
        "matched_ratio": ratio,
        "max_abs_error": float(diff.max()),
        "required_matched_ratio": tolerance.get("required_matched_ratio", 0.99),
    }
    if ratio < result["required_matched_ratio"]:
        raise AssertionError("Precision failed: " + str(result))
    return result


def timing(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(10):
        torch.npu.synchronize()
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    result = {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }
    try:
        intervals = []
        for _ in range(3):
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(
                enable_timing=True
            )
            start.record()
            fn()
            end.record()
            end.synchronize()
            intervals.append(float(start.elapsed_time(end)))
        result["event_interval_ms"] = intervals
        result[
            "event_note"
        ] = "NPU event interval; may include gaps waiting for host dispatch, not pure instruction time"
    except Exception as error:
        result["event_unavailable"] = str(error)
    return result


def configure(content, precision, blocks):
    """配置生成与生产默认值解耦，不改算法、容差或计时。"""
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("Unsupported precision")
    if len(blocks) != 3 or any(
        not isinstance(size, int)
        or isinstance(size, bool)
        or size < 16
        or size & (size - 1)
        for size in blocks
    ):
        raise ValueError("Invalid blocks")
    content, count = re.subn(
        r'^RUN_DOT_PRECISION = "(?:fp32|bf16|fp16)"$',
        'RUN_DOT_PRECISION = "' + precision + '"',
        content,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError("Expected one precision constant")
    content, count = re.subn(
        r"^RUN_BLOCK_SIZES = \([^\n]+\)$",
        "RUN_BLOCK_SIZES = " + str(tuple(blocks)),
        content,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError("Expected one block-size constant")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--r2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=900)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    deadline = started + args.budget_seconds
    report = {
        "scope": "same-input real NPU experiment; synchronized end-to-end times, not official scoring",
        "public": [],
        "extra_regressions": [],
        "variants": {},
        "recommended": None,
        "fallback_note": "Frozen R2 is a public-case baseline, not a verified empty-chunk implementation",
        "complete": False,
    }

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(args.output)

    def budget():
        if time.monotonic() > deadline:
            raise TimeoutError(
                "Experiment time budget reached; partial results retained"
            )

    try:
        import torch_npu  # noqa: F401; only the real NPU entry initializes the backend

        torch.npu.set_device(0)
        report["device"] = torch.npu.get_device_name(0)
        report["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "torch-npu", "triton-ascend")
        }
        report.update(warmup=3, repeats=10, public_input_seed=137, extra_input_seed=419)
        definition = json.loads(
            (args.workspace / "definition.json").read_text(encoding="utf-8")
        )
        report["reference_sha256"] = hashlib.sha256(
            definition["reference"].encode()
        ).hexdigest()
        report["workload_sha256"] = hashlib.sha256(
            (args.workspace / "workload.jsonl").read_bytes()
        ).hexdigest()
        workloads = [
            json.loads(line)
            for line in (args.workspace / "workload.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        trial = Path(tempfile.mkdtemp(prefix="r3_trial_", dir=str(args.workspace)))
        report["trial_directory"] = str(trial)
        (trial / "reference.py").write_text(definition["reference"], encoding="utf-8")
        reference = load_module("r3_official_reference", trial / "reference.py")
        base = json.loads(args.base.read_text(encoding="utf-8"))
        frozen = json.loads(args.r2.read_text(encoding="utf-8"))
        specifications = {"r2": frozen, "fp32_n128": base, "bf16_n128": base}
        modules = {"reference": reference}
        for name, original in specifications.items():
            payload = json.loads(json.dumps(original))
            content = payload["sources"][0]["content"]
            if name != "r2":
                content = configure(
                    content, "fp32" if name == "fp32_n128" else "bf16", (64, 128, 32)
                )
                payload["sources"][0]["content"] = content
            folder = trial / name
            folder.mkdir()
            (folder / "kernel.py").write_text(content, encoding="utf-8")
            (folder / "solution.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            modules[name] = load_module("r3_candidate_" + name, folder / "kernel.py")
            report["variants"][name] = {
                "source_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "solution": str(folder / "solution.json"),
            }
        save()
        for workload in workloads:
            torch.manual_seed(137)
            inputs = reference.make_custom_inputs(workload["axes"], "npu:0")
            expected = reference.run(**inputs)
            torch.npu.synchronize()
            for name, module in modules.items():
                budget()
                row = {"uuid": workload["uuid"], "variant": name}
                try:
                    actual = module.run(**inputs)
                    torch.npu.synchronize()
                    row.update(
                        accuracy(
                            actual, expected, inputs["x"].device, workload["tolerance"]
                        )
                    )
                    row.update(timing(lambda: module.run(**inputs)))
                    row["success"] = True
                except Exception as error:
                    row.update(
                        success=False,
                        error_type=type(error).__name__,
                        error=str(error)[:4000],
                        traceback=traceback.format_exc()[-6000:],
                    )
                report["public"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                save()
        index = {(row["uuid"], row["variant"]): row for row in report["public"]}
        candidates = []
        for name in ("fp32_n128", "bf16_n128"):
            rows = [index[(workload["uuid"], name)] for workload in workloads]
            baseline = [index[(workload["uuid"], "r2")] for workload in workloads]
            if all(row["success"] for row in rows + baseline):
                ratios = [
                    old["median_ms"] / new["median_ms"]
                    for old, new in zip(baseline, rows)
                ]
                for workload, ratio in zip(workloads, ratios):
                    index[(workload["uuid"], name)]["speedup_vs_r2"] = ratio
                    ref = index[(workload["uuid"], "reference")]
                    if ref["success"]:
                        index[(workload["uuid"], name)]["speedup_vs_reference"] = (
                            ref["median_ms"]
                            / index[(workload["uuid"], name)]["median_ms"]
                        )
                if min(ratios) > 1.1:
                    candidates.append((math.prod(ratios) ** (1 / len(ratios)), name))
        if candidates:
            best_score, winner = max(candidates)
            full_precision = next(
                (score for score, name in candidates if name == "fp32_n128"), None
            )
            if full_precision is not None and full_precision >= best_score / 1.05:
                winner = "fp32_n128"
                report[
                    "selection_note"
                ] = "Prefer FP32 when its geometric mean speedup is within 5% of fastest"
            extras = [
                (
                    "varlen",
                    {
                        "nheads": 128,
                        "headdim": 64,
                        "ngroups": 8,
                        "dstate": 128,
                        "chunk_size": 256,
                        "varlen_mode": 1,
                    },
                ),
                (
                    "tail_and_irregular_dims",
                    {
                        "nheads": 4,
                        "headdim": 13,
                        "ngroups": 2,
                        "dstate": 17,
                        "chunk_size": 32,
                        "nchunks": 3,
                        "tail_len": 5,
                    },
                ),
                (
                    "empty_tail",
                    {
                        "nheads": 4,
                        "headdim": 13,
                        "ngroups": 2,
                        "dstate": 17,
                        "chunk_size": 32,
                        "nchunks": 3,
                        "tail_len": 0,
                    },
                ),
                (
                    "single_token",
                    {
                        "nheads": 1,
                        "headdim": 1,
                        "ngroups": 1,
                        "dstate": 1,
                        "chunk_size": 1,
                        "nchunks": 1,
                        "tail_len": 1,
                    },
                ),
            ]
            for name, axes in extras:
                budget()
                torch.manual_seed(419)
                inputs = reference.make_custom_inputs(axes, "npu:0")
                cpu_inputs = {
                    key: value.cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in inputs.items()
                }
                expected = reference.run(**cpu_inputs)
                row = {
                    "name": name,
                    "variant": winner,
                    "reference_device": "cpu",
                    "candidate_device": str(inputs["x"].device),
                    "axes": axes,
                }
                try:
                    actual = modules[winner].run(**inputs)
                    torch.npu.synchronize()
                    row.update(
                        accuracy(
                            actual,
                            expected,
                            inputs["x"].device,
                            {"max_atol": 0.05, "max_rtol": 0.05},
                        )
                    )
                    if name == "empty_tail":
                        for fill in (float("nan"), 12345.0):
                            poisoned = torch.full(
                                expected.shape,
                                fill,
                                dtype=torch.float32,
                                device=inputs["x"].device,
                            )
                            modules[winner].chunk_state_fwd(
                                inputs["x"],
                                inputs["B"],
                                inputs["dt"],
                                inputs["dA_cumsum"],
                                inputs["chunk_size"],
                                inputs["cu_chunk_seqlens"],
                                states=poisoned,
                                semantics="competition",
                                dot_precision=modules[winner].RUN_DOT_PRECISION,
                                block_sizes=modules[winner].RUN_BLOCK_SIZES,
                            )
                            torch.npu.synchronize()
                            accuracy(
                                poisoned,
                                expected,
                                inputs["x"].device,
                                {"max_atol": 0.05, "max_rtol": 0.05},
                            )
                            if int(torch.count_nonzero(poisoned[-1]).item()) != 0:
                                raise AssertionError(
                                    "Empty chunk must be exactly zero regardless of output prefill"
                                )
                        row["sentinel_prefills_verified"] = ["nan", 12345.0]
                    row["success"] = True
                except Exception as error:
                    row.update(
                        success=False,
                        error_type=type(error).__name__,
                        error=str(error)[:3000],
                    )
                report["extra_regressions"].append(row)
                print(json.dumps(row), flush=True)
                save()
            if all(row["success"] for row in report["extra_regressions"]):
                report["recommended"] = winner
        try:
            cache = args.workspace.parent / ".triton/cache"
            paths = sorted(
                cache.rglob("*.mlir"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )[:8]
            report["ir_observations"] = [
                {
                    "file": str(path),
                    "bytes": path.stat().st_size,
                    "matmul_mentions": path.read_text(errors="replace").count("matmul"),
                    "vmul_mentions": path.read_text(errors="replace").count("vmul"),
                }
                for path in paths
                if path.stat().st_size < 2000000
            ]
        except Exception as error:
            report["ir_observation_unavailable"] = str(error)
        report["complete"] = True
    except Exception as error:
        report.update(
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc()[-6000:],
        )
    finally:
        save()
        print(
            "RECOMMENDED",
            report["recommended"],
            "COMPLETE",
            report["complete"],
            flush=True,
        )


if __name__ == "__main__":
    main()
