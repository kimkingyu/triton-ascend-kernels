"""R5 候选的边界回归：复用 R4 的 12 组用例与判定，只替换编译期常量契约。

容差、用例集合与通过判据都来自 run_r4_regressions，不在这里放宽。
"""

import argparse
import ast
import hashlib
import json
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import run_r4_regressions as base

SCALE_MODES = ("fp32_dot", "bf16_single", "bf16_split2", "bf16_split3")
X_LOADS = ("strided", "trans")
CONSTANT_NAMES = ("RUN_R5_SCALE_MODE", "RUN_R5_X_LOAD", "RUN_R5_BLOCK_SIZES")


def read_source(solution_path, expected_sha256=None):
    payload = json.loads(Path(solution_path).read_text(encoding="utf-8"))
    sources = payload.get("sources")
    if (
        not isinstance(sources, list)
        or len(sources) != 1
        or sources[0].get("path") != "kernel.py"
        or not isinstance(sources[0].get("content"), str)
    ):
        raise ValueError(
            "Only a single sources/kernel.py is accepted; no ZIP extraction"
        )
    if payload.get("spec", {}).get("entry_point") != "kernel.py::run":
        raise ValueError("Expected entry point kernel.py::run")
    source = sources[0]["content"]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Source SHA256 mismatch: " + digest)
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in CONSTANT_NAMES:
                    if target.id in constants:
                        raise ValueError("Duplicate constant: " + target.id)
                    constants[target.id] = ast.literal_eval(node.value)
    if constants.get("RUN_R5_SCALE_MODE") not in SCALE_MODES:
        raise ValueError("RUN_R5_SCALE_MODE must be one of {}".format(SCALE_MODES))
    if constants.get("RUN_R5_X_LOAD") not in X_LOADS:
        raise ValueError("RUN_R5_X_LOAD must be one of {}".format(X_LOADS))
    blocks = constants.get("RUN_R5_BLOCK_SIZES")
    if (
        not isinstance(blocks, tuple)
        or len(blocks) != 3
        or any(
            type(value) is not int or value < 16 or value & (value - 1)
            for value in blocks
        )
    ):
        raise ValueError("RUN_R5_BLOCK_SIZES must be three positive integer literals")
    return source, digest, constants


def regression_adapter(candidate):
    """仅适配测试调用签名；实际计算与预分配输出仍交给原始 R5 候选。"""

    def preallocated(
        x, b, dt, da, chunk_size, cu, *, states, semantics, dot_precision, block_sizes
    ):
        if semantics != "competition" or dot_precision != candidate.RUN_R5_SCALE_MODE:
            raise ValueError("Unexpected regression adapter protocol")
        return candidate.r5_chunk_state_fwd(
            b,
            x,
            dt,
            da,
            cu,
            chunk_size,
            states=states,
            scale_mode=candidate.RUN_R5_SCALE_MODE,
            x_load=candidate.RUN_R5_X_LOAD,
            block_sizes=block_sizes,
        )

    return SimpleNamespace(
        run=candidate.run,
        chunk_state_fwd=preallocated,
        # 兼容 R4 测试形参名，值如实传递 R5 模式，不代表 FP32 合规声明。
        RUN_DOT_PRECISION=candidate.RUN_R5_SCALE_MODE,
        RUN_BLOCK_SIZES=candidate.RUN_R5_BLOCK_SIZES,
    )


def run_regressions(solution, definition, output, expect_source_sha256=None):
    with Path(output).open("x", encoding="utf-8") as handle:
        report = {
            "state": "FAILED",
            "issues": [],
            "cases": [],
            "source_sha256": None,
            "scope": base.SCOPE,
            "suite_version": "r5-boundaries-v1",
            "precision_scope": "numerical_experiment_not_fp32_compliance_certification",
            "expected_case_names": [spec["name"] for spec in base.case_specs()],
        }
        try:
            source, digest, constants = read_source(solution, expect_source_sha256)
            report.update(
                source_sha256=digest,
                constants={
                    "RUN_R5_SCALE_MODE": constants["RUN_R5_SCALE_MODE"],
                    "RUN_R5_X_LOAD": constants["RUN_R5_X_LOAD"],
                    "RUN_R5_BLOCK_SIZES": list(constants["RUN_R5_BLOCK_SIZES"]),
                },
            )
            official = json.loads(Path(definition).read_text(encoding="utf-8"))
            reference_source = official["reference"]
            if not isinstance(reference_source, str):
                raise ValueError("definition.reference must be Python source text")
            report["reference_sha256"] = hashlib.sha256(
                reference_source.encode("utf-8")
            ).hexdigest()
            torch, device = base.require_npu()
            report["device"] = str(device)
            with tempfile.TemporaryDirectory(prefix="r5_regressions_") as temporary:
                root = Path(temporary)
                (root / "kernel.py").write_text(source, encoding="utf-8")
                (root / "_official_reference.py").write_text(
                    reference_source, encoding="utf-8"
                )
                reference = base.load_module(root / "_official_reference.py")
                candidate = base.load_module(root / "kernel.py")
                if any(
                    getattr(candidate, key, None) != value
                    for key, value in constants.items()
                ):
                    raise ValueError(
                        "Loaded candidate constants differ from checked source"
                    )
                candidate = regression_adapter(candidate)
                base.write_report(handle, report)
                for spec in base.case_specs():
                    row = base.evaluate_case(
                        candidate, reference, spec, device, torch, torch.npu.synchronize
                    )
                    report["cases"].append(row)
                    base.write_report(handle, report)
                report["state"] = (
                    "PASSED"
                    if all(row["passed"] for row in report["cases"])
                    else "FAILED"
                )
                if report["state"] == "FAILED":
                    report["issues"].append("One or more extra regression cases failed")
        except base.NPUUnavailable as error:
            report["state"] = "UNAVAILABLE"
            report["issues"].append(str(error))
            report["cases"] = [
                {
                    "name": spec["name"],
                    "axes": spec["axes"],
                    "passed": False,
                    "state": "NOT_RUN",
                    "metrics": {},
                    "issues": ["NPU0 unavailable; candidate and oracle not executed"],
                }
                for spec in base.case_specs()
            ]
        except Exception as error:
            report["issues"].append(type(error).__name__ + ": " + str(error)[:4000])
            report["traceback"] = traceback.format_exc()[-6000:]
        base.write_report(handle, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--definition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-source-sha256")
    args = parser.parse_args(argv)
    try:
        report = run_regressions(
            args.solution, args.definition, args.output, args.expect_source_sha256
        )
    except OSError as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return {"PASSED": 0, "FAILED": 1, "UNAVAILABLE": 2}[report["state"]]


if __name__ == "__main__":
    raise SystemExit(main())
