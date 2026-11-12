"""生成 tile/精度候选并做本地可验证检查；真实延迟必须在 NPU 另行实测。

本工具只改 build_solution 允许的显式编译期常量，不修改 kernel 数学、容差或计时。
默认只枚举 fp32；显式 bf16/fp16 是未验证实验，不是已验证提交版。
--dry-run 只校验并枚举常量，不构建、不扫描、不创建目录，也不运行 NPU。
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUPPORTED_PRECISIONS = ("fp32", "bf16", "fp16")
DEFAULT_PRECISIONS = ("fp32",)
# M=hdim=64, N=dstate=128, K=chunk 维；给出 2 的幂且不超题目维度的合理集合。
DEFAULT_BLOCK_M = (16, 32, 64)
DEFAULT_BLOCK_N = (32, 64, 128)
DEFAULT_BLOCK_K = (16, 32, 64, 128)
PRODUCTION = {"dot_precision": "fp32", "block_sizes": (64, 128, 32)}


def load_build_solution():
    path = HERE / "build_solution.py"
    spec = importlib.util.spec_from_file_location("sweep_build_solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_official_scanner(sdk):
    scanner = Path(sdk) / "src/npu_kernelbench/evaluator/anti_hack.py"
    if not scanner.is_file():
        return None
    spec = importlib.util.spec_from_file_location("sweep_official_ast", scanner)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


def iter_candidates(precisions, block_m, block_n, block_k):
    seen = set()
    for precision in precisions:
        for bm in block_m:
            for bn in block_n:
                for bk in block_k:
                    key = (precision, bm, bn, bk)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield {"dot_precision": precision, "block_sizes": (bm, bn, bk)}


def valid_block(size):
    return (
        isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 16
        and not (size & (size - 1))
    )


def candidate_issues(candidate):
    issues = []
    if candidate["dot_precision"] not in SUPPORTED_PRECISIONS:
        issues.append("unsupported precision")
    blocks = candidate["block_sizes"]
    if len(blocks) != 3 or any(not valid_block(size) for size in blocks):
        issues.append("invalid block size")
    return issues


def evaluate_candidate(
    builder, scanner, candidate, output_dir, *, scanner_error=None, scanner_path=None
):
    tag = "{}_m{}_n{}_k{}".format(candidate["dot_precision"], *candidate["block_sizes"])
    record = {
        "tag": tag,
        "dot_precision": candidate["dot_precision"],
        "block_sizes": list(candidate["block_sizes"]),
        "is_production_default": (
            candidate["dot_precision"] == PRODUCTION["dot_precision"]
            and tuple(candidate["block_sizes"]) == PRODUCTION["block_sizes"]
        ),
        "approximates_reference_math": candidate["dot_precision"] != "fp32",
        "experimental_precision": candidate["dot_precision"] != "fp32",
        "verified_submission": False,
        "npu_measurement_required": True,
        "built": False,
        "ast_parse_status": "not_run",
        "source_readback_verified": False,
        # 源码哈希统一按 UTF-8 字符串计算；物化字节单独记录，避免平台编码歧义。
        "scanned_source_sha256": None,
        "scanned_source_hash_encoding": "utf-8",
        "materialized_source_sha256": None,
        "materialized_source_encoding": None,
        "scanner_source_path": None,
        "scanner_source_sha256": None,
        "official_ast_status": (
            "load_error"
            if scanner_error
            else "unavailable"
            if scanner is None
            else "not_run"
        ),
        "official_ast_execution_status": "not_run",
        "official_ast_checked": False,
        "official_ast_passed": None,
        "official_ast_violations": None,
        "official_ast_error": scanner_error,
        "issues": (
            ["official AST scanner load failed: " + scanner_error]
            if scanner_error
            else []
        ),
        "local_issues": candidate_issues(candidate),
        "local_checks_passed": False,
    }
    origin = getattr(scanner, "__file__", None) or scanner_path
    if origin is not None:
        record["scanner_source_path"] = str(Path(origin).resolve())
        try:
            record["scanner_source_sha256"] = hashlib.sha256(
                Path(origin).read_bytes()
            ).hexdigest()
        except OSError:
            # 来源缺失不能作为官方扫描通过的证据，后面的扫描分支会拒绝。
            pass
    record["issues"].extend(record["local_issues"])
    if record["local_issues"]:
        return record
    solution_path = Path(output_dir) / (tag + ".json")
    try:
        builder.build_solution(
            solution_path,
            overwrite=False,
            dot_precision=candidate["dot_precision"],
            block_sizes=list(candidate["block_sizes"]),
        )
    except Exception as error:  # 构建器已做入口/常量/覆盖校验。
        issue = f"build failed: {type(error).__name__}: {error}"
        record["local_issues"].append(issue)
        record["issues"].append(issue)
        return record
    record["built"] = True
    try:
        payload = json.loads(solution_path.read_text(encoding="utf-8"))
        if [item["path"] for item in payload["sources"]] != ["kernel.py"]:
            raise ValueError("expected exactly one embedded kernel.py source")
        source = payload["sources"][0]["content"]
        record["solution_sha256"] = hashlib.sha256(
            solution_path.read_bytes()
        ).hexdigest()
        record["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
        tree = ast.parse(source, filename="kernel.py")
        record["ast_parse_status"] = "passed"
        runs = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run"
        ]
        expected_args = ["B", "x", "dt", "dA_cumsum", "cu_chunk_seqlens", "chunk_size"]
        if len(runs) != 1 or [arg.arg for arg in runs[0].args.args] != expected_args:
            record["local_issues"].append("run signature changed")
        if payload.get("spec", {}).get("entry_point") != "kernel.py::run":
            record["local_issues"].append("entry point changed")
        constants = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"RUN_DOT_PRECISION", "RUN_BLOCK_SIZES"}
        }
        if constants.get("RUN_DOT_PRECISION") != candidate["dot_precision"]:
            record["local_issues"].append("precision constant not applied")
        if constants.get("RUN_BLOCK_SIZES") != tuple(candidate["block_sizes"]):
            record["local_issues"].append("block constant not applied")
    except Exception as error:
        if isinstance(error, SyntaxError):
            record["ast_parse_status"] = "failed"
        record["local_issues"].append(
            f"source validation failed: {type(error).__name__}: {error}"
        )
    record["issues"].extend(record["local_issues"])
    record["local_checks_passed"] = not record["local_issues"]
    if not record["local_checks_passed"] or scanner is None:
        return record

    # 官方工具只处理 .py。将 JSON 内嵌源码原样落盘，绝不导入或执行 kernel。
    try:
        if not record["scanner_source_sha256"]:
            raise ValueError("scanner source provenance unavailable")
        with tempfile.TemporaryDirectory(prefix="sweep_ast_", dir=output_dir) as temp:
            kernel_path = Path(temp) / "kernel.py"
            # Windows 默认可能是 GBK。使用 scanner 本身的默认文本编码，
            # 严格读回字符相等，而不是改 scanner 或让它吞掉 UnicodeDecodeError。
            with kernel_path.open("w", newline="") as handle:
                record["materialized_source_encoding"] = handle.encoding
                source_bytes = source.encode(handle.encoding)
                handle.write(source)
            if kernel_path.read_bytes() != source_bytes:
                raise ValueError(
                    "materialized source bytes differ from embedded source"
                )
            readback = kernel_path.read_text()
            if readback != source:
                raise ValueError("scanner readback differs from embedded source")
            ast.parse(readback, filename=str(kernel_path))
            record["source_readback_verified"] = True
            record["materialized_source_sha256"] = hashlib.sha256(
                source_bytes
            ).hexdigest()
            record["scanned_source_sha256"] = hashlib.sha256(
                readback.encode("utf-8")
            ).hexdigest()
            record["official_ast_execution_status"] = "running"
            violations = scanner.run_ast_scan([kernel_path])
            if not isinstance(violations, list) or any(
                not isinstance(item, str) for item in violations
            ):
                raise TypeError(
                    "official scanner must return a list of violation strings"
                )
            if kernel_path.read_bytes() != source_bytes:
                raise ValueError("scanner input changed during scan")
            if (
                hashlib.sha256(Path(origin).read_bytes()).hexdigest()
                != record["scanner_source_sha256"]
            ):
                raise ValueError("scanner source changed during scan")
            record["official_ast_violations"] = violations
            record["official_ast_execution_status"] = "completed"
            record["official_ast_checked"] = True
            record["official_ast_passed"] = not violations
            record["official_ast_status"] = "violations" if violations else "passed"
            if violations:
                record["issues"].append("official AST violations present")
    except Exception as error:
        record["official_ast_status"] = "error"
        if record["official_ast_execution_status"] == "running":
            record["official_ast_execution_status"] = "error"
        record["official_ast_error"] = f"{type(error).__name__}: {error}"
        record["issues"].append(
            "official AST scan failed: " + record["official_ast_error"]
        )
    return record


def build_plan(sdk, records):
    runnable = [r for r in records if r.get("local_checks_passed")]
    fp32 = [r for r in runnable if r["dot_precision"] == "fp32"]
    approx = [r for r in runnable if r["approximates_reference_math"]]
    checked = sum(r.get("official_ast_checked", False) for r in records)
    passed = sum(r.get("official_ast_passed") is True for r in records)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sdk": str(sdk) if sdk is not None else None,
        "official_ast_checked": bool(records) and checked == len(records),
        "official_ast_all_passed": bool(records) and passed == len(records),
        "official_ast_completed_candidates": checked,
        "official_ast_passed_candidates": passed,
        "production_default": PRODUCTION["dot_precision"]
        + "_m{}_n{}_k{}".format(*PRODUCTION["block_sizes"]),
        "total_candidates": len(records),
        "locally_valid": len(runnable),
        "fp32_exact_candidates": len(fp32),
        "approx_candidates_need_accuracy_recheck": len(approx),
        "npu_measurement_required": True,
        "notes": [
            "Local checks cover build, Python syntax, run signature and applied constants; official AST results are separate.",
            "Official AST checked means the materialized kernel.py was read back, parsed and scanned; SDK presence alone is not a pass.",
            "No latency, speedup or accuracy is decided here; all candidates must run on the official NPU evaluator.",
            "bf16/fp16 are explicit unverified experiments, not verified submission versions; official NPU tolerance must pass first.",
            "The adopted default stays fp32 (64,128,32) until an NPU run proves a faster candidate also passes.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--sdk",
        type=Path,
        default=HERE.parents[4]
        / ".narrafork/references/ascend-kernelgen-evaluator/npu-kernelbench",
        help="Official SDK for the unmodified AST scan; skipped explicitly if absent",
    )
    parser.add_argument("--precisions", nargs="+", default=list(DEFAULT_PRECISIONS))
    parser.add_argument("--block-m", nargs="+", type=int, default=list(DEFAULT_BLOCK_M))
    parser.add_argument("--block-n", nargs="+", type=int, default=list(DEFAULT_BLOCK_N))
    parser.add_argument("--block-k", nargs="+", type=int, default=list(DEFAULT_BLOCK_K))
    args = parser.parse_args(argv)
    candidates = list(
        iter_candidates(args.precisions, args.block_m, args.block_n, args.block_k)
    )
    invalid = [
        {"candidate": candidate, "issues": candidate_issues(candidate)}
        for candidate in candidates
        if candidate_issues(candidate)
    ]
    if invalid:
        print(
            json.dumps({"invalid_candidates": invalid}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "total_candidates": len(candidates),
                    "candidates": candidates,
                    "official_ast_checked": False,
                    "npu_executed": False,
                    "outputs_created": False,
                    "experimental_precisions": [
                        p for p in dict.fromkeys(args.precisions) if p != "fp32"
                    ],
                    "verified_submission": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is used")
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        print(
            f"Refusing to overwrite existing directory: {output_dir}", file=sys.stderr
        )
        return 2
    if not output_dir.parent.is_dir():
        print(f"Output parent must already exist: {output_dir.parent}", file=sys.stderr)
        return 2
    output_dir.mkdir()

    builder = load_build_solution()
    scanner_error = None
    try:
        scanner = load_official_scanner(args.sdk)
    except Exception as error:
        scanner = None
        scanner_error = f"{type(error).__name__}: {error}"
    if scanner is None:
        print(
            "WARNING: official AST scanner not loaded from "
            f"{args.sdk}; candidates are NOT checked against the official evaluator. "
            + (scanner_error or "Pass a valid --sdk."),
            file=sys.stderr,
        )

    records = [
        evaluate_candidate(
            builder,
            scanner,
            candidate,
            output_dir,
            scanner_error=scanner_error,
            scanner_path=args.sdk / "src/npu_kernelbench/evaluator/anti_hack.py",
        )
        for candidate in candidates
    ]
    plan = build_plan(args.sdk, records)
    report = {"plan": plan, "candidates": records}
    (output_dir / "sweep_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if scanner_error or (
        scanner is not None and not plan["official_ast_passed_candidates"]
    ):
        return 1
    return 0 if plan["locally_valid"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
