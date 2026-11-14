"""Build six bounded FP32 experiments from the verified R3b source, never adopt them."""

import argparse
import ast
import hashlib
import json
import re
import tempfile
from pathlib import Path

from build_solution import build_solution, configure_source

HERE = Path(__file__).resolve().parent
# R4 于 R3b 快照上构建。2026-11-13 合入已验证的 X_TRANS 合并载入后，生产
# kernel.py 已不再是 R3b，因此这里改为从冻结归档读取 R3b，而不是读活生产文件。
R3B_SHA256 = "0267bf201d47b9b4832a50ab46cac65a7462f15db7904733fa79e7256ff1e1da"
R3B_SNAPSHOT = HERE.parents[4] / ".narrafork/artifacts/chunk-state-solution.json"
SPECS = (
    ("r3b_control", (64, 128, 32), False, False),
    ("fp32_k64", (64, 128, 64), False, False),
    ("fp32_k128", (64, 128, 128), False, False),
    ("fp32_m32", (32, 128, 32), False, False),
    ("fp32_static_k", (64, 128, 32), True, False),
    ("fp32_static_k_constexpr", (64, 128, 32), True, True),
)


def source_hash(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def r3b_source_bytes():
    """Read the frozen R3b snapshot; R4 candidates are pinned to that baseline."""
    raw = R3B_SNAPSHOT.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    frozen = payload["sources"][0]["content"].encode("utf-8")
    if hashlib.sha256(frozen).hexdigest() != R3B_SHA256:
        raise ValueError("Frozen R3b snapshot no longer matches its pinned hash")
    return frozen


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def replace_once(content, before, after):
    if content.count(before) != 1:
        raise ValueError(f"Expected one exact source location: {before!r}")
    return content.replace(before, after, 1)


def transform_source(content, spec):
    """Every transform is based on a known immutable source and checked syntax."""
    if source_hash(content) != R3B_SHA256:
        raise ValueError("Source is not the verified R3b snapshot")
    if spec not in SPECS:
        raise ValueError("Unknown candidate; this round allows only six fixed specs")
    tag, blocks, static_k, constexpr = spec
    changed = configure_source(content, "fp32", blocks)
    if static_k:
        changed = replace_once(
            changed,
            "for offset in range(0, length, BLOCK_SIZE_K):",
            "for offset in range(0, chunk_size, BLOCK_SIZE_K):",
        )
    if constexpr:
        changed, count = re.subn(
            r"^(        stride_\w+): tl\.int64,$",
            r"\1: tl.constexpr,",
            changed,
            flags=re.MULTILINE,
        )
        if count != 11:
            raise ValueError("Expected eleven runtime strides to specialize")
        changed = replace_once(
            changed, "        seqlen,\n", "        seqlen: tl.constexpr,\n"
        )
    tree = ast.parse(changed, filename=f"{tag}/kernel.py")
    low_level = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_chunk_state_fwd_kernel"
    )
    loops = [node for node in ast.walk(low_level) if isinstance(node, ast.For)]
    if len(loops) != 1 or loops[0].iter.args[1].id != (
        "chunk_size" if static_k else "length"
    ):
        raise ValueError("Unexpected loop transformation")
    for invariant in (
        'RUN_DOT_PRECISION = "fp32"',
        "if length == 0:",
        "valid_k = k < length - offset",
        "delta = tl.minimum(delta, 0.0)",
        "(chunk_size - 1) * stride_dA_cs_csize",
        'acc += tl.dot(dot_x, weighted_b, input_precision="ieee")',
        "pid_c = tl.program_id(1).to(tl.int64)",
        "start = tl.load(cu_chunk_seqlens_ptr + pid_c).to(tl.int64)",
    ):
        if invariant not in changed:
            raise ValueError(
                f"Required FP32/masking/index invariant missing: {invariant}"
            )
    return changed


def candidate_records(source):
    records = []
    for tag, blocks, static_k, constexpr in SPECS:
        spec = (tag, blocks, static_k, constexpr)
        changed = transform_source(source, spec)
        records.append(
            {
                "tag": tag,
                "block_sizes": list(blocks),
                "dot_precision": "fp32",
                "static_k_bound": static_k,
                "constexpr_strides": constexpr,
                "source_sha256": source_hash(changed),
                "source": changed,
                "state": "NOT_RUN",
            }
        )
    return records


def build_candidates(output_dir, *, source_path=None, dry_run=False):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing output: {output_dir}")
    if not output_dir.parent.is_dir():
        raise ValueError("Output parent must exist")
    raw = r3b_source_bytes() if source_path is None else Path(source_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != R3B_SHA256:
        raise ValueError("Baseline bytes differ from frozen R3b")
    source = raw.decode("utf-8")
    records = candidate_records(source)
    manifest = {
        "kind": "r4_fp32_experiments_not_adopted",
        "state": "DRY_RUN_NOT_EXECUTED" if dry_run else "BUILT_NOT_NPU_TESTED",
        "baseline_source_sha256": R3B_SHA256,
        "production_kernel_modified": False,
        "npu_tested": False,
        "official_ast_checked": False,
        "max_candidates": 6,
        "candidates": [],
    }
    if not dry_run:
        output_dir.mkdir()
    for record in records:
        item = {key: value for key, value in record.items() if key != "source"}
        item["solution"] = record["tag"] + "/solution.json"
        item["kernel"] = record["tag"] + "/kernel.py"
        if not dry_run:
            destination = output_dir / record["tag"]
            destination.mkdir()
            # build_solution uses the same unchanged formal entry contract.
            with tempfile.TemporaryDirectory(prefix="r4-build-") as temporary:
                temp_source = Path(temporary) / "kernel.py"
                temp_source.write_bytes(record["source"].encode("utf-8"))
                solution = build_solution(
                    destination / "solution.json", source_dir=Path(temporary)
                )
            (destination / "kernel.py").write_bytes(record["source"].encode("utf-8"))
            item["solution_sha256"] = hashlib.sha256(solution.read_bytes()).hexdigest()
        manifest["candidates"].append(item)
    if not dry_run:
        write_json(output_dir / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=HERE / "kernel.py")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_candidates(
            args.output_dir, source_path=args.source, dry_run=args.dry_run
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(2, f"Candidate build failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
