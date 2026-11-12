"""从 r5_kernel.py 模板派生 R5 候选；不改动生产 kernel.py，也不自动采纳。"""

import argparse
import ast
import hashlib
import json
import re
import tempfile
from pathlib import Path

from build_solution import build_solution

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "r5_kernel.py"
TEMPLATE_SHA256 = "a0d0531a1459fe8c565f7be392376e05a0c07827c111b2e542064f36a1bdf248"
# (tag, scale_mode, x_load, block_sizes)
SPECS = (
    ("r5_ctl_fp32_k64", "fp32_dot", "strided", (64, 128, 64)),
    ("r5_single_k64", "bf16_single", "strided", (64, 128, 64)),
    ("r5_split2_k64", "bf16_split2", "strided", (64, 128, 64)),
    ("r5_split3_k64", "bf16_split3", "strided", (64, 128, 64)),
    ("r5_split2_k256_n64", "bf16_split2", "strided", (64, 64, 256)),
    ("r5_split2_k64_trans", "bf16_split2", "trans", (64, 128, 64)),
)
REQUIRED_INVARIANTS = (
    "for offset in range(0, chunk_size, BLOCK_SIZE_K):",
    "valid_k = kk < length",
    "tl.minimum(last - da, 0.0)",
    "(chunk_size - 1) * stride_dA_cs_csize",
    "acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)",
    "pid_c = tl.program_id(1).to(tl.int64)",
    "pid_h // nheads_ngroups_ratio",
    "if length == 0:",
)


def source_hash(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def substitute(content, pattern, replacement):
    content, count = re.subn(pattern, replacement, content, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("Expected exactly one constant to rewrite: " + pattern)
    return content


def transform_source(content, spec):
    tag, scale_mode, x_load, blocks = spec
    if spec not in SPECS:
        raise ValueError("Unknown candidate; this round allows only six fixed specs")
    changed = substitute(
        content,
        r'^RUN_R5_SCALE_MODE = "[a-z0-9_]+"$',
        "RUN_R5_SCALE_MODE = " + json.dumps(scale_mode),
    )
    changed = substitute(
        changed,
        r'^RUN_R5_X_LOAD = "[a-z]+"$',
        "RUN_R5_X_LOAD = " + json.dumps(x_load),
    )
    changed = substitute(
        changed,
        r"^RUN_R5_BLOCK_SIZES = \([^\n]+\)$",
        "RUN_R5_BLOCK_SIZES = " + str(tuple(blocks)),
    )
    for invariant in REQUIRED_INVARIANTS:
        if invariant not in changed:
            raise ValueError("Missing masking/index invariant: " + invariant)
    tree = ast.parse(changed, filename=tag + "/kernel.py")
    entries = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    if len(entries) != 1 or [arg.arg for arg in entries[0].args.args] != [
        "B",
        "x",
        "dt",
        "dA_cumsum",
        "cu_chunk_seqlens",
        "chunk_size",
    ]:
        raise ValueError("Candidate must expose the official run signature")
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.startswith("RUN_R5_")
    }
    if constants != {
        "RUN_R5_SCALE_MODE": scale_mode,
        "RUN_R5_X_LOAD": x_load,
        "RUN_R5_BLOCK_SIZES": tuple(blocks),
    }:
        raise ValueError("Rewritten constants do not match the requested spec")
    return changed


def build_candidates(output_dir, *, template=TEMPLATE, dry_run=False):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError("Refusing existing output: {}".format(output_dir))
    if not output_dir.parent.is_dir():
        raise ValueError("Output parent must exist")
    raw = Path(template).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Template differs from frozen R5 source")
    source = raw.decode("utf-8")
    manifest = {
        "kind": "r5_cube_fused_experiments_not_adopted",
        "state": "DRY_RUN_NOT_EXECUTED" if dry_run else "BUILT_NOT_NPU_TESTED",
        "template": Path(template).name,
        "template_sha256": hashlib.sha256(raw).hexdigest(),
        "production_kernel_modified": False,
        "npu_tested": False,
        "precision_note": (
            "bf16 split products keep FP32 accumulation and FP32 exp; "
            "single-product mode is an accuracy upper-bound control only"
        ),
        "max_candidates": 6,
        "candidates": [],
    }
    if not dry_run:
        output_dir.mkdir()
    for spec in SPECS:
        tag, scale_mode, x_load, blocks = spec
        changed = transform_source(source, spec)
        item = {
            "tag": tag,
            "scale_mode": scale_mode,
            "x_load": x_load,
            "block_sizes": list(blocks),
            "source_sha256": source_hash(changed),
            "state": "NOT_RUN",
            "solution": tag + "/solution.json",
            "kernel": tag + "/kernel.py",
        }
        if not dry_run:
            destination = output_dir / tag
            destination.mkdir()
            with tempfile.TemporaryDirectory(prefix="r5-build-") as temporary:
                (Path(temporary) / "kernel.py").write_bytes(changed.encode("utf-8"))
                solution = build_solution(
                    destination / "solution.json", source_dir=Path(temporary)
                )
            (destination / "kernel.py").write_bytes(changed.encode("utf-8"))
            item["solution_sha256"] = hashlib.sha256(solution.read_bytes()).hexdigest()
        manifest["candidates"].append(item)
    if not dry_run:
        write_json(output_dir / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_candidates(
            args.output_dir, template=args.template, dry_run=args.dry_run
        )
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(2, "Candidate build failed: {}\n".format(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
