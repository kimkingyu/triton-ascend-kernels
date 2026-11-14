"""Build isolated R7 FP32 candidates from frozen R4 bytes; never adopt or run them."""

import argparse
import ast
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
BASELINE_PATH = WORKSPACE / ".narrafork/artifacts/submission-r4-001/kernel.py"
BASELINE_SHA256 = "7f6b7285fd3af71ff2f073ef8d5d71a29691f2dc59db47b4275b53777e997750"
CANDIDATES = ("baseline", "dynamic_k", "runtime_strides", "x_trans")
STATIC_LOOP = "for offset in range(0, chunk_size, BLOCK_SIZE_K):"
DYNAMIC_LOOP = "for offset in range(0, length, BLOCK_SIZE_K):"
X_POINTERS = (
    "            x_ptrs = x_ptr + m[:, None] * stride_x_hdim "
    "+ k[None, :] * stride_x_seqlen"
)
X_TRANS_POINTERS = (
    "            x_ptrs = x_ptr + k[:, None] * stride_x_seqlen "
    "+ m[None, :] * stride_x_hdim"
)
X_LOAD = (
    "                x = tl.load(\n"
    "                    x_ptrs, mask=(m[:, None] < hdim) & valid_k[None, :], other=0.0\n"
    "                )"
)
X_TRANS_LOAD = (
    "                x = tl.trans(tl.load(\n"
    "                    x_ptrs, mask=valid_k[:, None] & (m[None, :] < hdim), other=0.0\n"
    "                ))"
)


def source_hash(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Expected one exact source location: {!r}".format(before))
    return source.replace(before, after, 1)


def validate_python(source, tag):
    """Check syntax without importing torch/Triton or claiming NPU compilation."""
    tree = ast.parse(source, filename=tag + "/kernel.py")
    compile(tree, tag + "/kernel.py", "exec")
    return tree


def transform_source(raw, tag):
    """Only the named single variable changes; baseline preserves original bytes."""
    if source_hash(raw) != BASELINE_SHA256:
        raise ValueError("Source is not the pinned frozen R4 baseline")
    if tag not in CANDIDATES:
        raise ValueError("Unknown candidate: {!r}".format(tag))
    source = raw.decode("utf-8")
    changed = source
    if tag == "dynamic_k":
        changed = replace_once(source, STATIC_LOOP, DYNAMIC_LOOP)
    elif tag == "runtime_strides":
        changed, count = re.subn(
            r"^(        stride_\w+): tl\.constexpr,$",
            r"\1: tl.int64,",
            source,
            flags=re.MULTILINE,
        )
        if count != 16:
            raise ValueError("Expected sixteen constexpr strides in frozen R4")
    elif tag == "x_trans":
        changed = replace_once(source, X_POINTERS, X_TRANS_POINTERS)
        changed = replace_once(changed, X_LOAD, X_TRANS_LOAD)
    validate_python(changed, tag)
    for invariant in (
        'RUN_DOT_PRECISION = "fp32"',
        "RUN_BLOCK_SIZES = (64, 128, 32)",
        "if length == 0:",
        "valid_k = k < length - offset",
        "delta = tl.minimum(delta, 0.0)",
        "(chunk_size - 1) * stride_dA_cs_csize",
        'acc += tl.dot(dot_x, weighted_b, input_precision="ieee")',
        "pid_c = tl.program_id(1).to(tl.int64)",
        "start = tl.load(cu_chunk_seqlens_ptr + pid_c).to(tl.int64)",
        "        seqlen: tl.constexpr,",
    ):
        if invariant not in changed:
            raise ValueError("Required baseline invariant missing: " + invariant)
    return raw if tag == "baseline" else changed.encode("utf-8")


def read_template(template_path):
    """Optional caller-supplied FP32 vector source, not a dependency or approval."""
    raw = Path(template_path).read_bytes()
    source = raw.decode("utf-8")
    tree = validate_python(source, "vector_fp32")
    run = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"),
        None,
    )
    if run is None or [arg.arg for arg in run.args.args] != [
        "B", "x", "dt", "dA_cumsum", "cu_chunk_seqlens", "chunk_size"
    ]:
        raise ValueError("Template must preserve the formal run signature")
    # Static screening only; the caller must independently validate numerical behavior.
    if any(token in source.lower() for token in ("hf32", "tf32")):
        raise ValueError("Template must not enable reduced dot precision")
    # Historical low-precision branches are allowed only inside the byte-pinned
    # baseline kernel's exact AST. No exemption extends to the new vector kernel.
    baseline_raw = BASELINE_PATH.read_bytes()
    if source_hash(baseline_raw) != BASELINE_SHA256:
        raise ValueError("Source is not the pinned frozen R4 baseline")
    baseline_tree = ast.parse(baseline_raw.decode("utf-8"))
    baseline_low = next(
        node for node in ast.walk(baseline_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_chunk_state_fwd_kernel"
    )
    unchanged_calls = set()
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef) and function.name == baseline_low.name:
            if ast.dump(function) != ast.dump(baseline_low):
                raise ValueError("Template baseline kernel must exactly match frozen R4 AST")
            unchanged_calls.update(id(node) for node in ast.walk(function))
    fp32_config = any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "RUN_DOT_PRECISION"
                for target in node.targets)
        and isinstance(node.value, ast.Constant) and node.value.value == "fp32"
        for node in tree.body
    )
    run_nodes = {id(node) for node in ast.walk(run)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "RUN_DOT_PRECISION"
            for target in node.targets
        ):
            if ast.literal_eval(node.value) != "fp32":
                raise ValueError("Template RUN_DOT_PRECISION must be fp32")
        if isinstance(node, ast.Call):
            if (id(node) not in unchanged_calls
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "tl" and node.func.attr == "dot"):
                ieee_precision = any(
                    keyword.arg == "input_precision"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value == "ieee"
                    for keyword in node.keywords
                )
                if not ieee_precision:
                    raise ValueError("Template tl.dot requires explicit input_precision='ieee'")
            if (id(node) not in unchanged_calls
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("to", "cast")):
                if any(
                    isinstance(part, ast.Attribute) and part.attr in ("float16", "bfloat16")
                    for part in ast.walk(node)
                ):
                    raise ValueError("Template must not cast to mixed precision")
            for keyword in node.keywords:
                if keyword.arg in ("input_precision", "dot_precision"):
                    explicit_fp32 = (
                        isinstance(keyword.value, ast.Constant)
                        and keyword.value.value in ("ieee", "fp32")
                    )
                    frozen_run_config = (
                        keyword.arg == "dot_precision" and id(node) in run_nodes
                        and isinstance(keyword.value, ast.Name)
                        and keyword.value.id == "RUN_DOT_PRECISION" and fp32_config
                    )
                    if not (explicit_fp32 or frozen_run_config):
                        raise ValueError("Template must use explicit IEEE/FP32 precision")
    return raw


def build_candidates(output_dir, baseline_path=BASELINE_PATH, *, template_path=None):
    """Write kernel.py + SHA256.txt per candidate; no manifest, solver or adoption."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError("Refusing existing output: {}".format(output_dir))
    if not output_dir.parent.is_dir():
        raise ValueError("Output parent must exist")
    raw = Path(baseline_path).read_bytes()
    # Validate everything before creating any output, including the optional template.
    sources = [(tag, transform_source(raw, tag)) for tag in CANDIDATES]
    if template_path is not None:
        sources.append(("vector_fp32", read_template(template_path)))
    output_dir.mkdir()
    records = []
    for tag, content in sources:
        directory = output_dir / tag
        directory.mkdir()
        kernel = directory / "kernel.py"
        kernel.write_bytes(content)
        digest = source_hash(content)
        (directory / "SHA256.txt").write_bytes((digest + "  kernel.py\n").encode("ascii"))
        records.append({"tag": tag, "kernel": str(kernel), "sha256": digest})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-path", type=Path, default=BASELINE_PATH)
    parser.add_argument("--template-path", type=Path)
    args = parser.parse_args(argv)
    try:
        records = build_candidates(
            args.output_dir, args.baseline_path, template_path=args.template_path
        )
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(2, "Candidate build failed: {}\n".format(error))
    for record in records:
        print("{} {}".format(record["tag"], record["sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
