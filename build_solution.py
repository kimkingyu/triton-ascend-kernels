"""将真实生产 kernel.py 打包为 NPU KernelBench solution.json。

CPU reference 和测试代码不会进入提交 sources；本工具不上传或提交作品。
"""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Optional


EXPECTED_ARGUMENTS = ["B", "x", "dt", "dA_cumsum", "cu_chunk_seqlens", "chunk_size"]


def configure_source(content, dot_precision=None, block_sizes=None):
    """只替换显式编译期常量，不修改输入、容差或计时逻辑。"""
    if dot_precision is not None:
        if dot_precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("Unsupported dot precision")
        content, count = re.subn(
            r'^RUN_DOT_PRECISION = "(?:fp32|bf16|fp16)"$',
            "RUN_DOT_PRECISION = " + json.dumps(dot_precision),
            content,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError("Expected exactly one RUN_DOT_PRECISION constant")
    if block_sizes is not None:
        if len(block_sizes) != 3 or any(
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 16
            or size & (size - 1)
            for size in block_sizes
        ):
            raise ValueError("Invalid block_sizes")
        content, count = re.subn(
            r"^RUN_BLOCK_SIZES = \([^\n]+\)$",
            "RUN_BLOCK_SIZES = " + str(tuple(block_sizes)),
            content,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError("Expected exactly one RUN_BLOCK_SIZES constant")
    return content


def build_solution(
    output_path,
    *,
    source_dir: Optional[Path] = None,
    overwrite: bool = False,
    dot_precision=None,
    block_sizes=None,
) -> Path:
    source_dir = (
        Path(source_dir) if source_dir is not None else Path(__file__).resolve().parent
    )
    kernel_path = source_dir / "kernel.py"
    content = configure_source(
        kernel_path.read_text(encoding="utf-8"), dot_precision, block_sizes
    )
    tree = ast.parse(content, filename=str(kernel_path))
    entries = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    if (
        len(entries) != 1
        or [arg.arg for arg in entries[0].args.args] != EXPECTED_ARGUMENTS
    ):
        raise ValueError(
            "kernel.py must define run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size)"
        )
    payload = {
        "name": "kingkingyu_chunk_state_fwd_triton",
        "definition": "chunk_state_fwd_triton",
        "author": "kingkingyu",
        "description": "Triton chunk-state implementation; validation scope and measurements are recorded separately",
        "spec": {
            "languages": ["triton"],
            "target_hardware": ["ascend910b"],
            "entry_point": "kernel.py::run",
            "destination_passing_style": False,
        },
        "sources": [{"path": "kernel.py", "content": content}],
    }
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".json":
        raise ValueError("output_path must end with .json")
    if output_path.resolve() == kernel_path.resolve():
        raise ValueError("output must not replace the source file")
    # x 模式原子拒绝覆盖；输出父目录必须由调用方明确准备好。
    with output_path.open(
        "w" if overwrite else "x", encoding="utf-8", newline="\n"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Explicit destination .json path"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace this output file only"
    )
    parser.add_argument("--dot-precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--block-sizes", type=int, nargs=3)
    args = parser.parse_args()
    path = build_solution(
        args.output,
        overwrite=args.overwrite,
        dot_precision=args.dot_precision,
        block_sizes=args.block_sizes,
    )
    print("Solution: {}".format(path))
    print("SHA256: {}".format(hashlib.sha256(path.read_bytes()).hexdigest()))
    print("Sources: kernel.py only; no upload, no NPU evaluation performed")


if __name__ == "__main__":
    main()
