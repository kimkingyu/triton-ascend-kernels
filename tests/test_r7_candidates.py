"""CPU-only R7 source-generation checks; no claim of Triton/NPU compilation."""

import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

import build_r7_candidates as builder

PINNED_SHA256 = "7f6b7285fd3af71ff2f073ef8d5d71a29691f2dc59db47b4275b53777e997750"
FROZEN_PATH = Path(__file__).resolve().parents[6] / (
    ".narrafork/artifacts/submission-r4-001/kernel.py"
)
PRODUCTION_PATH = Path(__file__).resolve().parents[1] / "kernel.py"


@pytest.fixture(autouse=True)
def source_files_unchanged():
    production = PRODUCTION_PATH.read_bytes()
    frozen = FROZEN_PATH.read_bytes()
    yield
    assert PRODUCTION_PATH.read_bytes() == production
    assert FROZEN_PATH.read_bytes() == frozen


@pytest.fixture
def built(tmp_path):
    directory = tmp_path / "候选 集合"
    records = builder.build_candidates(directory)
    return directory, records


def low_level(source):
    return next(
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_chunk_state_fwd_kernel"
    )


def test_frozen_hash_and_default_workspace_path():
    assert builder.BASELINE_PATH == FROZEN_PATH
    assert builder.BASELINE_SHA256 == PINNED_SHA256
    assert hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest() == PINNED_SHA256


def test_baseline_is_exact_bytes(built):
    directory, records = built
    assert len(records) == 4
    assert [record["tag"] for record in records] == [
        "baseline", "dynamic_k", "runtime_strides", "x_trans"
    ]
    assert (directory / "baseline/kernel.py").read_bytes() == FROZEN_PATH.read_bytes()
    assert records[0]["sha256"] == PINNED_SHA256


@pytest.mark.parametrize("tag", builder.CANDIDATES)
def test_python_compiles_and_checksums_match(built, tag):
    directory, records = built
    path = directory / tag / "kernel.py"
    raw = path.read_bytes()
    # Python compilation is not Triton compilation and never imports the candidate.
    compile(raw, str(path), "exec")
    record = next(item for item in records if item["tag"] == tag)
    digest = hashlib.sha256(raw).hexdigest()
    assert record["sha256"] == digest
    assert Path(record["kernel"]) == path
    assert (path.parent / "SHA256.txt").read_bytes() == (
        digest + "  kernel.py\n"
    ).encode("ascii")
    assert sorted(p.name for p in path.parent.iterdir()) == ["SHA256.txt", "kernel.py"]
    assert not list(directory.rglob("*.json"))


def test_dynamic_k_is_the_only_change(built):
    directory, _ = built
    original = FROZEN_PATH.read_bytes()
    static = b"for offset in range(0, chunk_size, BLOCK_SIZE_K):"
    dynamic = b"for offset in range(0, length, BLOCK_SIZE_K):"
    assert original.count(static) == 1
    actual = (directory / "dynamic_k/kernel.py").read_bytes()
    assert actual == original.replace(static, dynamic, 1)


def test_runtime_strides_are_the_only_change(built):
    directory, _ = built
    original = FROZEN_PATH.read_bytes()
    expected, count = re.subn(
        rb"^(        stride_\w+): tl\.constexpr,$", rb"\1: tl.int64,",
        original, flags=re.MULTILINE,
    )
    assert count == 16
    actual = (directory / "runtime_strides/kernel.py").read_bytes()
    assert actual == expected
    low = low_level(actual)
    strides = [arg for arg in low.args.args if arg.arg.startswith("stride_")]
    assert len(strides) == 16
    assert all(ast.unparse(arg.annotation) == "tl.int64" for arg in strides)
    assert "        seqlen: tl.constexpr," in actual.decode("utf-8")
    assert b"for offset in range(0, chunk_size, BLOCK_SIZE_K):" in actual


def test_x_trans_is_only_layout_change_with_static_k_and_constexpr(built):
    directory, _ = built
    original = FROZEN_PATH.read_bytes().decode("utf-8")
    actual = (directory / "x_trans/kernel.py").read_bytes().decode("utf-8")
    expected = original.replace(
        "x_ptrs = x_ptr + m[:, None] * stride_x_hdim + k[None, :] * stride_x_seqlen",
        "x_ptrs = x_ptr + k[:, None] * stride_x_seqlen + m[None, :] * stride_x_hdim",
        1,
    ).replace(
        "                x = tl.load(\n"
        "                    x_ptrs, mask=(m[:, None] < hdim) & valid_k[None, :], other=0.0\n"
        "                )",
        "                x = tl.trans(tl.load(\n"
        "                    x_ptrs, mask=valid_k[:, None] & (m[None, :] < hdim), other=0.0\n"
        "                ))",
        1,
    )
    assert actual == expected
    low = low_level(actual)
    assert len([arg for arg in low.args.args if arg.arg.startswith("stride_")]) == 16
    assert all(
        ast.unparse(arg.annotation) == "tl.constexpr"
        for arg in low.args.args if arg.arg.startswith("stride_")
    )
    assert "for offset in range(0, chunk_size, BLOCK_SIZE_K):" in actual
    # Exact source equality also rules out shape-specific dispatch or extra guards.
    assert ast.dump(ast.parse(actual)) != ast.dump(ast.parse(original))


@pytest.mark.parametrize("length,hdim", [(0, 1), (1, 17), (17, 63), (32, 64), (47, 65)])
def test_transposed_x_pointer_and_full_mask_equivalence(length, hdim):
    # Independent integer/mask oracle, including tail M/K and noncontiguous strides.
    for offset in (0, 32, 64):
        for pid_m in (0, 1):
            for m_local in range(64):
                m = pid_m * 64 + m_local
                for k in range(32):
                    original_mask = (m < hdim) and (k < length - offset)
                    transposed_mask = (k < length - offset) and (m < hdim)
                    assert original_mask == transposed_mask
                    for stride_m, stride_k in ((1, 192), (3, 768)):
                        original_pointer = m * stride_m + (offset + k) * stride_k
                        transposed_pointer = (offset + k) * stride_k + m * stride_m
                        assert original_pointer == transposed_pointer


@pytest.mark.parametrize("tag", builder.CANDIDATES)
def test_fp32_and_existing_safety_paths_are_preserved(built, tag):
    directory, _ = built
    source = (directory / tag / "kernel.py").read_bytes().decode("utf-8")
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
    ):
        assert invariant in source
    assert "hf32" not in source.lower()
    assert "tf32" not in source.lower()
    # No existing mixed-precision branch is enabled or modified by these transforms.
    assert source.count("DOT_MODE") == FROZEN_PATH.read_bytes().decode("utf-8").count("DOT_MODE")


def test_unknown_source_and_candidate_rejected_without_output(tmp_path):
    bad = tmp_path / "tampered.py"
    bad.write_bytes(FROZEN_PATH.read_bytes() + b"\n")
    directory = tmp_path / "rejected"
    with pytest.raises(ValueError, match="pinned frozen R4"):
        builder.build_candidates(directory, baseline_path=bad)
    assert not directory.exists()
    with pytest.raises(ValueError, match="Unknown candidate"):
        builder.transform_source(FROZEN_PATH.read_bytes(), "mixed_precision")
    with pytest.raises(ValueError, match="one exact"):
        builder.replace_once("same same", "same", "different")


def test_default_baseline_resolution_ignores_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    records = builder.build_candidates(tmp_path / "elsewhere")
    assert records[0]["sha256"] == PINNED_SHA256


def test_existing_output_and_missing_parent_rejected(tmp_path):
    directory = tmp_path / "existing"
    directory.mkdir()
    with pytest.raises(FileExistsError):
        builder.build_candidates(directory)
    assert not list(directory.iterdir())
    with pytest.raises(ValueError, match="parent"):
        builder.build_candidates(tmp_path / "missing/child")


def test_optional_template_not_required_and_copied_byte_exactly(tmp_path):
    template = tmp_path / "vector.py"
    # A source-generation fixture, not a numerical implementation or NPU result.
    raw = b"def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):\n    return None\n"
    template.write_bytes(raw)
    directory = tmp_path / "with_template"
    records = builder.build_candidates(directory, template_path=template)
    assert len(records) == 5
    assert records[-1]["tag"] == "vector_fp32"
    assert (directory / "vector_fp32/kernel.py").read_bytes() == raw


@pytest.mark.parametrize("source", [
    "def broken(: pass",
    "def run(x): return x",
    'RUN_DOT_PRECISION = "bf16"\ndef run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size): pass',
    'MODE = "hf32"\ndef run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size): pass',
    'def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size): return x.to(tl.bfloat16)',
    'def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size): return tl.cast(x, tl.float16)',
    'def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size): return tl.dot(x, B, input_precision=mode)',
])
def test_invalid_template_fails_before_output(tmp_path, source):
    template = tmp_path / "invalid.py"
    template.write_bytes(source.encode("utf-8"))
    directory = tmp_path / "invalid_output"
    with pytest.raises((ValueError, SyntaxError)):
        builder.build_candidates(directory, template_path=template)
    assert not directory.exists()


@pytest.mark.parametrize("precision", [None, "fp32", "ieee"])
def test_new_dot_requires_explicit_ieee_precision(tmp_path, precision):
    keyword = "" if precision is None else ", input_precision={!r}".format(precision)
    source = (
        "def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):\n"
        "    return tl.dot(x, B{})\n".format(keyword)
    )
    raw = source.encode("utf-8")
    template = tmp_path / "dot.py"
    template.write_bytes(raw)
    output = tmp_path / "dot_output"
    if precision == "ieee":
        records = builder.build_candidates(output, template_path=template)
        assert records[-1]["tag"] == "vector_fp32"
        assert (output / "vector_fp32/kernel.py").read_bytes() == raw
    else:
        with pytest.raises(ValueError, match="requires explicit input_precision"):
            builder.build_candidates(output, template_path=template)
        assert not output.exists()


def test_real_r7_template_integration(tmp_path):
    template = builder.HERE / "r7_kernel.py"
    raw = template.read_bytes()
    frozen_low = low_level(FROZEN_PATH.read_bytes())
    assert ast.dump(low_level(raw)) == ast.dump(frozen_low)
    directory = tmp_path / "real_r7"
    records = builder.build_candidates(directory, template_path=template)
    assert [record["tag"] for record in records] == [
        "baseline", "dynamic_k", "runtime_strides", "x_trans", "vector_fp32"
    ]
    assert (directory / "vector_fp32/kernel.py").read_bytes() == raw
    assert records[-1]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (directory / "baseline/kernel.py").read_bytes() == FROZEN_PATH.read_bytes()
    compile(raw, "vector_fp32/kernel.py", "exec")


@pytest.mark.parametrize("mutation", ["baseline_branch", "extra_cast", "precision_config"])
def test_real_template_precision_exemption_is_narrow(tmp_path, mutation):
    source = (builder.HERE / "r7_kernel.py").read_bytes().decode("utf-8")
    if mutation == "baseline_branch":
        assert source.count("if DOT_MODE == 1:") == 1
        source = source.replace("if DOT_MODE == 1:", "if DOT_MODE == 0:", 1)
    elif mutation == "extra_cast":
        source += "\ndef new_cast(x):\n    return x.to(tl.bfloat16)\n"
    else:
        assert source.count('RUN_DOT_PRECISION = "fp32"') == 1
        source = source.replace('RUN_DOT_PRECISION = "fp32"', 'RUN_DOT_PRECISION = "bf16"', 1)
    template = tmp_path / "invalid_r7.py"
    template.write_bytes(source.encode("utf-8"))
    output = tmp_path / "rejected_r7"
    with pytest.raises(ValueError):
        builder.build_candidates(output, template_path=template)
    assert not output.exists()


def test_unbound_run_precision_config_is_not_exempt(tmp_path):
    source = (
        "def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):\n"
        "    return chunk_state_fwd(x, dot_precision=RUN_DOT_PRECISION)\n"
    )
    template = tmp_path / "unbound.py"
    template.write_bytes(source.encode("utf-8"))
    with pytest.raises(ValueError, match="IEEE/FP32"):
        builder.build_candidates(tmp_path / "unbound_output", template_path=template)


def test_cli_uses_frozen_default_and_emits_only_summary(tmp_path):
    output = tmp_path / "cli"
    completed = subprocess.run(
        [sys.executable, "-B", str(Path(builder.__file__).resolve()), "--output-dir", str(output)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert len(completed.stdout.splitlines()) == 4
    assert completed.stdout.splitlines()[0] == "baseline " + PINNED_SHA256
    assert (output / "baseline/kernel.py").read_bytes() == FROZEN_PATH.read_bytes()
