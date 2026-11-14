"""R7 host routing/FP32 source contracts, not NPU compilation or timing."""

import ast
from pathlib import Path

import pytest
import torch

import r7_kernel as candidate


def inputs(chunk_size, *, hdim=5, dstate=7, lengths=(0, 3), batched=False, strided=False):
    total, heads, groups = sum(lengths), 4, 2
    batch = (2,) if batched else ()
    x = torch.zeros((*batch, total, heads, hdim), dtype=torch.bfloat16)
    b = torch.zeros((*batch, total, groups, dstate), dtype=torch.bfloat16)
    dt = torch.ones((*batch, heads, len(lengths), chunk_size), dtype=torch.float32)
    da = torch.zeros_like(dt)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    if batched:
        cu = cu.repeat(2, 1)
    if strided:
        def spaced(value):
            result = torch.empty((*value.shape[:-1], value.shape[-1] * 2), dtype=value.dtype)
            result[..., ::2] = value
            return result[..., ::2]
        x, b, dt, da, cu = map(spaced, (x, b, dt, da, cu))
    return x, b, dt, da, chunk_size, cu


class Recorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.calls.append((grid, kwargs))
        return launch


@pytest.fixture
def launches(monkeypatch):
    vector, baseline = Recorder(), Recorder()
    monkeypatch.setattr(candidate, '_require_backend', lambda device: None)
    monkeypatch.setattr(candidate, '_chunk_state_vector_kernel', vector)
    monkeypatch.setattr(candidate, '_chunk_state_fwd_kernel', baseline)
    return vector.calls, baseline.calls


@pytest.mark.parametrize('chunk_size', [1, 8, 16, 32, 128, 256])
@pytest.mark.parametrize('strided', [False, True])
def test_shape_only_routing_and_launch_contract(launches, chunk_size, strided):
    args = inputs(chunk_size, lengths=(0, 1), strided=strided)
    out = candidate.chunk_state_fwd(*args, semantics='competition')
    vector, baseline = launches
    expected_vector = chunk_size <= 32
    assert len(vector) == int(expected_vector)
    assert len(baseline) == int(not expected_vector)
    grid, call = (vector or baseline)[0]
    assert out.shape == (2, 4, 5, 7)
    assert out.dtype == torch.float32
    assert grid[1:] == (2, 4)
    assert call['DOT_MODE'] == 0
    assert call['nheads_ngroups_ratio'] == 2
    assert call['stride_x_hdim'] == (1 if expected_vector else args[0].stride(-1))
    assert call['stride_b_dstate'] == (1 if expected_vector else args[1].stride(-1))
    assert call['stride_dt_csize'] == args[2].stride(-1)
    if expected_vector and strided:
        torch.testing.assert_close(call['x_ptr'], args[0])
        torch.testing.assert_close(call['b_ptr'], args[1])
        assert call['x_ptr'].is_contiguous() and call['b_ptr'].is_contiguous()
    if not strided:
        assert call['x_ptr'] is args[0] and call['b_ptr'] is args[1]
    assert call['cu_chunk_seqlens_ptr'].is_contiguous()
    if expected_vector:
        assert (call['BLOCK_SIZE_M'], call['BLOCK_SIZE_N']) == (4, 64)
        assert call['BLOCK_SIZE_K'] == 1 << (chunk_size - 1).bit_length()


def test_batched_input_preserves_formal_packed_contract(launches):
    with pytest.raises(ValueError, match='packed'):
        candidate.chunk_state_fwd(*inputs(16, batched=True, strided=True), semantics='competition')
    assert launches == ([], [])


def test_zero_chunk_count_does_not_launch(launches):
    out = candidate.chunk_state_fwd(*inputs(8, lengths=()), semantics='competition')
    assert out.shape == (0, 4, 5, 7)
    assert launches == ([], [])


def test_formal_run_keeps_fp32(launches):
    x, b, dt, da, cs, cu = inputs(8)
    out = candidate.run(b, x, dt, da, cu, cs)
    assert out.dtype == torch.float32
    assert launches[0][0][1]['DOT_MODE'] == 0


def test_vector_source_uses_fp32_multiply_reduce_without_dot():
    source = Path(candidate.__file__).read_text(encoding='utf-8')
    tree = ast.parse(source)
    kernel = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == '_chunk_state_vector_kernel')
    code = ast.get_source_segment(source, kernel)
    assert 'tl.sum(products, axis=0)' in code
    assert 'x[:, :, None] * weighted_b[:, None, :]' in code
    assert 'tl.exp(delta) * dt' in code
    assert 'tl.dot' not in code
    assert 'tl.bfloat16' not in code and 'tl.float16' not in code
    assert code.count('.to(tl.float32)') == 5
    assert 'chunk_size - 1' in code
    guard = next(node for node in kernel.body if isinstance(node, ast.If))
    assert 'length == 0' in ast.get_source_segment(source, guard.test)
    for branch in [guard.body, guard.orelse]:
        assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == 'store' for item in branch for node in ast.walk(item))


def test_large_chunk_kernel_matches_frozen_baseline_ast():
    root = Path(__file__).resolve().parents[6]
    frozen = root / '.narrafork/artifacts/submission-r4-001/kernel.py'
    def dot_ast(path):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        fn = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == '_chunk_state_fwd_kernel')
        return ast.dump(fn, include_attributes=False)
    assert dot_ast(Path(candidate.__file__)) == dot_ast(frozen)
