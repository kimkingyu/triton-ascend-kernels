"""CPU 数学/接口回归；NPU 用例显式跳过时不代表 kernel 已通过。"""

import hashlib
import math
from pathlib import Path

import pytest
import torch

import kernel
from reference import chunk_state_fwd_reference, validate_inputs
from test_common import assert_states_close, load_fixture


HISTORICAL_FIXTURE = Path(__file__).with_name("_chunk_state_fwd_kernel_v2.pt")
HISTORICAL_SHA256 = "346258ac464ea8ee94a08aab34e72ca7ca2d1435f7547b2b1092e22498c882b6"


def make_inputs(
    dtype=torch.float32,
    batch=None,
    nheads=4,
    ngroups=2,
    hdim=3,
    dstate=5,
    chunk_size=4,
    boundaries=(0, 4, 7),
):
    generator = torch.Generator().manual_seed(79)
    length = boundaries[-1]
    chunks = len(boundaries) - 1
    prefix = () if batch is None else (batch,)
    x = torch.randn(prefix + (length, nheads, hdim), generator=generator).to(dtype)
    b = torch.randn(prefix + (length, ngroups, dstate), generator=generator).to(dtype)
    dt = torch.rand(prefix + (nheads, chunks, chunk_size), generator=generator) * 0.5
    da = -torch.cumsum(torch.rand(dt.shape, generator=generator) * 0.1, dim=-1)
    return dict(
        x=x,
        b=b,
        dt=dt,
        dA_cumsum=da,
        chunk_size=chunk_size,
        cu_chunk_seqlens=torch.tensor(boundaries, dtype=torch.int64),
    )


def scalar_oracle(inputs):
    """仅用于小张量：Python 双精度逐元素累加，不复用张量参考的 matmul。"""
    x, b = inputs["x"], inputs["b"]
    dt, da = inputs["dt"], inputs["dA_cumsum"]
    cu, chunk_size = inputs["cu_chunk_seqlens"], inputs["chunk_size"]
    heads, hdim = x.shape[1:]
    dstate = b.shape[-1]
    ratio = heads // b.shape[1]
    out = torch.zeros((cu.numel() - 1, heads, hdim, dstate), dtype=torch.float64)
    for chunk, (start, end) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        for head in range(heads):
            for m in range(hdim):
                for n in range(dstate):
                    for k, token in enumerate(range(start, end)):
                        scale = math.exp(
                            float(da[head, chunk, chunk_size - 1])
                            - float(da[head, chunk, k])
                        ) * float(dt[head, chunk, k])
                        out[chunk, head, m, n] += (
                            float(x[token, head, m])
                            * float(b[token, head // ratio, n])
                            * scale
                        )
    return out.to(x.dtype)


def strided_copy(tensor):
    storage = torch.empty(
        tensor.shape[:-1] + (tensor.shape[-1] * 2,), dtype=tensor.dtype
    )
    result = storage[..., ::2]
    result.copy_(tensor)
    return result


class RecordingKernel:
    """只验证 host 调度，不模拟或宣称执行 Triton。"""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.calls.append((grid, kwargs))
            expected = chunk_state_fwd_reference(
                kwargs["x_ptr"],
                kwargs["b_ptr"],
                kwargs["dt_ptr"],
                kwargs["dA_cumsum_ptr"],
                kwargs["chunk_size"],
                kwargs["cu_chunk_seqlens_ptr"],
            )
            kwargs["states_ptr"].copy_(expected)

        return launch


@pytest.fixture
def recording_backend(monkeypatch):
    recorder = RecordingKernel()
    monkeypatch.setattr(kernel, "_require_backend", lambda device: None)
    monkeypatch.setattr(kernel, "_chunk_state_fwd_kernel", recorder)
    return recorder


def test_hand_computed_states():
    inputs = make_inputs(
        nheads=1, ngroups=1, hdim=1, dstate=1, boundaries=(0, 2), chunk_size=2
    )
    inputs["x"][:] = torch.tensor([[[2.0]], [[3.0]]])
    inputs["b"][:] = torch.tensor([[[4.0]], [[5.0]]])
    inputs["dt"].fill_(1)
    inputs["dA_cumsum"].zero_()
    assert chunk_state_fwd_reference(**inputs).item() == 23.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_reference_against_scalar_math(dtype, groups):
    inputs = make_inputs(dtype=dtype, ngroups=groups, hdim=2, dstate=2)
    expected = scalar_oracle(inputs)
    actual = chunk_state_fwd_reference(**inputs, mathematical=True)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_noncontiguous_inputs_and_output(dtype):
    inputs = make_inputs(dtype=dtype)
    expected = chunk_state_fwd_reference(**inputs)
    for name in ("x", "b", "dt", "dA_cumsum", "cu_chunk_seqlens"):
        inputs[name] = strided_copy(inputs[name])
    storage = torch.full(
        expected.shape[:-1] + (expected.shape[-1] * 2,), 99.0, dtype=dtype
    )
    states = storage[..., ::2]
    actual = chunk_state_fwd_reference(**inputs, states=states)
    assert actual is states
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.all(storage[..., 1::2] == 99)


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_batched_reference_does_not_reuse_first_batch(batch):
    inputs = make_inputs(batch=batch)
    actual = chunk_state_fwd_reference(**inputs)
    assert actual.shape == (batch, 2, 4, 3, 5)
    for index in range(batch):
        packed = dict(inputs)
        for name in ("x", "b", "dt", "dA_cumsum"):
            packed[name] = inputs[name][index]
        torch.testing.assert_close(actual[index], chunk_state_fwd_reference(**packed))
    if batch > 1:
        assert not torch.equal(actual[0], actual[1])


def test_individual_batch_boundaries():
    inputs = make_inputs(batch=2)
    inputs["cu_chunk_seqlens"] = torch.tensor([[0, 4, 7], [0, 3, 7]], dtype=torch.int32)
    actual = chunk_state_fwd_reference(**inputs)
    for index in range(2):
        packed = {
            name: value[index] if isinstance(value, torch.Tensor) else value
            for name, value in inputs.items()
        }
        torch.testing.assert_close(actual[index], chunk_state_fwd_reference(**packed))


@pytest.mark.parametrize(
    "boundaries", [(0, 0, 4, 7), (0, 3, 3, 7), (0, 4, 7, 7), (0, 0)]
)
def test_empty_chunks_are_zero(boundaries):
    inputs = make_inputs(boundaries=boundaries)
    actual = chunk_state_fwd_reference(**inputs)
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if start == end:
            assert torch.count_nonzero(actual[index]) == 0


def test_zero_chunks_need_no_launch(recording_backend):
    inputs = make_inputs(boundaries=(0,))
    result = kernel.chunk_state_fwd(**inputs)
    assert result.shape == (0, 4, 3, 5)
    assert recording_backend.calls == []


def test_tail_uses_fixed_last_decay_slot():
    inputs = make_inputs(nheads=1, ngroups=1, hdim=1, dstate=1, boundaries=(0, 1))
    inputs["x"].fill_(1)
    inputs["b"].fill_(1)
    inputs["dt"].fill_(1)
    inputs["dA_cumsum"].zero_()
    inputs["dA_cumsum"][0, 0, -1] = math.log(2)
    torch.testing.assert_close(
        chunk_state_fwd_reference(**inputs), torch.full((1, 1, 1, 1), 2.0)
    )


@pytest.mark.parametrize(
    "dtype,scale,weight", [(torch.float16, 1e-8, 60000.0), (torch.bfloat16, 1.003, 1.5)]
)
def test_scale_must_not_be_rounded_before_multiplication(dtype, scale, weight):
    inputs = make_inputs(
        dtype=dtype,
        nheads=1,
        ngroups=1,
        hdim=1,
        dstate=1,
        boundaries=(0, 1),
        chunk_size=1,
    )
    inputs["x"].fill_(1)
    inputs["b"].fill_(weight)
    inputs["dt"].fill_(scale)
    inputs["dA_cumsum"].zero_()
    actual = chunk_state_fwd_reference(**inputs)
    correct = (inputs["b"].float() * inputs["dt"].flatten()[0]).to(dtype)
    premature = inputs["b"] * inputs["dt"].to(dtype).flatten()[0]
    torch.testing.assert_close(actual.flatten(), correct.flatten(), rtol=0, atol=0)
    assert not torch.equal(correct, premature)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_float32_preallocated_states(dtype):
    inputs = make_inputs(dtype=dtype)
    states = torch.empty(validate_inputs(**inputs).output_shape, dtype=torch.float32)
    assert chunk_state_fwd_reference(**inputs, states=states) is states
    assert torch.isfinite(states).all()


@pytest.mark.parametrize(
    "case",
    [
        "chunk_zero",
        "chunk_bool",
        "x_rank",
        "b_length",
        "dt_shape",
        "da_shape",
        "cu_dtype",
        "cu_empty",
        "cu_start",
        "cu_end",
        "cu_length",
        "x_dtype",
        "group_ratio",
        "device",
    ],
)
def test_bad_inputs_are_rejected(case):
    inputs = make_inputs()
    if case == "chunk_zero":
        inputs["chunk_size"] = 0
    elif case == "chunk_bool":
        inputs["chunk_size"] = True
    elif case == "x_rank":
        inputs["x"] = inputs["x"][0]
    elif case == "b_length":
        inputs["b"] = inputs["b"][:-1]
    elif case == "dt_shape":
        inputs["dt"] = inputs["dt"][:, :1]
    elif case == "da_shape":
        inputs["dA_cumsum"] = inputs["dA_cumsum"][:, :, :-1]
    elif case == "cu_dtype":
        inputs["cu_chunk_seqlens"] = inputs["cu_chunk_seqlens"].float()
    elif case == "cu_empty":
        inputs["cu_chunk_seqlens"] = torch.empty(0, dtype=torch.int64)
    elif case == "cu_start":
        inputs["cu_chunk_seqlens"][0] = 1
    elif case == "cu_end":
        inputs["cu_chunk_seqlens"][-1] = 6
    elif case == "cu_length":
        inputs["cu_chunk_seqlens"][1] = 5
    elif case == "x_dtype":
        inputs["x"] = inputs["x"].double()
    elif case == "group_ratio":
        inputs["b"] = torch.ones(7, 3, 5)
    elif case == "device":
        inputs["b"] = inputs["b"].to("meta")
    with pytest.raises((ValueError, TypeError)):
        validate_inputs(**inputs)


def test_decreasing_boundaries_rejected():
    inputs = make_inputs(boundaries=(0, 4, 3, 7))
    with pytest.raises(ValueError, match="chunk lengths"):
        validate_inputs(**inputs)


@pytest.mark.parametrize("case", ["shape", "dtype", "overlap"])
def test_invalid_output_rejected(case):
    inputs = make_inputs()
    shape = validate_inputs(**inputs).output_shape
    if case == "shape":
        states = torch.empty(shape[:-1])
    elif case == "dtype":
        states = torch.empty(shape, dtype=torch.float64)
    else:
        states = torch.empty(1).expand(shape)
    with pytest.raises((TypeError, ValueError)):
        validate_inputs(**inputs, states=states)


def test_output_sharing_input_storage_rejected():
    inputs = make_inputs(
        nheads=1, ngroups=1, hdim=1, dstate=1, boundaries=(0, 1), chunk_size=1
    )
    with pytest.raises(ValueError, match="share storage"):
        validate_inputs(**inputs, states=inputs["x"].view(1, 1, 1, 1))


def test_cpu_kernel_execution_is_not_silently_faked():
    with pytest.raises(RuntimeError, match="requires an NPU/CUDA"):
        kernel.chunk_state_fwd(**make_inputs())


@pytest.mark.parametrize(
    "blocks", [(15, 32, 32), (64, 33, 32), (64, 64), (True, 64, 32)]
)
def test_bad_tile_configs_rejected(blocks):
    with pytest.raises(ValueError, match="block_sizes"):
        kernel.chunk_state_fwd(**make_inputs(), block_sizes=blocks)


@pytest.mark.parametrize("batched", [False, True])
def test_wrapper_routes_actual_batch_views_and_strides(recording_backend, batched):
    inputs = make_inputs(batch=2 if batched else None)
    for name in ("x", "b", "dt", "dA_cumsum", "cu_chunk_seqlens"):
        inputs[name] = strided_copy(inputs[name])
    expected = chunk_state_fwd_reference(**inputs)
    states = strided_copy(torch.full_like(expected, float("nan")))
    output = kernel.chunk_state_fwd(**inputs, states=states, block_sizes=(16, 16, 16))
    assert output is states
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert len(recording_backend.calls) == (2 if batched else 1)
    for index, (grid, kwargs) in enumerate(recording_backend.calls):
        assert grid == (1, 2, 4)
        expected_x = inputs["x"][index] if batched else inputs["x"]
        assert kwargs["x_ptr"].data_ptr() == expected_x.data_ptr()
        assert kwargs["stride_x_seqlen"] == expected_x.stride(0)
        assert kwargs["stride_x_hdim"] == expected_x.stride(2)
        assert kwargs["stride_states_dstate"] == states.stride(-1)
        assert kwargs["cu_chunk_seqlens_ptr"].is_contiguous()


def test_comparator_detects_wrong_output_and_preserves_golden():
    expected = torch.tensor([1.0, -2.0, 3.0])
    saved = expected.clone()
    with pytest.raises(AssertionError):
        assert_states_close(torch.zeros_like(expected), expected)
    with pytest.raises(AssertionError):
        assert_states_close(torch.full_like(expected, float("nan")), expected)
    torch.testing.assert_close(expected, saved, rtol=0, atol=0)


def test_historical_fixture_integrity_and_metadata():
    assert (
        hashlib.sha256(HISTORICAL_FIXTURE.read_bytes()).hexdigest() == HISTORICAL_SHA256
    )
    data = load_fixture(HISTORICAL_FIXTURE)
    assert tuple(data["input_data"]["x_ptr"].shape) == (128, 16, 128)
    assert data["input_data"]["BLOCK_SIZE_M"] == 400
    assert torch.isfinite(data["gpu_output"]["states_ptr"]).all()


@pytest.mark.xfail(
    strict=True,
    reason="已知历史 FP32 golden 与 IEEE 张量参考不一致；保留原值和原阈值，不作为本次赛事正确性证明",
)
def test_historical_golden_against_ieee_reference():
    data = load_fixture(HISTORICAL_FIXTURE)
    args = data["input_data"]
    expected = data["gpu_output"]["states_ptr"].clone()
    actual = chunk_state_fwd_reference(
        args["x_ptr"],
        args["b_ptr"],
        args["dt_ptr"],
        args["dA_cumsum_ptr"],
        args["chunk_size"],
        args["cu_chunk_seqlens_ptr"],
    )
    assert_states_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch", [None, 2])
def test_npu_synthetic_against_independent_reference(npu_device, dtype, batch):
    cpu_inputs = make_inputs(dtype=dtype, batch=batch, boundaries=(0, 0, 4, 7))
    expected = chunk_state_fwd_reference(**cpu_inputs)
    device_inputs = {
        name: value.to(npu_device) if isinstance(value, torch.Tensor) else value
        for name, value in cpu_inputs.items()
    }
    actual = kernel.chunk_state_fwd(**device_inputs)
    torch.npu.synchronize()
    assert_states_close(actual.cpu(), expected)


@pytest.mark.parametrize(
    "dtype,scale,weight",
    [
        (torch.float16, 1e-8, 60000.0),
        (torch.bfloat16, 1.003, 1.5),
        (torch.float32, 1.0, 2.0),
    ],
)
def test_npu_rounding_and_invalid_tail_lanes(npu_device, dtype, scale, weight):
    inputs = make_inputs(
        dtype=dtype,
        nheads=1,
        ngroups=1,
        hdim=1,
        dstate=1,
        boundaries=(0, 1),
        chunk_size=1,
    )
    inputs["x"].fill_(1)
    inputs["b"].fill_(weight)
    inputs["dt"].fill_(scale)
    inputs["dA_cumsum"].fill_(1000)
    expected = chunk_state_fwd_reference(**inputs)
    device_inputs = {
        name: value.to(npu_device) if isinstance(value, torch.Tensor) else value
        for name, value in inputs.items()
    }
    actual = kernel.chunk_state_fwd(**device_inputs)
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_default_float32_reference_against_scalar_oracle():
    inputs = make_inputs(hdim=2, dstate=2, boundaries=(0, 0, 3, 7))
    torch.testing.assert_close(
        chunk_state_fwd_reference(**inputs),
        scalar_oracle(inputs),
        rtol=2e-6,
        atol=2e-6,
    )


def test_fixture_preparation_preserves_golden_and_poisoned_output():
    from test_chunk_state_fwd_kernel import _prepare_case

    data, arguments, expected, grid = _prepare_case(HISTORICAL_FIXTURE, "cpu")
    assert grid == (2, 4, 16)
    assert arguments["BLOCK_SIZE_M"] == 64
    assert data["input_data"]["BLOCK_SIZE_M"] == 400
    assert torch.isnan(arguments["states_ptr"]).all()
    assert (
        arguments["states_ptr"].data_ptr()
        != data["gpu_output"]["states_ptr"].data_ptr()
    )
    torch.testing.assert_close(
        data["gpu_output"]["states_ptr"], expected, rtol=0, atol=0
    )
    with pytest.raises(AssertionError, match="non-finite"):
        assert_states_close(arguments["states_ptr"], expected)


def test_lfs_pointer_is_not_loaded_as_tensor_data(tmp_path):
    pointer = tmp_path / "pointer.pt"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Git LFS pointer"):
        load_fixture(pointer)
