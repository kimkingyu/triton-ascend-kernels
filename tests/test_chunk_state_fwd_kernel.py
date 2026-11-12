"""Replay a 2026 spring NWPU fixture, not the current contest's full evaluator.

Accuracy and optional timings always launch the submitted kernel, not a copy.
The historical embedded baseline is deliberately not used for speedup claims.
"""

import json

import pytest
import torch

from test_common import (
    assert_states_close,
    benchmark_end_to_end,
    convert_tensor_with_device_type,
    load_fixture,
)


def _prepare_case(ptfile_path, device):
    data = load_fixture(ptfile_path)
    expected = data["gpu_output"]["states_ptr"].detach().clone()
    input_data = convert_tensor_with_device_type(data["input_data"], str(device))
    for key, value in data["input_data"].items():
        if isinstance(value, torch.Tensor):
            assert input_data[key].stride() == value.stride()
    # A missed store must not accidentally match a prefilled fixture output.
    input_data["states_ptr"].fill_(float("nan"))
    # Historical metadata has BLOCK_SIZE_M=400, invalid for tl.arange.
    # Repair only launch tiling/grid; do not alter tensor data or the golden.
    input_data.update(BLOCK_SIZE_M=64, BLOCK_SIZE_N=32, BLOCK_SIZE_K=32)
    hdim, dstate = input_data["hdim"], input_data["dstate"]
    grid = (
        ((hdim + 63) // 64) * ((dstate + 31) // 32),
        input_data["cu_chunk_seqlens_ptr"].numel() - 1,
        input_data["x_ptr"].shape[1],
    )
    return data, input_data, expected, grid


def _assert_golden_unchanged(data, expected):
    torch.testing.assert_close(
        data["gpu_output"]["states_ptr"], expected, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.functiontest
def test_fixture_accuracy(npu_device, ptfile_path):
    from kernel import _chunk_state_fwd_kernel

    data, input_data, expected, grid = _prepare_case(ptfile_path, npu_device)
    # Replay historical tensors with valid candidate tiling, not a full evaluator.
    _chunk_state_fwd_kernel[grid](**input_data)
    torch.npu.synchronize()
    assert_states_close(input_data["states_ptr"], expected)
    _assert_golden_unchanged(data, expected)
    print(
        "Historical fixture only: {}; original grid={}, candidate grid={}, "
        "block_sizes=(64, 32, 32). Repaired launch metadata, not official "
        "evaluation.".format(ptfile_path, data["grid"], grid)
    )


@pytest.mark.perftest
def test_perf(npu_device, ptfile_path, request):
    from kernel import _chunk_state_fwd_kernel

    data, input_data, expected, grid = _prepare_case(ptfile_path, npu_device)

    def launch_candidate():
        # All allocations and device transfers happened before this closure.
        _chunk_state_fwd_kernel[grid](**input_data)

    launch_candidate()
    torch.npu.synchronize()
    assert_states_close(input_data["states_ptr"], expected)
    _assert_golden_unchanged(data, expected)

    timing = benchmark_end_to_end(
        launch_candidate,
        warmup=request.config.getoption("--perf-warmup"),
        repeats=request.config.getoption("--perf-repeat"),
    )
    assert_states_close(input_data["states_ptr"], expected)
    _assert_golden_unchanged(data, expected)
    report = {
        "fixture": ptfile_path,
        "fixture_scope": "2026 spring NWPU historical sample only",
        "measurement": "candidate synchronized end-to-end time, not official scoring",
        "baseline_speedup": "not measured; no baseline timing",
        "original_grid": data["grid"],
        "candidate_grid": grid,
        "original_block_sizes": [
            data["input_data"][key]
            for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
        ],
        "candidate_block_sizes": [64, 32, 32],
        "launch_metadata_note": "historical launch metadata repaired; not an evaluation pass",
        "tensor_arguments": {
            key: {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "stride": list(value.stride()),
            }
            for key, value in input_data.items()
            if isinstance(value, torch.Tensor)
        },
        "timing": timing,
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
