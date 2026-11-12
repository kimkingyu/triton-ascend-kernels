import statistics
import time
from pathlib import Path

import torch


def load_fixture(path):
    """Load a trusted local tensor fixture without unsafe pickle objects."""
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.read(256).lstrip()
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(
            "Fixture is a Git LFS pointer, not tensor data: {}. "
            "Provide the local LFS object; this test never downloads it.".format(path)
        )
    return torch.load(str(path), weights_only=True, map_location="cpu")


def assert_states_close(actual, expected):
    """Compare against an independent golden using historical dtype tolerances."""
    if actual.dtype != expected.dtype:
        raise AssertionError(
            "State dtype mismatch: {} != {}".format(actual.dtype, expected.dtype)
        )
    tolerances = {
        torch.float32: (1e-3, 1e-3),
        torch.float16: (5e-3, 5e-3),
        torch.bfloat16: (5e-3, 5e-3),
    }
    if expected.dtype not in tolerances:
        raise ValueError("Unsupported state dtype: {}".format(expected.dtype))
    actual_cpu = actual.detach().to("cpu")
    expected_cpu = expected.detach().to("cpu")
    if not torch.isfinite(actual_cpu).all().item():
        raise AssertionError("Candidate states contain non-finite values")
    rtol, atol = tolerances[expected.dtype]
    torch.testing.assert_close(
        actual_cpu, expected_cpu, rtol=rtol, atol=atol, equal_nan=False
    )


def convert_tensor_with_device_type(indata: dict, device_type: str):
    """Move tensor arguments without changing their logical strides."""
    target_device = torch.device(device_type)
    outdata = {}
    for key, value in indata.items():
        if isinstance(value, torch.Tensor):
            moved = torch.empty_strided(
                value.shape, value.stride(), dtype=value.dtype, device=target_device
            )
            moved.copy_(value)
            outdata[key] = moved
        else:
            outdata[key] = value
    return outdata


def compare_data_precision(dict_ref: dict, dict_cal: dict, device_type="cpu"):
    """Compatibility entry point; comparisons never overwrite either input."""
    if not set(dict_ref).issubset(dict_cal):
        raise ValueError("The keys of dict_ref are not a subset of dict_cal")
    for key, expected in dict_ref.items():
        actual = dict_cal[key]
        if not isinstance(expected, torch.Tensor) or not isinstance(
            actual, torch.Tensor
        ):
            raise ValueError("Only tensor values are supported")
        assert_states_close(actual, expected)


def benchmark_end_to_end(fn, warmup=5, repeats=20):
    """Time host launch plus completed NPU work; not device-only kernel latency."""
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup and repeats must both be positive")
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples_ms = []
    for _ in range(repeats):
        torch.npu.synchronize()
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        "warmup": warmup,
        "repeats": repeats,
        "median_ms": statistics.median(samples_ms),
        "min_ms": min(samples_ms),
        "mean_ms": statistics.mean(samples_ms),
    }


def profiling_test(fn_triton, args=(), name="97", shape=(), tiling=()):
    """Optional legacy profiler, imported only when explicitly called on NPU."""
    import torch_npu

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        schedule=torch_npu.profiler.schedule(
            wait=1, warmup=1, active=30, repeat=1, skip_first=1
        ),
        experimental_config=experimental_config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./result_dir"),
    ) as prof:
        for _ in range(33):
            fn_triton(*args)
            torch.npu.synchronize()
            prof.step()
