import importlib
import importlib.util
import sys
from pathlib import Path

import pytest
import torch


# Resolve from this file, not from the pytest invocation directory.
SOLUTION_DIR = Path(__file__).resolve().parents[1]
if str(SOLUTION_DIR) not in sys.path:
    sys.path.insert(0, str(SOLUTION_DIR))

DEFAULT_PTFILE = Path(__file__).resolve().parent / "_chunk_state_fwd_kernel_v2.pt"


def pytest_addoption(parser):
    parser.addoption(
        "--ptfile_path",
        type=str,
        default=str(DEFAULT_PTFILE),
        help="Local historical fixture path; never downloaded automatically",
    )
    parser.addoption(
        "--run-perf",
        action="store_true",
        default=False,
        help="Run optional NPU end-to-end timings (not an official score)",
    )
    parser.addoption("--perf-warmup", type=int, default=5)
    parser.addoption("--perf-repeat", type=int, default=20)


def pytest_configure(config):
    config.addinivalue_line("markers", "functiontest: historical fixture accuracy")
    config.addinivalue_line("markers", "perftest: optional NPU end-to-end timing")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-perf"):
        skip_perf = pytest.mark.skip(reason="Enable optional timing with --run-perf")
        for item in items:
            if "perftest" in item.keywords:
                item.add_marker(skip_perf)


@pytest.fixture(scope="session")
def ptfile_path(request):
    path = Path(request.config.getoption("--ptfile_path")).expanduser().resolve()
    if not path.is_file():
        pytest.fail("Local fixture does not exist: {}".format(path))
    return str(path)


@pytest.fixture(scope="session")
def npu_device():
    if importlib.util.find_spec("torch_npu") is None:
        pytest.skip("torch_npu is not installed; NPU execution has not been tested")
    # An installed but broken backend must fail, including nested ImportError.
    importlib.import_module("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU hardware is unavailable")
    device = torch.device("npu:0")
    # Installed-backend initialization/runtime failures must fail, not skip.
    torch.npu.set_device(device)
    torch.npu.synchronize()
    return device
