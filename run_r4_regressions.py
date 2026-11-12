"""独立 FP32 边界回归；必须实际执行 NPU0，不产生官方成绩或性能成绩。"""

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import sys
import tempfile
import traceback
import uuid
from pathlib import Path

SCOPE = "extra_regressions_not_official_score"
ATOL = 0.05
RTOL = 0.05
REQUIRED_RATIO = 0.99
INPUT_KEYS = {"B", "x", "dt", "dA_cumsum", "cu_chunk_seqlens", "chunk_size"}


class NPUUnavailable(RuntimeError):
    pass


def case_specs():
    """R3 原有四例和有限的补充边界；每次返回独立配置。"""
    base = dict(nheads=4, headdim=13, ngroups=2, dstate=17)
    cases = [
        {
            "name": "varlen",
            "axes": dict(
                nheads=128,
                headdim=64,
                ngroups=8,
                dstate=128,
                chunk_size=256,
                varlen_mode=1,
            ),
        },
        {
            "name": "tail_and_irregular_dims",
            "axes": dict(base, chunk_size=32, nchunks=3, tail_len=5),
        },
        {
            "name": "empty_tail",
            "axes": dict(base, chunk_size=32, nchunks=3, tail_len=0),
            "sentinel_prefills": True,
        },
        {
            "name": "single_token",
            "axes": dict(
                nheads=1,
                headdim=1,
                ngroups=1,
                dstate=1,
                chunk_size=1,
                nchunks=1,
                tail_len=1,
            ),
        },
    ]
    for chunk_size in (8, 16, 32, 128):
        cases.append(
            {
                "name": "chunk_size_" + str(chunk_size),
                "axes": dict(base, chunk_size=chunk_size, nchunks=3, tail_len=3),
            }
        )
    cases.extend(
        [
            {
                "name": "nchunks0",
                "axes": dict(base, chunk_size=16, nchunks=0, tail_len=0),
                "zero_chunks": True,
            },
            {
                "name": "noncontiguous_seqlen_head",
                "axes": dict(base, chunk_size=16, nchunks=3, tail_len=5),
                "strided": True,
            },
            {
                "name": "grouped_B_shared",
                "axes": dict(
                    nheads=6,
                    headdim=7,
                    ngroups=1,
                    dstate=11,
                    chunk_size=16,
                    nchunks=3,
                    tail_len=5,
                ),
            },
            {
                "name": "grouped_B_per_head",
                "axes": dict(
                    nheads=6,
                    headdim=7,
                    ngroups=6,
                    dstate=11,
                    chunk_size=16,
                    nchunks=3,
                    tail_len=5,
                ),
            },
        ]
    )
    return cases


def read_source(solution_path, expected_sha256=None):
    payload = json.loads(Path(solution_path).read_text(encoding="utf-8"))
    sources = payload.get("sources")
    if (
        not isinstance(sources, list)
        or len(sources) != 1
        or sources[0].get("path") != "kernel.py"
        or not isinstance(sources[0].get("content"), str)
    ):
        raise ValueError(
            "Only a single sources/kernel.py is accepted; no ZIP extraction"
        )
    if payload.get("spec", {}).get("entry_point") != "kernel.py::run":
        raise ValueError("Expected entry point kernel.py::run")
    source = sources[0]["content"]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Source SHA256 mismatch: " + digest)
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    "RUN_DOT_PRECISION",
                    "RUN_BLOCK_SIZES",
                ):
                    if target.id in constants:
                        raise ValueError("Duplicate constant: " + target.id)
                    constants[target.id] = ast.literal_eval(node.value)
    if constants.get("RUN_DOT_PRECISION") != "fp32":
        raise ValueError("RUN_DOT_PRECISION must be the literal 'fp32'")
    blocks = constants.get("RUN_BLOCK_SIZES")
    if (
        not isinstance(blocks, tuple)
        or len(blocks) != 3
        or any(type(value) is not int or value <= 0 for value in blocks)
    ):
        raise ValueError("RUN_BLOCK_SIZES must be three positive integer literals")
    return source, digest, constants


def load_module(path):
    name = "_r4_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    # Triton JIT/inspect 仍可能通过 __module__ 查找定义模块；执行期间保留注册。
    return module


def require_npu():
    """仅真实执行入口加载后端；缺模块或硬件时绝不回退 CPU。"""
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("torch_npu")
        if not torch.npu.is_available() or torch.npu.device_count() < 1:
            raise RuntimeError("NPU0 is unavailable")
        torch.npu.set_device(0)
        torch.npu.synchronize()
        device = torch.device("npu:0")
    except Exception as error:
        raise NPUUnavailable("NOT_RUN: NPU0 required: " + str(error)) from error
    return torch, device


def make_inputs(reference, spec, device, torch):
    torch.manual_seed(419)
    axes = dict(spec["axes"])
    if spec.get("zero_chunks"):
        # 用合法非零生成请求取 dtype/device，再显式构造零块输入，避免生成器
        # 的默认值或空拼接限制妨碍 nchunks=0 的候选及官方 oracle 检查。
        axes.update(nchunks=1, tail_len=0)
    inputs = reference.make_custom_inputs(axes, str(device))
    if set(inputs) != INPUT_KEYS:
        raise ValueError("Official make_custom_inputs returned unexpected input keys")
    # 部分官方生成器用 nchunks or default；显式裁成 0，仍交给同一官方 run。
    if spec.get("zero_chunks"):
        inputs = dict(inputs)
        inputs["x"] = inputs["x"][:0]
        inputs["B"] = inputs["B"][:0]
        inputs["dt"] = inputs["dt"][:, :0, :]
        inputs["dA_cumsum"] = inputs["dA_cumsum"][:, :0, :]
        inputs["cu_chunk_seqlens"] = torch.zeros(
            1, dtype=inputs["cu_chunk_seqlens"].dtype, device=device
        )
    if spec.get("strided"):
        inputs = dict(inputs)
        for key in ("x", "B"):
            value = inputs[key]
            storage = torch.empty(
                (value.shape[0] * 2, value.shape[1] * 2, value.shape[2]),
                dtype=value.dtype,
                device=value.device,
            )
            view = storage[::2, ::2, :]
            view.copy_(value)
            inputs[key] = view
            if view.stride(-1) != 1 or view.is_contiguous():
                raise AssertionError("Failed to construct token/head strided input")
    return inputs


def compare_outputs(actual, expected, device, shape, torch):
    metrics = {
        "max_atol": ATOL,
        "max_rtol": RTOL,
        "required_matched_ratio": REQUIRED_RATIO,
        "matched_ratio": 0.0,
    }
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return False, metrics, ["Output/oracle must be a tensor"]
    issues = []
    if tuple(actual.shape) != shape or tuple(expected.shape) != shape:
        issues.append("Output/oracle shape mismatch")
    if actual.dtype != torch.float32 or expected.dtype != torch.float32:
        issues.append("Output/oracle dtype must be float32")
    if actual.device != torch.device(device) or expected.device.type != "cpu":
        issues.append("Output/oracle device mismatch (candidate NPU0, oracle CPU)")
    actual_cpu = actual.detach().cpu()
    expected_cpu = expected.detach().cpu()
    if not torch.isfinite(actual_cpu).all() or not torch.isfinite(expected_cpu).all():
        issues.append("Non-finite output/oracle")
    if issues:
        return False, metrics, issues
    difference = (actual_cpu - expected_cpu).abs()
    metrics.update(
        matched_ratio=(
            float((difference <= ATOL + RTOL * expected_cpu.abs()).double().mean())
            if difference.numel()
            else 1.0
        ),
        max_abs_error=float(difference.max()) if difference.numel() else 0.0,
        elements=difference.numel(),
    )
    if metrics["matched_ratio"] < REQUIRED_RATIO:
        issues.append("Public tolerance/matched-ratio gate failed")
    return not issues, metrics, issues


def evaluate_case(candidate, reference, spec, device, torch, synchronize):
    """可在 CPU 单测中注入桩；生产调用只能来自 require_npu。"""
    row = {
        "name": spec["name"],
        "axes": spec["axes"],
        "passed": False,
        "metrics": {},
        "issues": [],
        "oracle": "definition.reference.run",
        "reference_device": "cpu",
        "candidate_device": str(device),
    }
    try:
        inputs = make_inputs(reference, spec, device, torch)
        row["input_strides"] = {key: list(inputs[key].stride()) for key in ("x", "B")}
        # 拷贝在候选执行前完成；oracle 与候选不共享任何 Tensor 存储。
        cpu_inputs = {
            key: value.detach().cpu().clone()
            if isinstance(value, torch.Tensor)
            else value
            for key, value in inputs.items()
        }
        shape = (
            inputs["cu_chunk_seqlens"].numel() - 1,
            inputs["x"].shape[1],
            inputs["x"].shape[2],
            inputs["B"].shape[2],
        )
        expected = reference.run(**cpu_inputs)
        if isinstance(expected, torch.Tensor):
            expected = expected.detach().clone()
        actual = candidate.run(**inputs)
        synchronize()
        ok, row["metrics"], issues = compare_outputs(
            actual, expected, device, shape, torch
        )
        row["issues"].extend(issues)
        # 第二次执行前冻结第一份结果，防止同一输出缓存覆盖掩盖非确定性。
        first = actual.detach().cpu().clone() if ok else None
        second = candidate.run(**inputs)
        synchronize()
        second_ok, second_metrics, second_issues = compare_outputs(
            second, expected, device, shape, torch
        )
        row["metrics"]["repeat"] = second_metrics
        row["issues"].extend("repeat: " + issue for issue in second_issues)
        deterministic = ok and second_ok and torch.equal(first, second.detach().cpu())
        row["metrics"]["deterministic_equal"] = deterministic
        if not deterministic:
            row["issues"].append("Repeated identical-input run is not equal/valid")
        if spec.get("sentinel_prefills"):
            for label, value in (("first", first), ("repeat", second)):
                exact_zero = (
                    isinstance(value, torch.Tensor)
                    and tuple(value.shape) == shape
                    and bool((value[-1] == 0).all())
                )
                row["metrics"][label + "_empty_chunk_exact_zero"] = exact_zero
                if not exact_zero:
                    row["issues"].append("Empty chunk must be exactly zero: " + label)
            verified = []
            for label, fill in (("nan", float("nan")), ("12345", 12345.0)):
                poisoned = torch.full(shape, fill, dtype=torch.float32, device=device)
                candidate.chunk_state_fwd(
                    inputs["x"],
                    inputs["B"],
                    inputs["dt"],
                    inputs["dA_cumsum"],
                    inputs["chunk_size"],
                    inputs["cu_chunk_seqlens"],
                    states=poisoned,
                    semantics="competition",
                    dot_precision=candidate.RUN_DOT_PRECISION,
                    block_sizes=candidate.RUN_BLOCK_SIZES,
                )
                synchronize()
                sentinel_ok, sentinel_metrics, sentinel_issues = compare_outputs(
                    poisoned, expected, device, shape, torch
                )
                exact_zero = bool((poisoned[-1] == 0).all())
                sentinel_metrics["empty_chunk_exact_zero"] = exact_zero
                row["metrics"]["prefill_" + label] = sentinel_metrics
                row["issues"].extend(
                    "prefill " + label + ": " + issue for issue in sentinel_issues
                )
                if not exact_zero:
                    row["issues"].append("Empty chunk must be exactly zero: " + label)
                if sentinel_ok and exact_zero:
                    verified.append(label)
            row["sentinel_prefills_verified"] = verified
        row["passed"] = not row["issues"]
    except Exception as error:
        row["issues"].append(str(error)[:4000])
        row["error_type"] = type(error).__name__
        row["traceback"] = traceback.format_exc()[-6000:]
    return row


def write_report(handle, report):
    handle.seek(0)
    json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write("\n")
    handle.truncate()
    handle.flush()


def run_regressions(solution, definition, output, expect_source_sha256=None):
    # 独占创建；之后只更新本次持有的文件句柄，绝不替换其它既有报告。
    with Path(output).open("x", encoding="utf-8") as handle:
        report = {
            "state": "FAILED",
            "issues": [],
            "cases": [],
            "source_sha256": None,
            "scope": SCOPE,
            "suite_version": "r4-boundaries-v1",
            "expected_case_names": [spec["name"] for spec in case_specs()],
        }
        try:
            source, digest, constants = read_source(solution, expect_source_sha256)
            report.update(
                source_sha256=digest,
                constants={
                    "RUN_DOT_PRECISION": constants["RUN_DOT_PRECISION"],
                    "RUN_BLOCK_SIZES": list(constants["RUN_BLOCK_SIZES"]),
                },
            )
            official = json.loads(Path(definition).read_text(encoding="utf-8"))
            reference_source = official["reference"]
            if not isinstance(reference_source, str):
                raise ValueError("definition.reference must be Python source text")
            report["reference_sha256"] = hashlib.sha256(
                reference_source.encode("utf-8")
            ).hexdigest()
            torch, device = require_npu()
            report["device"] = str(device)
            with tempfile.TemporaryDirectory(prefix="r4_regressions_") as temporary:
                root = Path(temporary)
                (root / "kernel.py").write_text(source, encoding="utf-8")
                (root / "_official_reference.py").write_text(
                    reference_source, encoding="utf-8"
                )
                # 仅执行 solution 中经检查的 kernel.py 和指定 definition 的 reference。
                # 不加载 cwd 的 kernel/reference，也不解压或执行任何 ZIP 附带文件。
                reference = load_module(root / "_official_reference.py")
                candidate = load_module(root / "kernel.py")
                if any(
                    getattr(candidate, key, None) != value
                    for key, value in constants.items()
                ):
                    raise ValueError(
                        "Loaded candidate constants differ from checked source"
                    )
                write_report(handle, report)
                for spec in case_specs():
                    row = evaluate_case(
                        candidate, reference, spec, device, torch, torch.npu.synchronize
                    )
                    report["cases"].append(row)
                    write_report(handle, report)
                report["state"] = (
                    "PASSED"
                    if all(row["passed"] for row in report["cases"])
                    else "FAILED"
                )
                if report["state"] == "FAILED":
                    report["issues"].append("One or more extra regression cases failed")
        except NPUUnavailable as error:
            report["state"] = "UNAVAILABLE"
            report["issues"].append(str(error))
            report["cases"] = [
                {
                    "name": spec["name"],
                    "axes": spec["axes"],
                    "passed": False,
                    "state": "NOT_RUN",
                    "metrics": {},
                    "issues": ["NPU0 unavailable; candidate and oracle not executed"],
                }
                for spec in case_specs()
            ]
        except Exception as error:
            report["issues"].append(type(error).__name__ + ": " + str(error)[:4000])
            report["traceback"] = traceback.format_exc()[-6000:]
        write_report(handle, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--definition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-source-sha256")
    args = parser.parse_args(argv)
    try:
        report = run_regressions(
            args.solution, args.definition, args.output, args.expect_source_sha256
        )
    except OSError as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return {"PASSED": 0, "FAILED": 1, "UNAVAILABLE": 2}[report["state"]]


if __name__ == "__main__":
    raise SystemExit(main())
