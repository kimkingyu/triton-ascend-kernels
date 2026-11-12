"""CPU-only contracts for candidate packaging, never NPU measurements."""

import ast
import builtins
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import sweep_configs


WORKSPACE = Path(__file__).resolve().parents[6]
OFFICIAL_SDK = (
    WORKSPACE / ".narrafork/references/ascend-kernelgen-evaluator/npu-kernelbench"
)
EXPECTED_ARGUMENTS = ["B", "x", "dt", "dA_cumsum", "cu_chunk_seqlens", "chunk_size"]


@pytest.fixture(scope="module")
def builder():
    return sweep_configs.load_build_solution()


@pytest.fixture
def production():
    return {"dot_precision": "fp32", "block_sizes": (64, 128, 32)}


def assert_packaged_candidate(output_dir, record, candidate):
    solution_path = output_dir / (record["tag"] + ".json")
    payload = json.loads(solution_path.read_text(encoding="utf-8"))
    assert payload["spec"]["entry_point"] == "kernel.py::run"
    assert [source["path"] for source in payload["sources"]] == ["kernel.py"]
    source = payload["sources"][0]["content"]
    tree = ast.parse(source)
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"RUN_DOT_PRECISION", "RUN_BLOCK_SIZES"}
    }
    assert constants == {
        "RUN_DOT_PRECISION": candidate["dot_precision"],
        "RUN_BLOCK_SIZES": tuple(candidate["block_sizes"]),
    }
    runs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    assert len(runs) == 1
    assert [arg.arg for arg in runs[0].args.args] == EXPECTED_ARGUMENTS
    assert (
        record["solution_sha256"]
        == hashlib.sha256(solution_path.read_bytes()).hexdigest()
    )
    assert record["source_sha256"] == hashlib.sha256(source.encode("utf-8")).hexdigest()


def test_iter_candidates_deduplicates_cartesian_product():
    candidates = list(
        sweep_configs.iter_candidates(
            ["fp32", "bf16", "fp32"], [16, 32, 16], [64, 64, 128], [16, 32, 16]
        )
    )
    keys = [
        (candidate["dot_precision"], *candidate["block_sizes"])
        for candidate in candidates
    ]
    expected = list(itertools.product(["fp32", "bf16"], [16, 32], [64, 128], [16, 32]))
    assert keys == expected
    assert len(keys) == len(set(keys)) == 16


def test_default_candidate_count():
    candidates = list(
        sweep_configs.iter_candidates(
            sweep_configs.DEFAULT_PRECISIONS,
            sweep_configs.DEFAULT_BLOCK_M,
            sweep_configs.DEFAULT_BLOCK_N,
            sweep_configs.DEFAULT_BLOCK_K,
        )
    )
    assert len(candidates) == 36
    assert {candidate["dot_precision"] for candidate in candidates} == {"fp32"}
    assert candidates.count(sweep_configs.PRODUCTION) == 1


@pytest.mark.parametrize("empty_axis", range(4))
def test_iter_candidates_empty_axis(empty_axis):
    axes = [["fp32"], [64], [128], [32]]
    axes[empty_axis] = []
    assert list(sweep_configs.iter_candidates(*axes)) == []


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (8, False),
        (24, False),
        (16, True),
        (32, True),
        (True, False),
        (-16, False),
        ("32", False),
    ],
)
def test_valid_block(size, expected):
    assert sweep_configs.valid_block(size) is expected


def test_production_default_builds_on_cpu(builder, production, tmp_path):
    record = sweep_configs.evaluate_candidate(builder, None, production, tmp_path)
    assert record["tag"] == "fp32_m64_n128_k32"
    assert record["dot_precision"] == "fp32"
    assert record["block_sizes"] == [64, 128, 32]
    assert record["is_production_default"] is True
    assert record["approximates_reference_math"] is False
    assert record["built"] is True
    assert record["local_checks_passed"] is True
    assert record["issues"] == []
    assert_packaged_candidate(tmp_path, record, production)


def test_build_does_not_import_or_execute_kernel(monkeypatch, production, tmp_path):
    original_import = builtins.__import__

    def forbid_kernel_import(name, *args, **kwargs):
        if name.split(".")[0] in {"kernel", "triton", "torch_npu"}:
            raise AssertionError("CPU packaging must not import " + name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_kernel_import)
    loaded_builder = sweep_configs.load_build_solution()
    assert Path(loaded_builder.__file__).resolve() == (
        sweep_configs.HERE / "build_solution.py"
    )
    record = sweep_configs.evaluate_candidate(
        loaded_builder, None, production, tmp_path
    )
    assert record["built"] is True
    assert record["local_checks_passed"] is True


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_approximate_candidates_apply_nondefault_constants(
    builder, precision, tmp_path
):
    candidate = {"dot_precision": precision, "block_sizes": (16, 32, 64)}
    record = sweep_configs.evaluate_candidate(builder, None, candidate, tmp_path)
    assert record["approximates_reference_math"] is True
    assert record["experimental_precision"] is True
    assert record["verified_submission"] is False
    assert record["npu_measurement_required"] is True
    assert record["is_production_default"] is False
    assert record["built"] is True
    assert record["local_checks_passed"] is True
    assert record["issues"] == []
    assert_packaged_candidate(tmp_path, record, candidate)


@pytest.mark.parametrize(
    ("candidate", "issue"),
    [
        (
            {"dot_precision": "int8", "block_sizes": (64, 128, 32)},
            "unsupported precision",
        ),
        ({"dot_precision": "fp32", "block_sizes": (8, 128, 32)}, "invalid block size"),
        ({"dot_precision": "fp32", "block_sizes": (64, 24, 32)}, "invalid block size"),
        ({"dot_precision": "fp32", "block_sizes": (64, 128, 48)}, "invalid block size"),
    ],
)
def test_invalid_candidates_are_rejected(builder, candidate, issue, tmp_path):
    record = sweep_configs.evaluate_candidate(builder, None, candidate, tmp_path)
    assert record["issues"] == [issue]
    assert record["built"] is False
    assert record["local_checks_passed"] is False
    assert not list(tmp_path.iterdir())


def test_absent_scanner_is_not_a_failure(builder, production, tmp_path):
    record = sweep_configs.evaluate_candidate(builder, None, production, tmp_path)
    assert record["official_ast_violations"] is None
    assert record["official_ast_checked"] is False
    assert record["official_ast_passed"] is None
    assert record["official_ast_status"] == "unavailable"
    assert record["official_ast_execution_status"] == "not_run"
    assert record["scanned_source_sha256"] is None
    assert record["source_readback_verified"] is False
    assert record["ast_parse_status"] == "passed"
    assert record["issues"] == []
    assert record["local_checks_passed"] is True
    assert sweep_configs.load_official_scanner(tmp_path / "missing_sdk") is None
    plan = sweep_configs.build_plan(tmp_path / "missing_sdk", [record])
    assert plan["official_ast_checked"] is False
    assert plan["official_ast_all_passed"] is False
    assert plan["official_ast_completed_candidates"] == 0
    assert plan["official_ast_passed_candidates"] == 0


def test_official_scanner_accepts_production_default(builder, production, tmp_path):
    scanner_path = OFFICIAL_SDK / "src/npu_kernelbench/evaluator/anti_hack.py"
    if not scanner_path.is_file():
        pytest.skip("Official SDK is not installed in this workspace")
    scanner = sweep_configs.load_official_scanner(OFFICIAL_SDK)
    assert scanner is not None
    before = scanner_path.read_bytes()
    record = sweep_configs.evaluate_candidate(builder, scanner, production, tmp_path)
    assert record["official_ast_violations"] == []
    assert record["official_ast_status"] == "passed"
    assert record["official_ast_checked"] is True
    assert record["official_ast_passed"] is True
    assert record["official_ast_execution_status"] == "completed"
    assert record["scanner_source_path"] == str(scanner_path.resolve())
    assert record["scanner_source_sha256"] == hashlib.sha256(before).hexdigest()
    assert scanner_path.read_bytes() == before
    assert record["scanned_source_sha256"] == record["source_sha256"]
    assert record["source_readback_verified"] is True
    assert record["ast_parse_status"] == "passed"
    assert record["issues"] == []
    assert record["local_checks_passed"] is True
    assert list(tmp_path.iterdir()) == [tmp_path / (record["tag"] + ".json")]


def test_scanner_violations_are_separate_from_local_structure(
    builder, production, tmp_path
):
    scanned_paths = []
    scanned_bytes = []
    violations = ["synthetic AST violation"]

    def scan(paths):
        scanned_paths.extend(paths)
        scanned_bytes.extend(path.read_bytes() for path in paths)
        assert all(path.is_file() and path.name == "kernel.py" for path in paths)
        return violations

    scanner = SimpleNamespace(run_ast_scan=scan, __file__=__file__)
    record = sweep_configs.evaluate_candidate(builder, scanner, production, tmp_path)
    assert len(scanned_paths) == 1
    assert scanned_paths[0].suffix == ".py"
    assert not scanned_paths[0].exists()  # 临时源码已清理，JSON 仍保留。
    assert (
        record["materialized_source_sha256"]
        == hashlib.sha256(scanned_bytes[0]).hexdigest()
    )
    assert (
        record["scanned_source_sha256"]
        == hashlib.sha256(
            scanned_bytes[0]
            .decode(record["materialized_source_encoding"])
            .encode("utf-8")
        ).hexdigest()
    )
    assert record["scanned_source_sha256"] == record["source_sha256"]
    assert record["scanned_source_hash_encoding"] == "utf-8"
    assert record["source_readback_verified"] is True
    assert record["official_ast_violations"] == violations
    assert record["official_ast_checked"] is True
    assert record["official_ast_passed"] is False
    assert record["official_ast_status"] == "violations"
    assert record["official_ast_execution_status"] == "completed"
    assert record["issues"] == ["official AST violations present"]
    assert record["local_issues"] == []
    assert record["built"] is True
    assert record["local_checks_passed"] is True


def test_existing_solution_is_preserved(builder, production, tmp_path):
    first = sweep_configs.evaluate_candidate(builder, None, production, tmp_path)
    assert first["local_checks_passed"] is True
    solution_path = tmp_path / (first["tag"] + ".json")
    before = solution_path.read_bytes()
    second = sweep_configs.evaluate_candidate(builder, None, production, tmp_path)
    assert second["built"] is False
    assert second["local_checks_passed"] is False
    assert len(second["issues"]) == 1
    assert second["issues"][0].startswith("build failed: FileExistsError:")
    assert solution_path.read_bytes() == before


def test_build_plan_counts_and_requires_npu_measurement(builder, production, tmp_path):
    candidates = [
        production,
        {"dot_precision": "bf16", "block_sizes": (16, 32, 64)},
        {"dot_precision": "fp16", "block_sizes": (16, 32, 64)},
        {"dot_precision": "int8", "block_sizes": (64, 128, 32)},
    ]
    records = [
        sweep_configs.evaluate_candidate(builder, None, candidate, tmp_path)
        for candidate in candidates
    ]
    plan = sweep_configs.build_plan(None, records)
    assert plan["total_candidates"] == 4
    assert plan["locally_valid"] == 3
    assert plan["fp32_exact_candidates"] == 1
    assert plan["approx_candidates_need_accuracy_recheck"] == 2
    assert plan["official_ast_checked"] is False
    assert plan["production_default"] == "fp32_m64_n128_k32"
    assert plan["npu_measurement_required"] is True
    assert {"latency", "speedup", "accuracy"}.isdisjoint(plan)
    assert any("NPU" in note for note in plan["notes"])


def test_main_refuses_existing_output_directory(tmp_path, capsys, monkeypatch):
    def unexpected_builder_load():
        pytest.fail("Invalid output directories must be rejected before building")

    monkeypatch.setattr(sweep_configs, "load_build_solution", unexpected_builder_load)
    assert sweep_configs.main(["--output-dir", str(tmp_path)]) == 2
    assert "Refusing to overwrite existing directory" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_main_refuses_missing_parent(tmp_path, capsys, monkeypatch):
    def unexpected_builder_load():
        pytest.fail("Missing output parents must be rejected before building")

    monkeypatch.setattr(sweep_configs, "load_build_solution", unexpected_builder_load)
    output_dir = tmp_path / "missing_parent" / "sweep"
    assert sweep_configs.main(["--output-dir", str(output_dir)]) == 2
    assert "Output parent must already exist" in capsys.readouterr().err
    assert not output_dir.parent.exists()


def test_main_writes_report_without_measurements(tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "sweep"
    sdk = tmp_path / "missing_sdk"
    scanner_inputs = []
    original_loader = sweep_configs.load_official_scanner

    def load_scanner(path):
        scanner_inputs.append(path)
        return original_loader(path)

    monkeypatch.setattr(sweep_configs, "load_official_scanner", load_scanner)
    result = sweep_configs.main(
        [
            "--output-dir",
            str(output_dir),
            "--sdk",
            str(sdk),
            "--precisions",
            "fp32",
            "bf16",
            "fp16",
            "--block-m",
            "64",
            "64",
            "--block-n",
            "128",
            "--block-k",
            "32",
        ]
    )
    assert result == 0
    assert "WARNING" in capsys.readouterr().err
    assert scanner_inputs == [sdk]
    report = json.loads((output_dir / "sweep_report.json").read_text(encoding="utf-8"))
    plan = report["plan"]
    assert plan["locally_valid"] == 3
    assert plan["total_candidates"] == len(report["candidates"]) == 3
    assert plan["npu_measurement_required"] is True
    assert {"latency", "speedup", "accuracy"}.isdisjoint(plan)
    assert any("NPU" in note for note in plan["notes"])
    assert all(record["local_checks_passed"] for record in report["candidates"])
    assert len(list(output_dir.glob("*.json"))) == 4


def test_main_default_sdk_runs_official_ast_scan(tmp_path):
    scanner_path = OFFICIAL_SDK / "src/npu_kernelbench/evaluator/anti_hack.py"
    if not scanner_path.is_file():
        pytest.skip("Official SDK is not installed in this workspace")
    assert WORKSPACE == sweep_configs.HERE.parents[4]
    output_dir = tmp_path / "official_sweep"
    result = sweep_configs.main(
        [
            "--output-dir",
            str(output_dir),
            "--precisions",
            "fp32",
            "--block-m",
            "64",
            "--block-n",
            "128",
            "--block-k",
            "32",
        ]
    )
    assert result == 0
    report = json.loads((output_dir / "sweep_report.json").read_text(encoding="utf-8"))
    assert Path(report["plan"]["sdk"]).resolve() == OFFICIAL_SDK.resolve()
    assert report["plan"]["official_ast_checked"] is True
    assert report["plan"]["locally_valid"] == 1
    assert len(report["candidates"]) == 1
    record = report["candidates"][0]
    assert record["is_production_default"] is True
    assert record["official_ast_violations"] == []
    assert record["official_ast_status"] == "passed"
    assert record["official_ast_passed"] is True
    assert record["scanned_source_sha256"] == record["source_sha256"]
    assert record["local_checks_passed"] is True


def changed_source_builder(builder, transform):
    """只改 JSON 字符串，永不 exec/import 内嵌 kernel。"""

    def build(output_path, **kwargs):
        builder.build_solution(output_path, **kwargs)
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        payload["sources"][0]["content"] = transform(payload["sources"][0]["content"])
        output_path.write_text(json.dumps(payload), encoding="utf-8")

    return SimpleNamespace(build_solution=build)


@pytest.mark.parametrize("forbidden_import", ["ctypes", "vllm"])
def test_real_official_blacklist_cannot_false_pass_json(
    builder, production, tmp_path, monkeypatch, forbidden_import
):
    scanner_path = OFFICIAL_SDK / "src/npu_kernelbench/evaluator/anti_hack.py"
    if not scanner_path.is_file():
        pytest.skip("Official SDK is not installed in this workspace")
    import os

    def never_execute(*args, **kwargs):
        pytest.fail("Embedded blacklist regression text must never execute")

    monkeypatch.setattr(os, "system", never_execute)
    scanner = sweep_configs.load_official_scanner(OFFICIAL_SDK)
    assert forbidden_import in scanner.FORBIDDEN_IMPORTS
    malicious = changed_source_builder(
        builder,
        lambda source: source
        + "\nimport os\nos.system('must-not-execute')\n"
        + f"import {forbidden_import}\n",
    )
    record = sweep_configs.evaluate_candidate(malicious, scanner, production, tmp_path)
    # 旧代码错误地传 JSON，官方直接跳过，确实会返回空列表。
    solution = tmp_path / (record["tag"] + ".json")
    assert scanner.run_ast_scan([solution]) == []
    assert record["local_checks_passed"] is True
    assert record["official_ast_checked"] is True
    assert record["official_ast_passed"] is False
    assert record["official_ast_status"] == "violations"
    assert record["official_ast_execution_status"] == "completed"
    assert record["official_ast_violations"]
    assert any(
        forbidden_import in violation for violation in record["official_ast_violations"]
    )
    assert record["scanned_source_sha256"] == record["source_sha256"]
    plan = sweep_configs.build_plan(OFFICIAL_SDK, [record])
    assert plan["official_ast_checked"] is True
    assert plan["official_ast_all_passed"] is False
    assert plan["official_ast_passed_candidates"] == 0


def test_scanner_exception_preserves_record_and_local_result(
    builder, production, tmp_path
):
    def broken_scan(paths):
        assert paths[0].name == "kernel.py"
        raise RuntimeError("scanner unavailable")

    scanner = SimpleNamespace(run_ast_scan=broken_scan, __file__=__file__)
    record = sweep_configs.evaluate_candidate(builder, scanner, production, tmp_path)
    assert record["built"] is True
    assert record["local_checks_passed"] is True
    assert record["official_ast_status"] == "error"
    assert record["official_ast_execution_status"] == "error"
    assert record["official_ast_checked"] is False
    assert record["official_ast_passed"] is None
    assert record["official_ast_violations"] is None
    assert record["official_ast_error"] == "RuntimeError: scanner unavailable"
    assert record["scanned_source_sha256"] == record["source_sha256"]
    assert list(tmp_path.iterdir()) == [tmp_path / (record["tag"] + ".json")]


@pytest.mark.parametrize("result", [None, (), "", [123]])
def test_invalid_scanner_result_is_not_a_pass(builder, production, tmp_path, result):
    scanner = SimpleNamespace(run_ast_scan=lambda paths: result, __file__=__file__)
    record = sweep_configs.evaluate_candidate(builder, scanner, production, tmp_path)
    assert record["local_checks_passed"] is True
    assert record["official_ast_status"] == "error"
    assert record["official_ast_checked"] is False
    assert record["official_ast_passed"] is None
    assert "TypeError" in record["official_ast_error"]


def test_scanner_without_provenance_is_not_official_pass(builder, production, tmp_path):
    def never_scan(paths):
        pytest.fail("Unattributed scanner must not be treated as official")

    record = sweep_configs.evaluate_candidate(
        builder, SimpleNamespace(run_ast_scan=never_scan), production, tmp_path
    )
    assert record["official_ast_status"] == "error"
    assert record["official_ast_checked"] is False
    assert record["official_ast_passed"] is None
    assert record["scanner_source_path"] is None
    assert record["scanner_source_sha256"] is None
    assert record["official_ast_execution_status"] == "not_run"
    assert "provenance unavailable" in record["official_ast_error"]


def test_syntax_failure_cannot_be_silently_skipped_by_scanner(
    builder, production, tmp_path
):
    def never_scan(paths):
        pytest.fail("Invalid source must fail ast.parse before the official scanner")

    broken = changed_source_builder(
        builder, lambda source: source + "\ndef invalid(:\n"
    )
    scanner = SimpleNamespace(run_ast_scan=never_scan, __file__=__file__)
    record = sweep_configs.evaluate_candidate(broken, scanner, production, tmp_path)
    assert record["built"] is True
    assert record["ast_parse_status"] == "failed"
    assert record["local_checks_passed"] is False
    assert record["official_ast_status"] == "not_run"
    assert record["official_ast_execution_status"] == "not_run"
    assert record["official_ast_passed"] is None
    assert "SyntaxError" in record["local_issues"][0]


@pytest.mark.parametrize("constant", ["RUN_DOT_PRECISION", "RUN_BLOCK_SIZES"])
def test_comment_cannot_fake_applied_constants(builder, production, tmp_path, constant):
    def hide_constant(source):
        return (
            "\n".join(
                "# " + line if line.startswith(constant + " =") else line
                for line in source.splitlines()
            )
            + "\n"
        )

    changed = changed_source_builder(builder, hide_constant)
    record = sweep_configs.evaluate_candidate(changed, None, production, tmp_path)
    assert record["local_checks_passed"] is False
    assert "constant not applied" in record["local_issues"][0]


def test_readback_mismatch_cannot_pass(builder, production, tmp_path, monkeypatch):
    original_read = Path.read_text

    def changed_read(path, *args, **kwargs):
        text = original_read(path, *args, **kwargs)
        if path.name == "kernel.py" and path.parent.name.startswith("sweep_ast_"):
            return text + "\n# changed readback\n"
        return text

    def never_scan(paths):
        pytest.fail("Readback mismatch must be rejected before scanning")

    monkeypatch.setattr(Path, "read_text", changed_read)
    scanner = SimpleNamespace(run_ast_scan=never_scan, __file__=__file__)
    record = sweep_configs.evaluate_candidate(builder, scanner, production, tmp_path)
    assert record["local_checks_passed"] is True
    assert record["source_readback_verified"] is False
    assert record["scanned_source_sha256"] is None
    assert record["official_ast_checked"] is False
    assert record["official_ast_status"] == "error"
    assert record["official_ast_execution_status"] == "not_run"
    assert "readback differs" in record["official_ast_error"]


def test_real_scan_in_chinese_space_directory(builder, production, tmp_path):
    if not (OFFICIAL_SDK / "src/npu_kernelbench/evaluator/anti_hack.py").is_file():
        pytest.skip("Official SDK is not installed in this workspace")
    output_dir = tmp_path / "中文 空格 候选"
    output_dir.mkdir()
    scanner = sweep_configs.load_official_scanner(OFFICIAL_SDK)
    record = sweep_configs.evaluate_candidate(builder, scanner, production, output_dir)
    assert record["local_checks_passed"] is True
    assert record["official_ast_status"] == "passed"
    assert record["official_ast_passed"] is True
    assert record["source_readback_verified"] is True
    assert record["scanned_source_sha256"] == record["source_sha256"]


def test_main_scanner_exception_does_not_drop_batch(tmp_path, monkeypatch):
    calls = []

    def sometimes_broken(paths):
        calls.append(paths[0].read_bytes())
        if len(calls) == 1:
            raise RuntimeError("first candidate failed")
        return []

    scanner = SimpleNamespace(run_ast_scan=sometimes_broken, __file__=__file__)
    monkeypatch.setattr(sweep_configs, "load_official_scanner", lambda sdk: scanner)
    output_dir = tmp_path / "batch"
    result = sweep_configs.main(
        [
            "--output-dir",
            str(output_dir),
            "--block-m",
            "32",
            "64",
            "--block-n",
            "128",
            "--block-k",
            "32",
        ]
    )
    assert result == 0  # 第二个候选完成真实调用；第一个错误仍记录。
    report = json.loads((output_dir / "sweep_report.json").read_text(encoding="utf-8"))
    assert len(calls) == len(report["candidates"]) == 2
    assert [r["official_ast_status"] for r in report["candidates"]] == [
        "error",
        "passed",
    ]
    assert report["plan"]["official_ast_checked"] is False
    assert report["plan"]["official_ast_all_passed"] is False
    assert report["plan"]["official_ast_completed_candidates"] == 1
    assert report["plan"]["official_ast_passed_candidates"] == 1
    assert len(list(output_dir.glob("*.json"))) == 3


def test_main_scanner_load_error_is_recorded(tmp_path, capsys):
    sdk = tmp_path / "损坏 SDK"
    scanner_path = sdk / "src/npu_kernelbench/evaluator/anti_hack.py"
    scanner_path.parent.mkdir(parents=True)
    scanner_path.write_text("raise RuntimeError('broken SDK')\n", encoding="utf-8")
    output_dir = tmp_path / "load_error"
    result = sweep_configs.main(
        [
            "--output-dir",
            str(output_dir),
            "--sdk",
            str(sdk),
            "--block-m",
            "64",
            "--block-n",
            "128",
            "--block-k",
            "32",
        ]
    )
    assert result == 1
    assert "broken SDK" in capsys.readouterr().err
    report = json.loads((output_dir / "sweep_report.json").read_text(encoding="utf-8"))
    assert report["plan"]["official_ast_checked"] is False
    assert report["plan"]["official_ast_all_passed"] is False
    record = report["candidates"][0]
    assert record["local_checks_passed"] is True
    assert record["official_ast_status"] == "load_error"
    assert record["official_ast_execution_status"] == "not_run"
    assert record["official_ast_passed"] is None
    assert record["official_ast_error"] == "RuntimeError: broken SDK"
    assert record["issues"] == [
        "official AST scanner load failed: RuntimeError: broken SDK"
    ]
    assert record["local_issues"] == []
    assert record["scanner_source_path"] == str(scanner_path.resolve())
    assert (
        record["scanner_source_sha256"]
        == hashlib.sha256(scanner_path.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("with_output", [False, True])
def test_dry_run_has_no_side_effects(tmp_path, monkeypatch, capsys, with_output):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must not load builders/scanners or create temporary files")

    monkeypatch.setattr(sweep_configs, "load_build_solution", forbidden)
    monkeypatch.setattr(sweep_configs, "load_official_scanner", forbidden)
    monkeypatch.setattr(sweep_configs.tempfile, "TemporaryDirectory", forbidden)
    output_dir = tmp_path / "不存在 中文 空格" / "候选"
    args = ["--dry-run"]
    if with_output:
        args += ["--output-dir", str(output_dir)]
    assert sweep_configs.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True
    assert report["total_candidates"] == len(report["candidates"]) == 36
    assert {r["dot_precision"] for r in report["candidates"]} == {"fp32"}
    assert report["official_ast_checked"] is False
    assert report["npu_executed"] is False
    assert report["outputs_created"] is False
    assert report["experimental_precisions"] == []
    assert report["verified_submission"] is False
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "axis",
    [
        ["--precisions", "int8"],
        ["--block-m", "24"],
        ["--block-n", "8"],
        ["--block-k", "-32"],
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_invalid_cli_constants_create_nothing(
    tmp_path, monkeypatch, capsys, axis, dry_run
):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid constants must not load or execute build/scan code")

    monkeypatch.setattr(sweep_configs, "load_build_solution", forbidden)
    monkeypatch.setattr(sweep_configs, "load_official_scanner", forbidden)
    args = ["--output-dir", str(tmp_path / "invalid")] + axis
    if dry_run:
        args.append("--dry-run")
    assert sweep_configs.main(args) == 2
    assert "invalid_candidates" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_dry_run_explicit_approximate_precision_is_experimental(tmp_path, capsys):
    assert sweep_configs.main(["--dry-run", "--precisions", "bf16", "fp16"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["experimental_precisions"] == ["bf16", "fp16"]
    assert report["verified_submission"] is False
    assert report["total_candidates"] == 72
    assert not list(tmp_path.iterdir())
