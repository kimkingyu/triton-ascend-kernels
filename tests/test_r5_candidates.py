"""R5 候选构建、校验与数值模拟的本地契约测试；不触碰 NPU，也不改动生产 kernel。"""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

import build_r5_candidates as builder
import r5_kernel
import run_r5_candidates as runner
import simulate_r5_precision as sim

TEMPLATE_SOURCE = builder.TEMPLATE.read_text(encoding="utf-8")


def test_template_defaults_are_declared_options():
    assert r5_kernel.RUN_R5_SCALE_MODE in r5_kernel.SCALE_MODES
    assert r5_kernel.RUN_R5_X_LOAD in r5_kernel.X_LOADS
    assert len(r5_kernel.RUN_R5_BLOCK_SIZES) == 3


def test_specs_are_six_unique_tags():
    tags = [spec[0] for spec in builder.SPECS]
    assert len(tags) == len(set(tags)) == 6


@pytest.mark.parametrize("spec", builder.SPECS, ids=lambda spec: spec[0])
def test_transform_sets_requested_constants(spec):
    tag, scale_mode, x_load, blocks = spec
    changed = builder.transform_source(TEMPLATE_SOURCE, spec)
    assert 'RUN_R5_SCALE_MODE = "{}"'.format(scale_mode) in changed
    assert 'RUN_R5_X_LOAD = "{}"'.format(x_load) in changed
    assert "RUN_R5_BLOCK_SIZES = {}".format(tuple(blocks)) in changed
    for invariant in builder.REQUIRED_INVARIANTS:
        assert invariant in changed


def test_transform_rejects_unknown_spec():
    with pytest.raises(ValueError):
        builder.transform_source(
            TEMPLATE_SOURCE, ("bogus", "fp32_dot", "strided", (64, 64, 64))
        )


def test_transform_rejects_source_without_constants():
    with pytest.raises(ValueError):
        builder.transform_source("x = 1\n", builder.SPECS[0])


def test_generated_sources_are_distinct():
    hashes = {
        spec[0]: hashlib.sha256(
            builder.transform_source(TEMPLATE_SOURCE, spec).encode("utf-8")
        ).hexdigest()
        for spec in builder.SPECS
    }
    assert len(set(hashes.values())) == len(builder.SPECS)


def test_build_matches_dry_run_and_validates(tmp_path):
    dry = builder.build_candidates(tmp_path / "dry", dry_run=True)
    assert dry["state"] == "DRY_RUN_NOT_EXECUTED"
    assert not (tmp_path / "dry").exists()
    real = builder.build_candidates(tmp_path / "pkg")
    assert real["state"] == "BUILT_NOT_NPU_TESTED"
    assert real["npu_tested"] is False and real["production_kernel_modified"] is False
    for built, planned in zip(real["candidates"], dry["candidates"]):
        assert built["source_sha256"] == planned["source_sha256"]
    records = runner.validate_candidates(tmp_path / "pkg")
    assert [r["tag"] for r in records] == [spec[0] for spec in builder.SPECS]
    with pytest.raises(FileExistsError):
        builder.build_candidates(tmp_path / "pkg")


def test_validate_rejects_tampered_kernel(tmp_path):
    builder.build_candidates(tmp_path / "pkg")
    victim = tmp_path / "pkg" / builder.SPECS[0][0] / "kernel.py"
    victim.write_text(
        victim.read_text(encoding="utf-8") + "# drift\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        runner.validate_candidates(tmp_path / "pkg")


def test_validate_rejects_foreign_template(tmp_path):
    builder.build_candidates(tmp_path / "pkg")
    manifest_path = tmp_path / "pkg" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["template_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        runner.validate_candidates(tmp_path / "pkg")


def test_solution_entry_point_is_official(tmp_path):
    builder.build_candidates(tmp_path / "pkg")
    payload = json.loads(
        (tmp_path / "pkg" / builder.SPECS[0][0] / "solution.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["spec"]["entry_point"] == "kernel.py::run"
    assert [source["path"] for source in payload["sources"]] == ["kernel.py"]


def test_runner_dry_run_does_not_execute(tmp_path):
    builder.build_candidates(tmp_path / "pkg")
    report = runner.main(
        [
            "--candidates",
            str(tmp_path / "pkg"),
            "--sdk",
            str(tmp_path),
            "--topic",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert report == 0
    assert not (tmp_path / "out").exists()


def test_runner_requires_linux_for_real_execution(tmp_path, monkeypatch):
    builder.build_candidates(tmp_path / "pkg")
    monkeypatch.setattr(sys, "platform", "win32")
    parser_args = runner.argparse.Namespace(
        candidates=tmp_path / "pkg",
        sdk=tmp_path,
        topic=tmp_path,
        output_dir=tmp_path / "out",
        python=sys.executable,
        budget_seconds=60,
        dry_run=False,
    )
    with pytest.raises(ValueError):
        runner.evaluate(parser_args)
    assert not (tmp_path / "out").exists()


def _tiny_inputs():
    return sim.make_inputs(24, 4, 8, 2, 16, 8, seed=7)


def test_host_spec_accepts_valid_metadata():
    x, b, dt, dA, cu, _ = _tiny_inputs()
    spec = r5_kernel._r5_spec(x, b, dt, dA, 8, cu)
    assert spec.output_shape == (3, 4, 8, 16)


@pytest.mark.parametrize("chunk_size", [0, -8, True, 8.0])
def test_host_spec_rejects_bad_chunk_size(chunk_size):
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises((ValueError, TypeError)):
        r5_kernel._r5_spec(x, b, dt, dA, chunk_size, cu)


def test_host_spec_rejects_mismatched_dt_shape():
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises(ValueError):
        r5_kernel._r5_spec(x, b, dt[:, :, :4], dA, 8, cu)


def test_host_spec_rejects_noncontiguous_last_dim():
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises(ValueError):
        r5_kernel._r5_spec(x[:, :, ::2], b, dt, dA, 8, cu)


def test_run_rejects_cpu_device():
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises(RuntimeError):
        r5_kernel.run(b, x, dt, dA, cu, 8)


def test_run_rejects_non_packed_x():
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises(ValueError):
        r5_kernel.run(b, x[0], dt, dA, cu, 8)


@pytest.mark.parametrize(
    "blocks", [(64, 128), (64, 128, 24), (64, 128, 8), (64, 128, -64)]
)
def test_wrapper_rejects_invalid_blocks(blocks):
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises(ValueError):
        r5_kernel.r5_chunk_state_fwd(b, x, dt, dA, cu, 8, block_sizes=blocks)


@pytest.mark.parametrize("mode", ["fp64_dot", ""])
def test_wrapper_rejects_unknown_scale_mode(mode):
    x, b, dt, dA, cu, _ = _tiny_inputs()
    with pytest.raises(ValueError):
        r5_kernel.r5_chunk_state_fwd(b, x, dt, dA, cu, 8, scale_mode=mode)


def test_simulated_fp32_mode_matches_golden():
    x, b, dt, dA, cu, _ = _tiny_inputs()
    ref = sim.golden(x, b, dt, dA, cu, 8)
    got = sim.emulate(x, b, dt, dA, cu, 8, "fp32_dot", 8)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "mode,bound", [("bf16_single", 2e-2), ("bf16_split2", 5e-5), ("bf16_split3", 5e-6)]
)
def test_simulated_split_modes_tighten_error(mode, bound):
    x, b, dt, dA, cu, _ = _tiny_inputs()
    ref = sim.golden(x, b, dt, dA, cu, 8)
    got = sim.emulate(x, b, dt, dA, cu, 8, mode, 8)
    assert torch.isfinite(got).all()
    assert float((got - ref).abs().max()) < bound


def test_simulation_report_is_within_official_tolerance():
    report = sim.evaluate(block_k=64)
    assert report["atol"] == 0.05 and report["rtol"] == 0.05
    for case in report["cases"]:
        for mode, stats in case["modes"].items():
            assert stats["finite"], (case["case"], mode)
            assert stats["within_official_tolerance"], (case["case"], mode)
        assert case["modes"]["bf16_split2"]["normalized_max_abs_err"] < 1e-4
        assert (
            case["modes"]["bf16_split3"]["normalized_max_abs_err"]
            <= case["modes"]["bf16_split2"]["normalized_max_abs_err"]
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("scale_mode", "fp32_dot"),
        ("x_load", "trans"),
        ("block_sizes", [32, 64, 32]),
    ],
)
def test_validate_rejects_changed_candidate_metadata(tmp_path, key, value):
    builder.build_candidates(tmp_path / "pkg")
    path = tmp_path / "pkg" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["candidates"][2][key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        runner.validate_candidates(tmp_path / "pkg")


def test_package_results_uses_r5_archive_name(tmp_path, monkeypatch):
    archive = tmp_path / "r4-evidence.zip"
    archive.write_bytes(b"r5-result")
    monkeypatch.setattr(
        runner,
        "package_results",
        lambda output: {"path": str(archive), "sha256": "old"},
    )
    result = runner.package_r5_results(tmp_path)
    assert result["path"].endswith("r5-evidence.zip")
    assert not archive.exists()
    assert result["sha256"] == hashlib.sha256(b"r5-result").hexdigest()


def test_regression_report_checks_actual_r5_configuration(tmp_path):
    entry = {
        "scale_mode": "bf16_split2",
        "x_load": "strided",
        "block_sizes": [64, 128, 64],
        "source_sha256": "a" * 64,
    }
    report = {
        "state": "PASSED",
        "issues": [],
        "source_sha256": entry["source_sha256"],
        "suite_version": "r5-boundaries-v1",
        "expected_case_names": sorted(runner.EXPECTED_REGRESSIONS),
        "cases": [
            {"name": name, "passed": True}
            for name in sorted(runner.EXPECTED_REGRESSIONS)
        ],
        "constants": {
            "RUN_R5_SCALE_MODE": "bf16_split2",
            "RUN_R5_X_LOAD": "strided",
            "RUN_R5_BLOCK_SIZES": [64, 128, 64],
        },
    }
    path = tmp_path / "regression.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert runner.regression_check(path, entry, {"returncode": 0})["passed"]
    report["constants"]["RUN_R5_SCALE_MODE"] = "fp32_dot"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert not runner.regression_check(path, entry, {"returncode": 0})["passed"]


def test_production_kernel_matches_adopted_verified_source():
    production = Path(r5_kernel.__file__).resolve().parent / "kernel.py"
    assert (
        hashlib.sha256(production.read_bytes()).hexdigest()
        == "b9f61576d8a31e17a8753ab129272c580cd01623394ec237903f1b88efa8caf6"
    )


def test_r5_regressions_accepts_candidate_constants(tmp_path):
    import run_r5_regressions

    builder.build_candidates(tmp_path / "pkg")
    solution = tmp_path / "pkg" / "r5_split2_k64" / "solution.json"
    source, digest, constants = run_r5_regressions.read_source(solution)
    assert constants["RUN_R5_SCALE_MODE"] == "bf16_split2"
    assert constants["RUN_R5_X_LOAD"] == "strided"
    assert constants["RUN_R5_BLOCK_SIZES"] == (64, 128, 64)
    assert digest == hashlib.sha256(source.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("blocks", [(8, 8, 8), (64, 64, 24), (0, 64, 32)])
def test_r5_regressions_rejects_invalid_block_constants(tmp_path, blocks):
    import run_r5_regressions

    content = (
        'RUN_R5_SCALE_MODE = "bf16_split2"\n'
        'RUN_R5_X_LOAD = "strided"\n'
        "RUN_R5_BLOCK_SIZES = {}\n".format(blocks)
    )
    payload = {
        "spec": {"entry_point": "kernel.py::run"},
        "sources": [{"path": "kernel.py", "content": content}],
    }
    path = tmp_path / "invalid_blocks.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="RUN_R5_BLOCK_SIZES"):
        run_r5_regressions.read_source(path)


def test_r5_regressions_rejects_wrong_hash(tmp_path):
    import run_r5_regressions

    builder.build_candidates(tmp_path / "pkg")
    solution = tmp_path / "pkg" / "r5_split2_k64" / "solution.json"
    with pytest.raises(ValueError):
        run_r5_regressions.read_source(solution, "0" * 64)


def test_r5_regressions_rejects_r4_style_source(tmp_path):
    import run_r5_regressions

    payload = {
        "spec": {"entry_point": "kernel.py::run"},
        "sources": [
            {
                "path": "kernel.py",
                "content": 'RUN_DOT_PRECISION = "fp32"\nRUN_BLOCK_SIZES = (64, 128, 32)\n',
            }
        ],
    }
    path = tmp_path / "r4.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        run_r5_regressions.read_source(path)


def test_r5_regressions_keeps_r4_suite_contract():
    import run_r4_regressions
    import run_r5_regressions

    assert run_r5_regressions.base is run_r4_regressions
    assert run_r4_regressions.ATOL == 0.05 and run_r4_regressions.RTOL == 0.05
    assert len(run_r4_regressions.case_specs()) == 12


def test_regression_adapter_forwards_actual_r5_preallocated_call():
    from types import SimpleNamespace
    import run_r5_regressions

    calls = []
    candidate = SimpleNamespace(
        run=lambda **kw: kw,
        r5_chunk_state_fwd=lambda *args, **kw: calls.append((args, kw)),
        RUN_R5_SCALE_MODE="bf16_split3",
        RUN_R5_X_LOAD="trans",
        RUN_R5_BLOCK_SIZES=(64, 64, 256),
    )
    adapted = run_r5_regressions.regression_adapter(candidate)
    output = object()
    adapted.chunk_state_fwd(
        "x",
        "B",
        "dt",
        "da",
        256,
        "cu",
        states=output,
        semantics="competition",
        dot_precision=adapted.RUN_DOT_PRECISION,
        block_sizes=adapted.RUN_BLOCK_SIZES,
    )
    assert calls == [
        (
            ("B", "x", "dt", "da", "cu", 256),
            {
                "states": output,
                "scale_mode": "bf16_split3",
                "x_load": "trans",
                "block_sizes": (64, 64, 256),
            },
        )
    ]
    assert adapted.run is candidate.run
