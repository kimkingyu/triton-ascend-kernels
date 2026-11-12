"""CPU-only synthetic evidence tests; no test launches NPU, pip, or official eval."""

import copy
import importlib.util
import json
from pathlib import Path
import stat
from types import SimpleNamespace
import zipfile

import pytest

import run_kernelbench as runner
import verify_official_return as verifier

ROOT = Path(__file__).resolve().parents[6]
DRIVER_PATH = ROOT / ".narrafork/artifacts/cloud_official_eval_driver.py"
spec = importlib.util.spec_from_file_location(
    "cloud_official_eval_driver_tests", DRIVER_PATH
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def fingerprints():
    return {
        name: {
            "version": "1.0",
            "module_version": "1.0",
            "module_file": f"/system/{name}/__init__.py",
            "module_sha256": "a" * 64,
            "record_sha256": "b" * 64,
        }
        for name in verifier.PROTECTED
    }


def environment():
    libs = fingerprints()
    probe = {
        "npu_available": True,
        "device_name": "Ascend910B4",
        "npu_smi": {
            "returncode": 0,
            "stdout": "Synthetic npu-smi test fixture, NOT a real measurement",
        },
        "libraries": libs,
        "cann_environment": {"ASCEND_HOME_PATH": "/synthetic/cann"},
    }
    integrity = {
        "before": libs,
        "venv_before": copy.deepcopy(libs),
        "after": copy.deepcopy(libs),
        "unchanged": True,
    }
    return probe, integrity


def passed_trace(uuid, definition, solution):
    return {
        "definition": definition,
        "solution": solution,
        "workload": {"uuid": uuid},
        "evaluation": {
            "status": "PASSED",
            "correctness": {
                "max_relative_error": 0.0,
                "max_absolute_error": 0.0,
                "has_nan": False,
                "has_inf": False,
            },
            "performance": {
                "latency_ms": 1.0,
                "reference_latency_ms": 2.0,
                "speedup_factor": 2.0,
                "durations": [1.0, 1.0],
            },
        },
    }


def encode(value):
    return json.dumps(value).encode()


@pytest.fixture
def return_files():
    probe, integrity = environment()
    files = {
        "env_probe.json": encode(probe),
        "library_integrity.json": encode(integrity),
        "pip_install.log": b"Synthetic CPU fixture; no installation happened\n",
    }
    with zipfile.ZipFile(verifier.DEFAULT_BUNDLE) as bundle:
        files["manifest.json"] = bundle.read("manifest.json")
        for phase in verifier.PHASES:
            prefix = phase + "/"
            demo = phase == verifier.PHASES[0]
            topic = (
                "evaluator/npu-kernelbench/tests/samples/matmul_triton"
                if demo
                else "topic"
            )
            solution_path = (
                topic + "/solution.json" if demo else "candidate/solution.json"
            )
            definition = json.loads(bundle.read(topic + "/definition.json"))
            solution = json.loads(bundle.read(solution_path))
            workloads = [
                json.loads(line)
                for line in bundle.read(topic + "/workload.jsonl").decode().splitlines()
                if line.strip()
            ]
            uuids = [row["uuid"] for row in (workloads[:2] if demo else workloads)]
            for filename, source in (
                ("definition.json", topic + "/definition.json"),
                ("workload.jsonl", topic + "/workload.jsonl"),
                ("solution.json", solution_path),
            ):
                files[prefix + "inputs/" + filename] = bundle.read(source)
            files[prefix + "inputs/kernel.py"] = solution["sources"][0][
                "content"
            ].encode()
            files[prefix + "traces.jsonl"] = b"\n".join(
                encode(passed_trace(uuid, definition["name"], solution["name"]))
                for uuid in uuids
            )
            for name in ("official.log", "stdout.log", "stderr.log", "report.html"):
                files[prefix + name] = b"Synthetic CPU fixture only"
            files[prefix + "config.json"] = encode(runner.DEFAULT_CONFIG)
            files[
                prefix + "profile/device_0/PROF_000/summary/op_summary.csv"
            ] = b"name,time\nsynthetic,1\n"
            sdk_prefix = "evaluator/npu-kernelbench/"
            run = {
                "state": "PASSED",
                "official_cli_started": True,
                "official_cli_attempted": True,
                "cli_returncode": 0,
                "issues": [],
                "environment": {
                    "packages": {name: "1.0" for name in verifier.PROTECTED}
                },
                "plan": {
                    "expected_uuids": uuids,
                    "definition": definition["name"],
                    "solution": solution["name"],
                    "demo": demo,
                    "launcher": "python",
                    "source_sha256": verifier.digest(
                        files[prefix + "inputs/kernel.py"]
                    ),
                    "input_sha256": {
                        name: verifier.digest(files[prefix + "inputs/" + name])
                        for name in (
                            "definition.json",
                            "workload.jsonl",
                            "solution.json",
                        )
                    },
                    "config": runner.DEFAULT_CONFIG,
                },
                "provenance": {
                    "sdk_sha256": {
                        name[len(sdk_prefix) :]: verifier.digest(bundle.read(name))
                        for name in bundle.namelist()
                        if name.startswith(sdk_prefix + "src/npu_kernelbench/")
                        and name.endswith(".py")
                    },
                    "pyproject_sha256": verifier.digest(
                        bundle.read(sdk_prefix + "pyproject.toml")
                    ),
                },
            }
            files[prefix + "run.json"] = encode(run)
    return files


def make_archive(tmp_path, files, *, update_run_hashes=True):
    files = dict(files)
    if update_run_hashes:
        for phase in verifier.PHASES:
            prefix = phase + "/"
            if prefix + "run.json" not in files:
                continue
            run = json.loads(files[prefix + "run.json"])
            run["artifact_sha256"] = {
                name[len(prefix) :]: verifier.digest(content)
                for name, content in files.items()
                if name.startswith(prefix) and name != prefix + "run.json"
            }
            files[prefix + "run.json"] = encode(run)
    files["sha256-manifest.json"] = encode(
        {
            "files_sha256": {
                name: verifier.digest(content) for name, content in files.items()
            }
        }
    )
    path = tmp_path / "return.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def test_nested_worker_profiler_inventory(return_files, tmp_path):
    for phase in verifier.PHASES:
        prefix = phase + "/"
        old = prefix + "profile/device_0/PROF_000/summary/op_summary.csv"
        new = prefix + "work/problem/profile/case_sol/summary/op_summary.csv"
        return_files[new] = return_files.pop(old)
        run = json.loads(return_files[prefix + "run.json"])
        run["profiler_csv_files"] = []
        return_files[prefix + "run.json"] = encode(run)
    report = verifier.verify_return(make_archive(tmp_path, return_files))
    assert report["passed"], report["issues"]
    assert len(report["profiler_csv_files"]) == 2
    assert all(
        "/work/problem/profile/" in name for name in report["profiler_csv_files"]
    )
    assert all(
        len(stage["profiler_csv_files"]) == 1 for stage in report["stages"].values()
    )


def test_valid_synthetic_return(return_files, tmp_path):
    report = verifier.verify_return(make_archive(tmp_path, return_files))
    assert report["passed"], report["issues"]
    assert len(report["profiler_csv_files"]) == 2
    assert "not independent hardware attestation" in report["evidence_note"]
    assert all(
        len(stage["trace_validation"]["cases"]) == 2
        for stage in report["stages"].values()
    )


@pytest.mark.parametrize(
    "name",
    [
        "run.json",
        "traces.jsonl",
        "inputs/kernel.py",
        "report.html",
        "official.log",
        "config.json",
    ],
)
def test_missing_artifact_never_passes(return_files, tmp_path, name):
    del return_files[verifier.PHASES[1] + "/" + name]
    assert not verifier.verify_return(make_archive(tmp_path, return_files))["passed"]


@pytest.mark.parametrize(
    "mutation", ["failed", "empty", "duplicate", "nan", "identity", "missing-case"]
)
def test_invalid_traces_never_pass(return_files, tmp_path, mutation):
    key = verifier.PHASES[1] + "/traces.jsonl"
    rows = [json.loads(line) for line in return_files[key].splitlines()]
    if mutation == "failed":
        rows[0]["evaluation"]["status"] = "FAILED"
    elif mutation == "empty":
        rows = []
    elif mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "nan":
        rows[0]["evaluation"]["performance"]["latency_ms"] = float("nan")
    elif mutation == "identity":
        rows[0]["definition"] = "different-topic"
    elif mutation == "missing-case":
        rows.pop()
    return_files[key] = b"\n".join(encode(row) for row in rows)
    report = verifier.verify_return(make_archive(tmp_path, return_files))
    assert not report["passed"]
    assert not report["stages"][verifier.PHASES[1]]["trace_validation"]["passed"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("state", "FAILED"),
        ("official_cli_started", False),
        ("official_cli_attempted", False),
        ("cli_returncode", 1),
        ("cli_returncode", False),
        ("issues", ["Error"]),
    ],
)
def test_failed_run_never_passes(return_files, tmp_path, field, value):
    key = verifier.PHASES[1] + "/run.json"
    run = json.loads(return_files[key])
    run[field] = value
    return_files[key] = encode(run)
    assert not verifier.verify_return(make_archive(tmp_path, return_files))["passed"]


@pytest.mark.parametrize(
    "mutation", ["npu", "device", "smi", "version", "path", "record", "missing", "flag"]
)
def test_bad_environment(mutation):
    probe, integrity = environment()
    if mutation == "npu":
        probe["npu_available"] = False
    elif mutation == "device":
        probe["device_name"] = "CPU"
    elif mutation == "smi":
        probe["npu_smi"]["returncode"] = 1
    elif mutation == "version":
        integrity["after"]["torch"]["version"] = "2.99"
    elif mutation == "path":
        integrity["after"]["torch"]["module_file"] = "/venv/torch.py"
    elif mutation == "record":
        integrity["after"]["torch"]["record_sha256"] = "c" * 64
    elif mutation == "missing":
        del integrity["after"]["torch"]
    else:
        integrity["unchanged"] = False
    assert verifier.validate_environment(probe, integrity)


def test_changed_kernel_and_runtime_rejected(return_files, tmp_path):
    prefix = verifier.PHASES[1] + "/"
    return_files[prefix + "inputs/kernel.py"] += b"\n# modified\n"
    run = json.loads(return_files[prefix + "run.json"])
    run["environment"]["packages"]["torch"] = "99.0"
    return_files[prefix + "run.json"] = encode(run)
    report = verifier.verify_return(make_archive(tmp_path, return_files))
    assert not report["passed"]
    assert any("production kernel.py" in issue for issue in report["issues"])
    assert any("runtime protected version" in issue for issue in report["issues"])


def test_external_hash_rejected(return_files, tmp_path):
    report = verifier.verify_return(
        make_archive(tmp_path, return_files), expected_sha256="0" * 64
    )
    assert not report["passed"]
    assert "archive SHA-256 mismatch" in report["issues"][0]


def test_manifest_corruption_rejected(return_files, tmp_path):
    archive = make_archive(tmp_path, return_files)
    with zipfile.ZipFile(archive) as stream:
        files = {name: stream.read(name) for name in stream.namelist()}
    files["pip_install.log"] = b"Tampered after hashing"
    with zipfile.ZipFile(archive, "w") as stream:
        for name, content in files.items():
            stream.writestr(name, content)
    assert not verifier.verify_return(archive)["passed"]


@pytest.mark.parametrize(
    "name",
    [
        "../escape.py",
        "/absolute.py",
        "C:/escape.py",
        "a\\escape.py",
        "a/../../escape.py",
        "candidate/./kernel.py",
        "candidate//kernel.py",
        "./candidate/kernel.py",
        ".",
    ],
)
def test_unsafe_zip_paths(tmp_path, name):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as output:
        info = zipfile.ZipInfo("placeholder")
        info.filename = name  # retain raw backslashes even when creating ZIP on Windows
        output.writestr(info, b"bad")
    with zipfile.ZipFile(archive) as stream:
        with pytest.raises(ValueError):
            driver.checked_members(stream)
        with pytest.raises(ValueError):
            verifier.safe_inventory(stream)


def test_zip_symlink_rejected(tmp_path):
    archive = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("candidate/link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr(info, "../../outside")
    with zipfile.ZipFile(archive) as stream:
        with pytest.raises(ValueError, match="symlink"):
            driver.checked_members(stream)
        with pytest.raises(ValueError):
            verifier.safe_inventory(stream)


def test_duplicate_zip_rejected(tmp_path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("a", b"one")
        with pytest.warns(UserWarning):
            output.writestr("a", b"two")
    with zipfile.ZipFile(archive) as stream:
        with pytest.raises(ValueError):
            driver.checked_members(stream)
        with pytest.raises(ValueError):
            verifier.safe_inventory(stream)


def test_real_bundle_verified_and_extracted(tmp_path):
    actual = driver.extract_bundle(
        verifier.DEFAULT_BUNDLE, tmp_path, driver.sha256(verifier.DEFAULT_BUNDLE)
    )
    assert actual == driver.sha256(verifier.DEFAULT_BUNDLE)
    assert driver.sha256(tmp_path / "candidate/kernel.py") == driver.SOURCE_SHA256


def test_bundle_hash_mismatch_before_extraction(tmp_path):
    with pytest.raises(ValueError, match="Bundle SHA-256 mismatch"):
        driver.extract_bundle(verifier.DEFAULT_BUNDLE, tmp_path, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_bundle_member_tamper_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(verifier.DEFAULT_BUNDLE) as source, zipfile.ZipFile(
        archive, "w"
    ) as output:
        for name in source.namelist():
            output.writestr(
                name, b"tamper" if name == "candidate/kernel.py" else source.read(name)
            )
    with pytest.raises(ValueError, match="member SHA-256 mismatch"):
        driver.extract_bundle(archive, tmp_path / "extract")
    assert not (tmp_path / "extract").exists()


def test_failure_probe_still_returns_archive(tmp_path, monkeypatch, capsys):
    probe, _ = environment()
    probe["npu_available"] = False
    probe["errors"] = ["synthetic NPU unavailable"]
    monkeypatch.setattr(driver, "probe_environment", lambda: probe)
    workspace = tmp_path / "workspace"
    result = driver.main(
        ["--bundle", str(tmp_path / "absent.zip"), "--workspace", str(workspace)]
    )
    assert result == 1
    summary = json.loads(capsys.readouterr().out)
    assert "No usable NPU" in summary["issues"][0]
    assert (workspace / "official-eval-return.zip").is_file()
    assert summary["return_sha256"] == driver.sha256(
        workspace / "official-eval-return.zip"
    )
    assert all(phase["state"] == "NOT_RUN" for phase in summary["phases"].values())
    assert not verifier.verify_return(workspace / "official-eval-return.zip")["passed"]


def test_workspace_never_overwritten(tmp_path):
    workspace = tmp_path / "already-exists"
    workspace.mkdir()
    marker = workspace / "keep"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        driver.main(
            ["--bundle", str(tmp_path / "absent.zip"), "--workspace", str(workspace)]
        )
    assert marker.read_text() == "keep"


def test_package_keeps_profile_inputs_and_discards_binaries(tmp_path):
    phase = tmp_path / driver.PHASES[0]
    for name in (
        "inputs/extra.txt",
        "profile/a/b/summary.csv",
        "work/build.so",
        "work/helper.py",
        "work/helper.log",
    ):
        path = phase / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    summary = driver.package_return(tmp_path, {"state": "FAILED"})
    with zipfile.ZipFile(summary["return_zip"]) as archive:
        names = set(archive.namelist())
        hashes = json.loads(archive.read("sha256-manifest.json"))["files_sha256"]
        assert set(hashes) == names - {"sha256-manifest.json"}
        assert all(
            verifier.digest(archive.read(name)) == value
            for name, value in hashes.items()
        )
        assert driver.PHASES[0] + "/work/build.so" not in names
        assert driver.PHASES[0] + "/profile/a/b/summary.csv" in names
        assert driver.PHASES[0] + "/inputs/extra.txt" in names
        assert driver.PHASES[0] + "/work/helper.py" in names


def test_library_identity_requires_all_protected_packages():
    original = fingerprints()
    assert driver.libraries_unchanged(original, copy.deepcopy(original))
    changed = copy.deepcopy(original)
    changed["torch"]["module_file"] = "/different/torch.py"
    assert not driver.libraries_unchanged(original, changed)
    assert not driver.libraries_unchanged({}, {})


def test_install_uses_constraints_and_allows_transitive_dependencies(
    tmp_path, monkeypatch
):
    before, _ = environment()
    calls = []
    monkeypatch.setattr(
        driver,
        "run_logged",
        lambda command, *args, **kwargs: calls.append((command, kwargs)),
    )
    monkeypatch.setattr(driver, "subprocess_probe", lambda *args: copy.deepcopy(before))
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout='["pydantic>=2.12.5"]'),
    )
    python = driver.install_environment(tmp_path, before)
    assert python == tmp_path / "venv/bin/python"
    constraints = (tmp_path / "constraints.txt").read_text()
    assert all(name + "==1.0" in constraints for name in verifier.PROTECTED)
    installation = [command for command, _ in calls if "pip" in command]
    assert len(installation) == 2
    assert "--no-deps" not in installation[0]  # pydantic_core must be resolvable
    assert "--no-deps" in installation[1]
    assert all(
        "--constraint" in command and driver.INDEX in command
        for command in installation
    )
    assert json.loads((tmp_path / "library_integrity.json").read_text())["unchanged"]


def test_install_failure_still_records_integrity(tmp_path, monkeypatch):
    before, _ = environment()

    def fail_install(command, *args, **kwargs):
        if "pip" in command:
            raise RuntimeError("synthetic installation failed")

    monkeypatch.setattr(driver, "run_logged", fail_install)
    monkeypatch.setattr(driver, "subprocess_probe", lambda *args: copy.deepcopy(before))
    monkeypatch.setattr(
        driver.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout='["pydantic>=2.12.5"]'),
    )
    with pytest.raises(RuntimeError, match="synthetic installation failed"):
        driver.install_environment(tmp_path, before)
    assert json.loads((tmp_path / "library_integrity.json").read_text())["unchanged"]


def test_missing_profiler_csv_listed_in_run_is_rejected(return_files, tmp_path):
    phase = verifier.PHASES[1]
    prefix = phase + "/"
    key = prefix + "profile/device_0/PROF_000/summary/op_summary.csv"
    path = make_archive(tmp_path, return_files)
    with zipfile.ZipFile(path) as archive:
        files = {
            name: archive.read(name)
            for name in archive.namelist()
            if name != "sha256-manifest.json"
        }
    del files[key]
    report = verifier.verify_return(
        make_archive(tmp_path, files, update_run_hashes=False)
    )
    assert not report["passed"]
    assert any("Missing retained artifact" in issue for issue in report["issues"])


def test_run_phase_launch_failure_is_failed_not_not_run(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic runner launch failure")

    monkeypatch.setattr(driver, "run_logged", fail)
    result = driver.run_phase(tmp_path, tmp_path / "python", True)
    assert result["state"] == "FAILED"
    assert "synthetic runner launch failure" in result["driver_error"]


def test_corrupt_zip_honestly_fails(tmp_path):
    path = tmp_path / "broken.zip"
    path.write_bytes(b"not a ZIP archive")
    result = verifier.verify_return(path)
    assert not result["passed"]
    assert any("BadZipFile" in issue for issue in result["issues"])


def test_nul_zip_member_rejected():
    info = zipfile.ZipInfo("candidate/kernel.py")
    info.orig_filename = "candidate/kernel.py" + chr(0) + "hidden"
    archive = SimpleNamespace(infolist=lambda: [info])
    with pytest.raises(ValueError):
        driver.checked_members(archive)
    with pytest.raises(ValueError):
        verifier.safe_inventory(archive)


def test_missing_dependencies_use_minimum_versions(monkeypatch):
    def version(name):
        if name == "rich":
            raise driver.importlib.metadata.PackageNotFoundError(name)
        return "1.0" if name == "pydantic" else driver.REQUIRED[name]

    monkeypatch.setattr(driver.importlib.metadata, "version", version)
    assert driver.missing_requirements() == ["pydantic>=2.12.5", "rich>=13.0"]
