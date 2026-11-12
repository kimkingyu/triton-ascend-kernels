"""Synthetic streaming tests: no accelerator, browser or returned code execution."""

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "analyze_official_profile.py"
SPEC = importlib.util.spec_from_file_location("official_profile_analysis", MODULE_PATH)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)

KERNEL_HEADERS = ["Step Id", "Device_id", "Type", *analysis.KERNEL_METRICS]
STEP_HEADERS = ["Device_id", "Step", "Computing", "Free"]
OP_HEADERS = [
    "OP Type",
    "Core Type",
    "Count",
    "Total Time(us)",
    "Min Time(us)",
    "Avg Time(us)",
    "Max Time(us)",
    "Ratio(%)",
]
API_HEADERS = [
    "Level",
    "API Name",
    "Time(us)",
    "Count",
    "Avg(us)",
    "Min(us)",
    "Max(us)",
    "Variance",
]


def table(headers, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=headers, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def profile_name(role, filename, phase=analysis.PREFIX, case="chunkstate-001"):
    return (
        phase
        + "work/topic/profile/"
        + case
        + "_"
        + role
        + "/run/ASCEND_PROFILER_OUTPUT/"
        + filename
    )


def kernel_rows():
    return [
        {
            "Step Id": str(step),
            "Device_id": "0",
            "Type": "A" if j == 0 else "B",
            "Duration(us)": "10",
            "aiv_scalar_time(us)": "8",
            "aiv_scalar_ratio": "0.8",
            "aic_mac_time(us)": "1",
        }
        for step in range(5, 15)
        for j in range(1 + step % 2)
    ]


def step_rows():
    return [
        {
            "Device_id": "0",
            "Step": str(i + 5),
            "Computing": str(1000 + i),
            "Free": str(200 + i),
        }
        for i in range(10)
    ]


def trace_line():
    return (
        json.dumps(
            {
                "workload": {"uuid": "chunkstate-001"},
                "evaluation": {
                    "performance": {
                        "latency_ms": 1.0045,
                        "reference_latency_ms": 1.0045,
                        "durations": [(1000 + i) / 1000 for i in range(10)],
                    }
                },
            }
        )
        + "\n"
    )


def members():
    result = {analysis.PREFIX + "traces.jsonl": trace_line()}
    for role in ("ref", "sol"):
        result[profile_name(role, "kernel_details.csv")] = table(
            KERNEL_HEADERS, kernel_rows()
        )
        result[profile_name(role, "step_trace_time.csv")] = table(
            STEP_HEADERS, step_rows()
        )
        result[profile_name(role, "op_statistic.csv")] = table(
            OP_HEADERS,
            [
                {
                    "OP Type": "A",
                    "Core Type": "MIX_AIC",
                    "Count": "15",
                    "Total Time(us)": "150",
                    "Min Time(us)": "10",
                    "Avg Time(us)": "10",
                    "Max Time(us)": "10",
                    "Ratio(%)": "100",
                }
            ],
        )
        result[profile_name(role, "api_statistic.csv")] = table(
            API_HEADERS,
            [
                {
                    "Level": "node",
                    "API Name": "launch",
                    "Time(us)": "20",
                    "Count": "10",
                    "Avg(us)": "2",
                    "Min(us)": "1",
                    "Max(us)": "3",
                    "Variance": "0.2",
                }
            ],
        )
    return result


def archive_bytes(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def analyze(entries):
    with zipfile.ZipFile(io.BytesIO(archive_bytes(entries))) as archive:
        return analysis.analyze_zip(archive)


def test_complete_profiles_keep_separate_metrics_and_units():
    report = analyze(members())
    assert report["performance_consistent"] is True
    sol = report["cases"]["chunkstate-001"]["sol"]
    kernels = sol["kernel_details"]
    assert kernels["kernel_count"] == 15
    assert kernels["step_count"] == 10
    assert {step["step"]: step["kernel_count"] for step in kernels["steps"]} == {
        str(step): 1 + step % 2 for step in range(5, 15)
    }
    assert kernels["types"]["A"]["kernel_count"] == 10
    assert kernels["types"]["B"]["kernel_count"] == 5
    assert kernels["metrics"]["Duration(us)"]["statistics"]["sum"] == 150
    assert kernels["metrics"]["aiv_scalar_time(us)"]["statistics"]["sum"] == 120
    assert kernels["metrics"]["aic_mac_time(us)"]["statistics"]["sum"] == 15
    ratio = kernels["metrics"]["aiv_scalar_ratio"]["statistics"]
    assert ratio["mean"] == pytest.approx(0.8)
    assert "sum" not in ratio
    assert kernels["metrics"]["Duration(us)"]["unit"] == "us"
    computing = sol["step_trace_time"]["metrics"]["Computing"]
    assert computing["unit"] is None
    assert computing["statistics"]["mean"] == 1004.5
    assert sol["performance_check"]["conversion_basis"] == "official_parser_assumed_us"
    assert sol["performance_check"]["duration_samples_match"] is True
    assert sol["op_statistic"]["units"]["Ratio(%)"] == "%"
    assert sol["api_statistic"]["rows"][0]["API Name"] == "launch"
    assert any("no explicit unit" in warning for warning in report["warnings"])
    json.dumps(report, allow_nan=False)


def test_only_selected_members_opened_even_when_trace_view_is_huge(monkeypatch):
    entries = members()
    trace_view = profile_name("sol", "trace_view.json")
    entries[trace_view] = " " * (8 * 1024 * 1024)
    entries["demo-official-001/traces.jsonl"] = "not json"
    entries[profile_name("ref", "kernel_details.csv", "demo-official-001/")] = "bad"
    entries[profile_name("sol", "unneeded.csv")] = "bad"
    entries["chunk-official-001/inputs/kernel.py"] = "raise RuntimeError()"
    payload = archive_bytes(entries)
    expected = set(members())
    opened = []
    original_open = zipfile.ZipFile.open

    def guarded_open(self, name, *args, **kwargs):
        actual = name.filename if isinstance(name, zipfile.ZipInfo) else name
        assert actual in expected, "Unexpected member read: " + actual
        opened.append(actual)
        return original_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", guarded_open)
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda *a, **k: pytest.fail("read()"))
    monkeypatch.setattr(
        zipfile.ZipFile, "extractall", lambda *a, **k: pytest.fail("extractall()")
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert analysis.analyze_zip(archive)["performance_consistent"] is True
    assert set(opened) == expected


@pytest.mark.parametrize("column", analysis.KERNEL_METRICS)
def test_missing_kernel_column_is_null_with_warning(column):
    headers = [name for name in KERNEL_HEADERS if name != column]
    report = analysis.summarize_kernels(
        headers,
        (
            {key: value for key, value in row.items() if key != column}
            for row in kernel_rows()
        ),
    )
    assert report["metrics"][column]["statistics"]["mean"] is None
    assert any("missing column " + column in item for item in report["warnings"])


@pytest.mark.parametrize(
    "bad", ["nan", "NaN", "inf", "-inf", "1e9999", "oops", "", "N/A", "-1", None, True]
)
def test_bad_numeric_value_nulls_entire_aggregate(bad):
    rows = kernel_rows()
    rows[0]["Duration(us)"] = bad
    report = analysis.summarize_kernels(KERNEL_HEADERS, iter(rows))
    stats = report["metrics"]["Duration(us)"]["statistics"]
    assert stats["sum"] is None
    assert stats["mean"] is None
    assert stats["valid_count"] == 14
    assert stats["missing_count"] == 1
    assert report["warnings"]
    json.dumps(report, allow_nan=False)


def test_aggregate_overflow_is_null_and_finite_json():
    rows = kernel_rows()[:2]
    for row in rows:
        row["Duration(us)"] = "1e308"
    result = analysis.summarize_kernels(KERNEL_HEADERS, iter(rows))
    assert result["metrics"]["Duration(us)"]["statistics"]["sum"] is None
    assert any("overflow" in item for item in result["warnings"])
    json.dumps(result, allow_nan=False)


def test_bad_step_prevents_success():
    entries = members()
    rows = step_rows()
    rows[0]["Computing"] = "nan"
    entries[profile_name("sol", "step_trace_time.csv")] = table(STEP_HEADERS, rows)
    report = analyze(entries)
    assert report["performance_consistent"] is False
    check = report["cases"]["chunkstate-001"]["sol"]["performance_check"]
    assert check["mean_matches"] is None


def test_missing_computing_column_prevents_success():
    entries = members()
    headers = [key for key in STEP_HEADERS if key != "Computing"]
    entries[profile_name("sol", "step_trace_time.csv")] = table(headers, step_rows())
    report = analyze(entries)
    assert report["performance_consistent"] is False
    assert any("missing column Computing" in item for item in report["warnings"])


@pytest.mark.parametrize("count", [0, 1, 9, 11])
def test_exactly_ten_samples_required(count):
    rows = step_rows()
    rows = (rows + [dict(rows[-1], Step="15")])[:count]
    steps = analysis.summarize_steps(STEP_HEADERS, rows)
    check = analysis.compare_performance(steps, {"reference_latency_ms": 1.0045}, "ref")
    assert check["passed"] is False
    assert any("exactly 10" in item for item in check["warnings"])


def test_multiple_devices_do_not_merge_step_counts():
    rows = kernel_rows()[:2]
    rows[1]["Device_id"] = "1"
    report = analysis.summarize_kernels(KERNEL_HEADERS, iter(rows))
    assert report["step_count"] == 2
    assert [step["kernel_count"] for step in report["steps"]] == [1, 1]


def test_duplicate_step_cannot_pass():
    rows = step_rows()
    rows[-1]["Step"] = rows[0]["Step"]
    steps = analysis.summarize_steps(STEP_HEADERS, rows)
    check = analysis.compare_performance(steps, {"reference_latency_ms": 1.0045}, "ref")
    assert check["passed"] is False
    assert "step_trace_time: duplicate device/step" in steps["warnings"]


def test_wrong_mean_reports_mismatch():
    entries = members()
    row = json.loads(trace_line())
    row["evaluation"]["performance"]["reference_latency_ms"] = 9
    entries[analysis.PREFIX + "traces.jsonl"] = json.dumps(row)
    report = analyze(entries)
    assert report["performance_consistent"] is False
    assert any("does not match" in item for item in report["warnings"])


def test_matching_mean_but_wrong_sample_order_fails_solution():
    steps = analysis.summarize_steps(STEP_HEADERS, step_rows())
    performance = json.loads(trace_line())["evaluation"]["performance"]
    performance["durations"].reverse()
    check = analysis.compare_performance(steps, performance, "sol")
    assert check["mean_matches"] is True
    assert check["duration_samples_match"] is False
    assert check["passed"] is False


@pytest.mark.parametrize("content", ["", "  \n\t\n"])
def test_empty_traces_rejected(content):
    entries = members()
    entries[analysis.PREFIX + "traces.jsonl"] = content
    with pytest.raises(ValueError, match="Empty official chunk traces"):
        analyze(entries)


def test_duplicate_trace_rejected():
    entries = members()
    entries[analysis.PREFIX + "traces.jsonl"] *= 2
    with pytest.raises(ValueError, match="Duplicate trace workload"):
        analyze(entries)


def test_nonfinite_json_constant_rejected():
    entries = members()
    entries[analysis.PREFIX + "traces.jsonl"] = trace_line().replace("1.0045", "NaN")
    with pytest.raises(ValueError, match="Nonfinite JSON constant"):
        analyze(entries)


def test_nonfinite_json_exponent_cannot_pass():
    entries = members()
    entries[analysis.PREFIX + "traces.jsonl"] = trace_line().replace("1.0045", "1e999")
    report = analyze(entries)
    assert report["performance_consistent"] is False
    json.dumps(report, allow_nan=False)


def test_missing_profile_file_is_null_with_warning():
    entries = members()
    del entries[profile_name("ref", "step_trace_time.csv")]
    report = analyze(entries)
    assert report["performance_consistent"] is False
    assert report["cases"]["chunkstate-001"]["ref"]["step_trace_time"] is None
    assert any("missing step_trace_time.csv" in item for item in report["warnings"])


def test_ambiguous_profile_rejected():
    entries = members()
    name = profile_name("sol", "kernel_details.csv")
    entries[name.replace("/run/", "/another-run/")] = entries[name]
    with pytest.raises(ValueError, match="Ambiguous profiler CSV"):
        analyze(entries)


def test_hash_verified_before_zip_open(tmp_path, monkeypatch):
    path = tmp_path / "archive.zip"
    path.write_bytes(b"not even a zip")
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **k: pytest.fail("ZIP opened"))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        analysis.analyze_archive(path, "0" * 64)


def test_hash_match_and_cli_exclusive_output(tmp_path):
    path = tmp_path / "archive.zip"
    payload = archive_bytes(members())
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert analysis.analyze_archive(path, digest.upper())["archive_sha256"] == digest
    output = tmp_path / "report.json"
    assert (
        analysis.main([str(path), "--expect-sha256", digest, "--output", str(output)])
        == 0
    )
    original = output.read_bytes()
    assert json.loads(original)["performance_consistent"] is True
    with pytest.raises(SystemExit) as error:
        analysis.main([str(path), "--output", str(output)])
    assert error.value.code == 2
    assert output.read_bytes() == original


def test_cli_empty_trace_no_output(tmp_path):
    entries = members()
    entries[analysis.PREFIX + "traces.jsonl"] = ""
    path, output = tmp_path / "empty.zip", tmp_path / "report.json"
    path.write_bytes(archive_bytes(entries))
    with pytest.raises(SystemExit) as error:
        analysis.main([str(path), "--output", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def test_cli_stdout_without_file(tmp_path, capsys):
    path = tmp_path / "archive.zip"
    path.write_bytes(archive_bytes(members()))
    assert analysis.main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["performance_consistent"] is True
    assert sorted(item.name for item in tmp_path.iterdir()) == ["archive.zip"]


def test_bad_hash_syntax_rejected(tmp_path):
    with pytest.raises(ValueError, match="64 hexadecimal"):
        analysis.analyze_archive(tmp_path / "absent.zip", "bad")
