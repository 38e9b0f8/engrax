"""Validate placement checks and the report format on the active JAX backend."""

import json

import jax

from benchmarks.charts import latency_chart
from benchmarks.hardware_profiler import available_devices, profile


def test_discovery():
    devices = available_devices()
    assert jax.local_devices()[0] in devices
    assert len({(d.platform, d.device_kind) for d in devices}) == len(devices)


def test_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = profile([32], [4], 1, True)
    data = json.loads(report.read_text())
    assert data["output_device"] == str(jax.local_devices()[0])
    assert data["verified_outputs"] == ["retrieve_topk", "extended_gqa_attention"]
    fig = latency_chart(data)
    assert len(fig.data) == 2
    assert fig.data[0].y[0] == data["rows"][0]["retrieval_ms"]
    assert (tmp_path / "artifacts/stablehlo/attention_32_4.mlir").is_file()


def test_suite_keeps_timings_when_checkpoint_fails(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from benchmarks.charts import compare_runs
    from benchmarks.suite import run_suite

    monkeypatch.chdir(tmp_path)
    device = jax.local_devices()[0]
    bundle, reports = run_suite(
        [device], "int8", "unknown", capacities=[32], ks=[4], repeats=1
    )
    assert "pretrained" in reports[0]["errors"]
    assert "pretrained" not in reports[0]
    with ZipFile(bundle) as archive:
        assert json.loads(archive.read("summary.json"))["runs"] == reports
        assert f"{device.platform}-{device.id}/latency.html" in archive.namelist()
    assert len(compare_runs(reports, 4).data) == 1
