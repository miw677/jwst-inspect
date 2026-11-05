"""Throughput reduction gates: a report contributes a row only when it carries the evidence, and the envelope amortises startup the way a booking reads it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dtlib import throughput


def write_report(directory: Path, *, views: int = 3, width: int = 1920, height: int = 1080, spp: int = 128, renderer: str = "PathTracing", status: str = "MEASURED", timing: bool = True) -> Path:
    """Write a capture report shaped like the ones the capture program produces."""
    directory.mkdir(parents=True, exist_ok=True)
    captures = []
    for index in range(views):
        capture = {
            "view": f"view_{index}",
            "buffers": {"rgb": {"path": f"view_{index}__rgb.npy", "bytes": width * height * 4}, "distance_to_camera": {"path": f"view_{index}__depth.npy", "bytes": width * height * 4}},
            "renderer": renderer,
        }
        if timing:
            capture["timing"] = {"render_s": 6.0 + index, "write_s": 0.5, "view_total_s": 7.0 + index}
        captures.append(capture)
    payload = {
        "schema": "capture_report_v2",
        "status": status,
        "views": views,
        "width": width,
        "height": height,
        "total_spp": spp,
        "annotators": ["rgb", "distance_to_camera"],
        "captures": captures,
        "elapsed_s": 120.0,
        "warmup": {"elapsed_s": 5.0},
        "memory_peak": {"peak_device_used_mib": 19000.0, "peak_delta_since_start_mib": 6500.0, "device_total_mib": 97887.0, "measured": True},
        "kit": {"startup_s": 30.0, "settings_readback": {"/rtx/rendermode": renderer}},
        "nvtx": [{"range": "stage_load", "total_s": 15.0, "count": 1}],
    }
    path = directory / "capture_report.json"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


def test_report_without_timing_is_set_aside_with_a_reason(tmp_path):
    """A report that carries no per-frame timing is named and excluded rather than counted as a zero."""
    record = throughput.read_report(write_report(tmp_path, timing=False))
    assert not record["usable"]
    assert "timing" in record["reason"]


def test_report_without_frame_size_is_set_aside(tmp_path):
    """A report missing its frame size cannot be attributed to a configuration."""
    path = tmp_path / "capture_report.json"
    path.write_text(json.dumps({"schema": "capture_report_v2", "status": "MEASURED", "captures": []}) + "\n", encoding="utf-8")
    record = throughput.read_report(path)
    assert not record["usable"]
    assert "frame size" in record["reason"]


def test_renderer_comes_from_the_startup_readback(tmp_path):
    """The lane a row is filed under is what the run read back, not what a caller asked for."""
    record = throughput.read_report(write_report(tmp_path, renderer="RaytracedLighting"))
    assert record["configuration"].renderer == "RaytracedLighting"


def test_configuration_row_carries_the_four_reported_quantities(tmp_path):
    """One row per configuration answers rate, memory, startup and sample size."""
    record = throughput.read_report(write_report(tmp_path))
    frames = throughput.frame_table([record])
    table = throughput.configuration_table([record], frames)
    row = table.iloc[0]
    assert row["valid_frames"] == 3
    assert row["frames_per_gpu_hour_steady"] == pytest.approx(3600.0 / 8.0, rel=1e-3)
    assert row["startup_overhead_s_median"] == pytest.approx(50.0)
    assert row["peak_device_used_mib_max"] == pytest.approx(19000.0)
    assert row["sample_bytes_declared_median"] == 1920 * 1080 * 8


def test_frames_of_different_sizes_do_not_share_a_configuration(tmp_path):
    """Two frame sizes are two configurations; averaging them would quote a rate no job can obtain."""
    small = throughput.read_report(write_report(tmp_path / "small", width=960, height=540))
    large = throughput.read_report(write_report(tmp_path / "large"))
    frames = throughput.frame_table([small, large])
    assert frames["configuration"].nunique() == 2


def test_envelope_amortises_startup_across_the_job(tmp_path):
    """The delivered rate rises with job size and the startup share falls, which is the argument for batching views."""
    record = throughput.read_report(write_report(tmp_path))
    table = throughput.configuration_table([record], throughput.frame_table([record]))
    envelope = throughput.job_envelope(table, frame_counts=(10, 1000))
    short, long = envelope.iloc[0], envelope.iloc[1]
    assert short["startup_share"] > long["startup_share"]
    assert long["frames_per_gpu_hour"] > short["frames_per_gpu_hour"]
    assert long["frames_per_gpu_hour"] <= table.iloc[0]["frames_per_gpu_hour_steady"]


def test_frame_table_refuses_an_empty_estate():
    """No timed frame anywhere is a failure to report, not an empty table to quote from."""
    with pytest.raises(ValueError):
        throughput.frame_table([])


def test_sample_bytes_count_the_files_on_disk_when_they_survive(tmp_path):
    """The on-disk figure adds the encoded previews and label map a consumer actually stores."""
    path = write_report(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["captures"][0]["labels_json"] = "view_0.labels.json"
    payload["captures"][0]["buffers"]["rgb"]["png"] = "view_0__rgb.png"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    (tmp_path / "view_0.labels.json").write_text("{}", encoding="utf-8")
    (tmp_path / "view_0__rgb.png").write_bytes(b"0" * 2048)
    (tmp_path / "view_0__rgb.npy").write_bytes(b"0" * 4096)
    record = throughput.read_report(path)
    assert record["frames"][0]["sample_bytes_on_disk"] == 4096 + 2048 + 2
