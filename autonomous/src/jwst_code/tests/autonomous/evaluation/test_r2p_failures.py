"""Card 3.2: failures by family, renderer and viewing angle from the scorer's per-frame table, with panels and the delivery files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from autonomous.evaluation import r2p_failures as rf

FAMILIES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")


def write_fixture(root: Path):
    """One flight, two captures, both renderers; tiny images; a per_frame.csv with the scorer's columns."""
    from PIL import Image
    flight = "fl_1"
    step_dirs = {}
    for step in (0, 100):
        d = root / "archive" / flight / "episode_1" / f"step_{step:08d}"
        d.mkdir(parents=True)
        rgb = np.full((16, 24, 3), 90, dtype=np.uint8)
        truth = np.zeros((16, 24), dtype=np.uint8)
        truth[:, :12] = 1                                   # mirror on the left half
        truth[0, :] = 255                                   # one ignored row
        Image.fromarray(rgb).save(d / "rgb_rt.png"); Image.fromarray(rgb).save(d / "rgb_pt.png")
        Image.fromarray(truth).save(d / "component_ids.png")
        step_dirs[step] = d
    evald = root / "eval"
    for step, quality in ((0, 12), (100, 6)):               # prediction covers 12 (good) or 6 (poor) of the 12 mirror columns
        for renderer in ("rt", "pt"):
            p = evald / "pred" / f"{flight}_group1" / f"{step:08d}" / f"{renderer}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            pred = np.zeros((16, 24), dtype=np.uint8)
            pred[:, :quality] = 1
            Image.fromarray(pred).save(p)
    fields = ["model_id", "checkpoint_sha256", "capture_id", "flight_id", "step", "renderer", "range_m", "seen",
              "rgb_path", "gt_path", "pred_path"] + [f"{s}_{f}" for f in FAMILIES for s in ("gt_px", "pred_px", "tp", "fp", "fn", "iou")]
    with (evald / "per_frame.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for step, quality, iou in ((0, 12, 1.0), (100, 6, 0.5)):
            for renderer in ("rt", "pt"):
                row = {"model_id": "deeplabv3plus", "checkpoint_sha256": "abc", "capture_id": f"cap_{step}", "flight_id": f"{flight}_group1",
                       "step": step, "renderer": renderer, "range_m": 40.0, "seen": "true" if step == 0 else "false",
                       "rgb_path": str(step_dirs[step] / f"rgb_{renderer}.png"), "gt_path": str(step_dirs[step] / "component_ids.png"),
                       "pred_path": f"pred/{flight}_group1/{step:08d}/{renderer}.png"}
                for f in FAMILIES:
                    row.update({f"gt_px_{f}": 0, f"pred_px_{f}": 0, f"tp_{f}": 0, f"fp_{f}": 0, f"fn_{f}": 0, f"iou_{f}": ""})
                row.update({"gt_px_mirror": 15 * 12 * 30, "pred_px_mirror": 15 * quality * 30, "tp_mirror": 15 * quality * 30, "fp_mirror": 0,
                            "fn_mirror": 15 * (12 - quality) * 30, "iou_mirror": iou, "gt_px_bus": 10, "iou_bus": 0.1})
                w.writerow(row)
    metrics = root / "flights" / flight / "metrics"
    metrics.mkdir(parents=True)
    with (metrics / "telemetry.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "dt_s", "position_x_m", "position_y_m", "position_z_m"])
        w.writeheader()
        for step in range(0, 101):
            # step 0: camera at (+x) -> azimuth 0, elevation 0; step 100: at (-y, up) -> azimuth -90, elevation +30
            x, y, z = (40.0, 0.0, 0.0) if step < 100 else (0.0, -34.64, 20.0)
            w.writerow({"step": step, "dt_s": 0.5, "position_x_m": x, "position_y_m": y, "position_z_m": z})
    return evald / "per_frame.csv", root / "flights"


def test_view_angles_and_bins_follow_group2s_edges():
    assert rf.view_angles((40.0, 0.0, 0.0)) == (0.0, 0.0)
    az, el = rf.view_angles((0.0, -34.64, 20.0))
    assert az == pytest.approx(-90.0) and el == pytest.approx(30.0, abs=0.05)
    assert rf.bin_label(0.0, rf.AZIMUTH_EDGES) == "(-45, 0]" and rf.bin_label(-90.0, rf.AZIMUTH_EDGES) == "(-135, -90]"
    assert rf.bin_label(30.0, rf.ELEVATION_EDGES) == "(20, 45]" and rf.bin_label(-180.0, rf.AZIMUTH_EDGES) == "(-180, -135]"
    assert rf.archive_flight("20261017_0958_scripted_webrtc_8904_group1") == "20261017_0958_scripted_webrtc_8904"


def test_failures_rank_by_iou_within_family_and_renderer_and_bin_the_view(tmp_path):
    per_frame, telemetry_root = write_fixture(tmp_path)
    rows, families = rf.read_per_frame(per_frame)
    assert families == list(FAMILIES) and rows[0]["pred_path"].startswith(str(tmp_path / "eval" / "pred"))
    positions = {"fl_1": rf.read_positions(telemetry_root, "fl_1")}
    table = rf.failures(rows, families, positions, min_truth_px=256)
    assert {r["family"] for r in table} == {"mirror"}, "bus has 10 truth pixels, below the floor"
    mirror_rt = [r for r in table if r["renderer"] == "rt"]
    assert [(r["rank"], r["step"], r["iou"]) for r in mirror_rt] == [(1, 100, 0.5), (2, 0, 1.0)], "the worst frame ranks first"
    worst = mirror_rt[0]
    assert worst["azimuth_bin"] == "(-135, -90]" and worst["elevation_bin"] == "(20, 45]" and worst["seen"] == "false"
    assert worst["sim_time_s"] == pytest.approx(50.0) and worst["fn"] == 15 * 6 * 30 and worst["range_m"] == 40.0
    bins = rf.by_view_bin(table)
    assert len(bins) == 4 and {b["frames"] for b in bins} == {1}
    low = [b for b in bins if b["azimuth_bin"] == "(-135, -90]" and b["renderer"] == "pt"][0]
    assert low["mean_iou"] == 0.5 and low["frames_below_0_5"] == 0 and low["seen_frames"] == 0


def test_main_writes_tables_panels_and_the_delivery_files(tmp_path):
    per_frame, telemetry_root = write_fixture(tmp_path)
    out = tmp_path / "delivery"
    assert rf.main(["--per-frame", str(per_frame), "--telemetry-root", str(telemetry_root), "--out", str(out),
                    "--worst", "1", "--panel-scale", "2", "--code-head", "feedc0d"]) == 0
    for name in ("failures.csv", "by_view_bin.csv", "worst_frames.csv", "panels.csv", "README.md", "DELIVERY.json", "MANIFEST.sha256"):
        assert (out / name).is_file(), name
    worst = list(csv.DictReader((out / "worst_frames.csv").open(newline="")))
    assert len(worst) == 2 and {w["step"] for w in worst} == {"100"}, "one worst frame per renderer for the one family"
    panels = list(csv.DictReader((out / "panels.csv").open(newline="")))
    assert len(panels) == 2 and all((out / p["panel"]).stat().st_size > 0 for p in panels)
    from PIL import Image
    image = np.asarray(Image.open(out / panels[0]["panel"]))
    assert image.shape[0] == 8 and image.shape[1] == 4 * 12 + 3 * 6, "four tiles at scale 2 with three gutters"
    inventory = json.loads((out / "DELIVERY.json").read_text())
    assert inventory["provenance"]["code_head"] == "feedc0d" and "panels/mirror/rt/01_fl_1_00000100.png" in inventory["figures"]
    assert "deeplabv3plus" in (out / "README.md").read_text()


def test_panel_colors_agree_disagree_and_ignored():
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    truth = np.array([[1, 1, 0, 255], [1, 1, 0, 0]], dtype=np.uint8)
    pred = np.array([[1, 0, 1, 1], [1, 0, 1, 0]], dtype=np.uint8)
    image = rf.panel(rgb, truth, pred, 1, scale=1)
    diff = image[:, -4:]
    assert tuple(diff[0, 0]) == (40, 170, 70) and tuple(diff[0, 1]) == (60, 90, 220)
    assert tuple(diff[0, 2]) == (210, 50, 50) and tuple(diff[0, 3]) == (110, 110, 110)
