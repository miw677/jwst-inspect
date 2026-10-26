"""Raster vs RTX vs live RT/PT comparison on tiny synthetic images: per-class pairs, foreground levels and the CSV,
JSON and composites it writes for frames present in both a Raster output and an RTX run, frames it skips with their
reason, and the guard against a light-subset Raster."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from PIL import Image

from G2_benchmark.capture.source_index import archive_files
from G2_benchmark.raster import compare_renders as compare
from G2_benchmark.raster import rtx_calibration as rtx
from G2_benchmark.raster.families import FAMILY_IDS
from G2_benchmark.raster.render_flight import INDEX_NAME, REPORT_NAME


WIDTH, HEIGHT = 16, 8
SUNSHIELD, BUS = FAMILY_IDS["sunshield"], FAMILY_IDS["bus"]
# Original records name the retired raw tree of whichever account captured them.
OLD_RAW = "/data/scratch/<user>/group2_model/datasets/raw/"
LEVELS = {"raster": 100, "rtx_all": 110, "live_rt": 120, "live_pt": 90}


# ========================================================================================================
# STATISTICS ON SYNTHETIC ARRAYS
# ========================================================================================================
def _labels():
    """Left quarter background, then sunshield, then bus; the last column is ignored (255)."""
    labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    labels[:, 4:10] = SUNSHIELD
    labels[:, 10:] = BUS
    labels[:, -1] = 255
    return labels


def _image(level, *, clip_bus=False):
    image = np.full((HEIGHT, WIDTH, 3), level, dtype=np.uint8)
    if clip_bus:
        image[:, 10:13, 0] = 255
        image[:, 13:15] = 0
    return image


def test_class_comparison_reports_means_and_differences_per_family_and_foreground():
    labels = _labels()
    a, b = _image(100), _image(110)
    a[:, 4:10] = (90, 100, 110)
    result = compare.class_comparison(a, b, labels)
    assert set(result) == {"background", "sunshield", "bus", compare.FOREGROUND}
    assert result["background"] == {"pixels": 32, "mean_a": 100.0, "mean_b": 110.0, "mean_signed_diff": -10.0,
                                     "mean_abs_diff": 10.0}
    assert result["sunshield"]["mean_a"] == 100.0 and result["sunshield"]["mean_abs_diff"] == pytest.approx(
        (20 + 10 + 0) / 3)
    assert result[compare.FOREGROUND]["pixels"] == 6 * HEIGHT + 5 * HEIGHT
    assert result["bus"]["pixels"] == 5 * HEIGHT


def test_foreground_levels_count_clipped_and_black_pixels_inside_the_gt_foreground():
    levels = compare.foreground_levels(_image(100, clip_bus=True), _labels())
    assert levels["pixels"] == 11 * HEIGHT
    assert levels["clipped_fraction"] == pytest.approx(3 / 11) and levels["black_fraction"] == pytest.approx(2 / 11)
    empty = compare.foreground_levels(_image(0), np.zeros((HEIGHT, WIDTH), dtype=np.uint8))
    assert empty == {"pixels": 0, "clipped_fraction": None, "black_fraction": None}
    with pytest.raises(ValueError, match="sizes differ"):
        compare.compare_frame({name: _image(level) for name, level in LEVELS.items()}, _labels()[:, :4])


# ========================================================================================================
# THE WHOLE COMPARISON ON DISK
# ========================================================================================================
def _frame(frame_id, flight="scripted_seed1001_L0", episode="episode_1"):
    step = 100 * frame_id
    pair = f"{OLD_RAW}{flight}/captures/mode_0/pair_{frame_id:032x}"
    return {"frame_id": frame_id, "source_flight_id": flight, "episode_key": episode, "control_step": step,
            "image_storage": {"archive_selected": True, "save_interval_steps": 100,
                              "archive_record": f"{OLD_RAW}{flight}/captures/cadence_100/{episode}/"
                                                f"step_{step:08d}/frame.json"},
            "realtime_rgb": f"{pair}/rgb_rt.png", "pathtraced_rgb": f"{pair}/rgb_pt.png",
            "component_gt": f"{pair}/component_ids.png"}


def _save(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@pytest.fixture
def compare_inputs(tmp_path, monkeypatch):
    """A source with frames 5, 24, 38; Raster frames 5, 24, 52; an RTX run with 5 (finished), 24 (only 'all'), 38."""
    captures = tmp_path / "captures"
    source = captures / "sources" / "capture_cmp"
    rows = []
    for frame_id in (5, 24, 38):
        frame = _frame(frame_id)
        live = archive_files(frame, captures / "raw")
        _save(live["rt_rgb"], np.concatenate([_image(LEVELS["live_rt"]), np.full((HEIGHT, WIDTH, 1), 255,
                                                                                   dtype=np.uint8)], axis=-1))
        _save(live["pt_rgb"], _image(LEVELS["live_pt"]))
        gt = source / "source_frames" / f"{frame_id:06d}" / "component_ids.png"
        _save(gt, _labels())
        rows.append({"frame": frame, "source_component_gt": gt.relative_to(source).as_posix()})
    monkeypatch.setattr(compare, "load_source", lambda source_dir, verify=True: ({"capture_run_id": "capture_cmp"},
                                                                                 rows))

    raster = tmp_path / "raster" / "capture_cmp" / "g3_raster_v1_1_0"
    index = []
    for frame_id in (5, 24, 52):
        name = f"frame_{frame_id:06d}"
        _save(raster / name / "rgb_raster.png", _image(LEVELS["raster"], clip_bus=frame_id == 24))
        index.append({"frame_id": frame_id, "files": {"rgb": f"{name}/rgb_raster.png"}})
    (raster / INDEX_NAME).write_text("".join(json.dumps(row) + "\n" for row in index), encoding="utf-8")
    (raster / REPORT_NAME).write_text(json.dumps({"status": "complete", "source": {"dir": str(source)},
                                                  "calibration": {"file": "cal.json", "source": "unit test"}}))

    run = tmp_path / "rtx_calibration" / "run_cmp"
    (run / "frames").mkdir(parents=True)
    (run / "settings.json").write_text(json.dumps({"schema": rtx.SCHEMA, "scene": {
        "source_scene": str(source / "source_scene.usdc"), "source_scene_sha256": "scene"}}))
    (run / "light_toggle.json").write_text(json.dumps({"effective": True}))
    for frame_id, finished in ((5, True), (24, False), (38, True)):
        directory = run / "frames" / f"{frame_id:06d}"
        _save(directory / "all__ldr.png", np.concatenate([_image(LEVELS["rtx_all"]), np.full(
            (HEIGHT, WIDTH, 1), 255, dtype=np.uint8)], axis=-1))
        if finished:
            (directory / "summary.json").write_text(json.dumps({"frame_id": frame_id, "cases": ["all"]}))
    return {"raster": raster, "run": run, "out": tmp_path / "compare" / "1", "source": source}


def test_compare_renders_writes_rows_json_and_composites_for_frames_in_both(compare_inputs):
    out = compare_inputs["out"]
    result = compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], out, panel_width=8)
    assert [frame["frame_id"] for frame in result["frames"]] == [5, 24]
    assert result["unmatched_frames"] == {"raster_only": [52], "rtx_only": [38]}
    assert result["rtx"]["finished_frames"] == [5, 38] and result["capture_run_id"] == "capture_cmp"
    assert result["raster"]["calibration_file"] == "cal.json"

    with (out / compare.CSV_FILE).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    classes = {"background", "sunshield", "bus", compare.FOREGROUND}
    assert len(rows) == 2 * len(compare.PAIRS) * len(classes)
    assert {row["class"] for row in rows} == classes and tuple(rows[0]) == compare.CSV_COLUMNS
    expected = {"raster_vs_rtx_all": -10.0, "raster_vs_live_rt": -20.0, "raster_vs_live_pt": 10.0,
                "rtx_all_vs_live_rt": -10.0}
    for row in rows:
        if row["frame_id"] == "5":
            assert float(row["mean_signed_diff"]) == expected[row["pair"]]
            assert float(row["mean_abs_diff"]) == abs(expected[row["pair"]])
    assert b"\r" not in (out / compare.CSV_FILE).read_bytes()

    stored = json.loads((out / compare.JSON_FILE).read_text(encoding="utf-8"))
    frame_24 = stored["frames"][1]
    assert frame_24["foreground"]["raster"]["clipped_fraction"] == pytest.approx(3 / 11)
    assert frame_24["foreground"]["raster"]["black_fraction"] == pytest.approx(2 / 11)
    assert frame_24["foreground"]["live_rt"] == {"pixels": 11 * HEIGHT, "clipped_fraction": 0.0,
                                                 "black_fraction": 0.0}
    assert stored["summary"]["raster_vs_live_pt"]["frames"] == 2
    assert stored["summary"]["rtx_all_vs_live_rt"]["median_foreground_mean_signed_diff"] == -10.0
    composite = out / frame_24["composite"]
    with Image.open(composite) as image:
        assert image.size == (4 * 8, 4) and image.mode == "RGB"
        panels = np.asarray(image)
    assert panels[3, 2 * 8 - 1].tolist() == [LEVELS["rtx_all"]] * 3      # live RT | RTX all | live PT | Raster
    assert panels[3, 2 * 8 + 6].tolist() == [LEVELS["live_pt"]] * 3
    with pytest.raises(FileExistsError):
        compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], out)


def test_compare_renders_refuses_a_different_source_or_no_shared_frame(compare_inputs, tmp_path):
    report_path = compare_inputs["raster"] / REPORT_NAME
    report = json.loads(report_path.read_text())
    report_path.write_text(json.dumps({**report, "source": {"dir": str(tmp_path / "other")}}))
    with pytest.raises(ValueError, match="rendered"):
        compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], compare_inputs["out"])
    report_path.write_text(json.dumps(report))
    (compare_inputs["raster"] / INDEX_NAME).write_text(json.dumps({"frame_id": 52, "files": {
        "rgb": "frame_000052/rgb_raster.png"}}) + "\n")
    with pytest.raises(ValueError, match="No frame"):
        compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], compare_inputs["out"])
    assert not compare_inputs["out"].exists()


def test_frames_that_cannot_be_compared_are_skipped_with_their_reason(compare_inputs):
    """A missing live PT is skipped, the other frame still compared; the RTX run needs no light-toggle record."""
    (compare_inputs["run"] / "light_toggle.json").unlink()
    captures = compare_inputs["source"].parent.parent
    archive_files(_frame(24), captures / "raw")["pt_rgb"].unlink()
    result = compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], compare_inputs["out"],
                                     panel_width=8)
    assert [frame["frame_id"] for frame in result["frames"]] == [5]
    assert [frame["frame_id"] for frame in result["skipped_frames"]] == [24]
    assert result["skipped_frames"][0]["reason"].startswith("FileNotFoundError") and "rgb_pt.png" in \
        result["skipped_frames"][0]["reason"]
    stored = json.loads((compare_inputs["out"] / compare.JSON_FILE).read_text(encoding="utf-8"))
    assert stored["skipped_frames"] == result["skipped_frames"] and stored["raster"]["light_subset"] is None
    assert sorted(path.name for path in (compare_inputs["out"] / compare.COMPOSITE_DIR).iterdir()) == [
        "frame_000005.png"]
    # A live RT of another size skips frame 5 too: nothing is compared and nothing is written.
    _save(archive_files(_frame(5), captures / "raw")["rt_rgb"], np.zeros((HEIGHT, WIDTH + 2, 3), dtype=np.uint8))
    fresh = compare_inputs["out"].parent / "2"
    with pytest.raises(ValueError, match="No frame could be compared.*sizes differ"):
        compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], fresh)
    assert not fresh.exists()


def test_a_light_subset_raster_is_refused_unless_allowed(compare_inputs, capsys):
    report_path = compare_inputs["raster"] / REPORT_NAME
    subset = {"keys": ["sun"], "prims": ["/World/envs/env_0/Environment/Sun"]}
    report_path.write_text(json.dumps({**json.loads(report_path.read_text()), "light_subset": subset}))
    with pytest.raises(ValueError, match=r"shades only the lights \['sun'\]"):
        compare.compare_renders(compare_inputs["raster"], compare_inputs["run"], compare_inputs["out"])
    assert not compare_inputs["out"].exists()
    assert compare.main(["--raster", str(compare_inputs["raster"]), "--rtx", str(compare_inputs["run"]), "--output",
                         str(compare_inputs["out"]), "--allow-light-subset"]) == 0
    assert json.loads(capsys.readouterr().out)["skipped_frames"] == []
    stored = json.loads((compare_inputs["out"] / compare.JSON_FILE).read_text(encoding="utf-8"))
    assert stored["raster"]["light_subset"] == subset


def test_cli_compares_and_checks_the_panel_width(compare_inputs, capsys):
    base = ["--raster", str(compare_inputs["raster"]), "--rtx", str(compare_inputs["run"])]
    with pytest.raises(SystemExit):
        compare.main([*base, "--output", str(compare_inputs["out"]), "--panel-width", "0"])
    assert compare.main([*base, "--output", str(compare_inputs["out"]), "--panel-width", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["frames"] == [5, 24]
    assert sorted(path.name for path in (compare_inputs["out"] / compare.COMPOSITE_DIR).iterdir()) == [
        "frame_000005.png", "frame_000024.png"]
