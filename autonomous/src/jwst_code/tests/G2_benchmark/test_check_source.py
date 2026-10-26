"""CPU QA of one capture source: contract checks, USD pose parity, reference and Raster comparisons."""
import json

import numpy as np
from PIL import Image
import pytest

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture import check_source
from G2_benchmark.capture.check_source import contract_checks, main, raster_comparison
from G2_benchmark.capture.source_index import archive_files, load_source
from tests.G2_benchmark.capture_fixtures import CAPTURE_RUN_ID, write_flight


def _source(captures, run_id="seed1013_L0", name=CAPTURE_RUN_ID):
    """One finished flight whose export was renamed into captures/sources/<name>."""
    write_flight(captures, run_id)
    source = captures / "sources" / name
    source.parent.mkdir(exist_ok=True)
    (captures / "raw" / run_id / "source_export" / CAPTURE_RUN_ID).rename(source)
    return source


def test_contract_checks_pass_on_a_published_source_and_name_each_failure(tmp_path):
    captures = tmp_path / "captures"
    write_flight(captures, "seed1013_L0")
    source = captures / "raw" / "seed1013_L0" / "source_export" / CAPTURE_RUN_ID
    report = contract_checks(source, captures)
    assert report["passed"] and report["frames"] == 2 and report["lighting_matches_l0"] is False
    assert set(report["checks"]) == {"load_source", "index", "flight_poses", "light_keys", "lighting_state"}

    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    atomic_json(source / "manifest.json", {**manifest, "lights": manifest["lights"][:11]})
    report = contract_checks(source, captures)
    assert not report["passed"]
    assert {name for name, check in report["checks"].items() if check["status"] == "failed"} == {
        "light_keys", "lighting_state"}
    (source / "frames.jsonl").unlink()
    report = contract_checks(source, captures)
    assert report["checks"]["load_source"]["status"] == "failed"
    assert report["checks"]["index"]["status"] == "skipped" and not report["passed"]


def test_cli_writes_the_report_with_the_usd_pose_check_and_exit_status(tmp_path, capsys):
    captures = tmp_path / "captures"
    source = _source(captures)
    output = tmp_path / "check.json"
    code = main(["--source", str(source), "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0 and report["passed"] and report["schema"] == "g3-capture-source-check-v1"
    try:
        import pxr  # noqa: F401
        assert report["checks"]["apply_pose_usd"]["status"] == "passed"
    except ImportError:
        assert report["checks"]["apply_pose_usd"]["status"] == "skipped"
    assert json.loads(capsys.readouterr().out)["passed"] is True
    with pytest.raises(SystemExit):
        main(["--source", str(source), "--output", str(output)])           # an existing report is never replaced
    next(captures.glob("raw/*/captures/cadence_50/episode_*/step_00000000/rgb_rt.png")).unlink()
    assert main(["--source", str(source), "--output", str(tmp_path / "failed.json")]) == 1


def test_reference_comparison_requires_equal_poses_then_compares_gt_and_images(tmp_path):
    captures = tmp_path / "captures"
    ours = _source(captures, "seed1013_L0", "capture_aaaaaaaaaaaa")
    theirs = _source(captures, "seed1013_L0_again", "capture_bbbbbbbbbbbb")       # the same seed flown again
    _, rows = load_source(ours, verify=False)
    result = check_source.reference_comparison(ours, rows, theirs, [0, 1])
    assert result["all_same_pose"] and result["all_gt_equal"]
    assert all(frame["rt_rgb"]["mean_abs_difference"] == 0 == frame["pt_rgb"]["p99_abs_difference"]
               for frame in result["frames"])

    rt = archive_files(load_source(theirs, verify=False)[1][1]["frame"], captures / "raw")["rt_rgb"]
    Image.new("RGB", (32, 24), (60, 80, 120)).save(rt)
    result = check_source.reference_comparison(ours, rows, theirs, [1])
    assert result["frames"][0]["rt_rgb"]["mean_abs_difference"] == pytest.approx(19 / 3)
    shifted = [dict(row, frame={**row["frame"], "body_world_pose_xyzw_gt": [0.0] * 6 + [1.0]}) for row in rows]
    result = check_source.reference_comparison(ours, shifted, theirs, [0])
    assert result["frames"][0]["same_pose"] is False and "gt_arrays_equal" not in result["frames"][0]
    with pytest.raises(ValueError, match="not in both"):
        check_source.reference_comparison(ours, rows, theirs, [7])


def test_cli_reports_an_unusable_comparison_with_exit_status_2(tmp_path):
    captures = tmp_path / "captures"
    source = _source(captures)
    output = tmp_path / "check.json"
    assert main(["--source", str(source), "--output", str(output), "--reference", str(source),
                 "--frames", "9"]) == 2
    assert "not in both" in json.loads(output.read_text(encoding="utf-8"))["comparison_error"]
    # A failed contract outranks the comparison error: status 1.
    next(captures.glob("raw/*/captures/cadence_50/episode_*/step_00000000/rgb_rt.png")).unlink()
    assert main(["--source", str(source), "--output", str(tmp_path / "both.json"), "--reference", str(source),
                 "--frames", "9"]) == 1


def _raster_output(directory, source, rows, *, shift=0, rendered=None):
    """A render_flight output whose masks are the source GT, optionally shifted by some columns."""
    directory.mkdir()
    lines = []
    for row in rows:
        frame_id = row["frame"]["frame_id"]
        mask = np.asarray(Image.open(source / row["source_component_gt"])).copy()
        mask = np.roll(mask, shift, axis=1)
        mask[mask == 9] = 255                                    # the Raster leaves the Inspector unlabelled
        (directory / f"frame_{frame_id:06d}").mkdir()
        Image.fromarray(mask).save(directory / f"frame_{frame_id:06d}" / "component_ids.png")
        lines.append(json.dumps({"frame_id": frame_id, "frame_dir": f"frame_{frame_id:06d}",
                                 "files": {"mask": f"frame_{frame_id:06d}/component_ids.png"}}) + "\n")
    (directory / "raster_index.jsonl").write_text("".join(lines), encoding="utf-8")
    atomic_json(directory / "report.json", {"status": "complete", "source": {"dir": str(rendered or source)}})


def test_raster_iou_ignores_unlabelled_pixels_and_small_classes(tmp_path):
    captures = tmp_path / "captures"
    write_flight(captures, "seed1013_L0")
    source = captures / "raw/seed1013_L0/source_export" / CAPTURE_RUN_ID
    _, rows = load_source(source, verify=False)
    _raster_output(tmp_path / "aligned", source, rows)
    aligned = raster_comparison(source, rows, tmp_path / "aligned")
    assert aligned["pooled_iou"] == {"background": {"iou": 1.0, "frames": 2}, "mirror": {"iou": 1.0, "frames": 2}}
    _raster_output(tmp_path / "shifted", source, rows, shift=4)
    shifted = raster_comparison(source, rows, tmp_path / "shifted")
    assert shifted["pooled_iou"]["mirror"]["iou"] < 0.8 and shifted["rule"]["min_class_pixels"] == 256
    _raster_output(tmp_path / "other", source, rows, rendered=tmp_path)
    with pytest.raises(ValueError, match="not a complete render"):
        raster_comparison(source, rows, tmp_path / "other")
