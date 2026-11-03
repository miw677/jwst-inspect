"""Capture source verification and the frame index built over relocated archives."""
import hashlib
import json

import pytest

from G2_benchmark.capture.source_index import (
    INDEX_MANIFEST_NAME, INDEX_NAME, archive_dir, archive_files, build_capture_index, file_sha256, load_source, main,
    value_sha256, write_capture_index,
)
from tests.G2_benchmark.dataset_fixtures import EPISODE, FLIGHT_A, FLIGHT_B
from tests.G2_benchmark.dataset_fixtures import archive as _archive
from tests.G2_benchmark.dataset_fixtures import frame as _frame
from tests.G2_benchmark.dataset_fixtures import write_source as _write_source


def _rewrite_rows(source, edit):
    """Apply edit(row) to every frames.jsonl row and re-hash it, so only the check under test can fail."""
    rows = [json.loads(line) for line in (source / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        edit(row)
        row["source_frame_sha256"] = value_sha256(row["frame"])
        row["source_record_sha256"] = value_sha256({k: v for k, v in row.items() if k != "source_record_sha256"})
    (source / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _rewrite_manifest(source, **changes):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    (source / "manifest.json").write_text(json.dumps({**manifest, **changes}), encoding="utf-8")


def test_value_sha256_matches_the_capture_export_encoding():
    assert value_sha256({"b": [1, 2.5, None], "a": "\u00e9"}) == hashlib.sha256(
        b'{"a":"\\u00e9","b":[1,2.5,null]}').hexdigest()
    assert value_sha256({"a": 1, "b": 2}) == value_sha256({"b": 2, "a": 1})
    assert value_sha256({"v": float("nan")}) == value_sha256({"v": None})


def test_load_source_verifies_rows_and_detects_changes(tmp_path):
    source = _write_source(tmp_path / "captures", "capture_aaaa", FLIGHT_A, [0, 50])
    manifest, rows = load_source(source)
    assert manifest["capture_run_id"] == "capture_aaaa" and [row["frame"]["frame_id"] for row in rows] == [0, 1]

    original = (source / "frames.jsonl").read_text(encoding="utf-8")
    edited = json.loads(original.splitlines()[0])
    edited["frame"]["control_step"] = 25
    (source / "frames.jsonl").write_text(json.dumps(edited) + "\n" + original.splitlines()[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record"):
        load_source(source)
    (source / "frames.jsonl").write_text(original, encoding="utf-8")

    (source / "source_frames" / "000001" / "component_ids.png").write_bytes(b"repainted")
    with pytest.raises(ValueError, match="GT"):
        load_source(source)
    assert len(load_source(source, verify=False)[1]) == 2
    (source / "source_scene.usdc").write_bytes(b"edited scene")
    with pytest.raises(ValueError, match="scene"):
        load_source(source)


def test_load_source_refuses_other_sources_and_foreign_or_malformed_rows(tmp_path):
    with pytest.raises(ValueError, match="not a capture source"):
        load_source(tmp_path)
    source = _write_source(tmp_path / "captures", "capture_aaaa", FLIGHT_A, [0, 50])
    original = {name: (source / name).read_bytes() for name in ("manifest.json", "frames.jsonl")}

    def restore():
        for name, payload in original.items():
            (source / name).write_bytes(payload)

    for changes in ({"schema": "group3-scripted-static-replay-source-v0"}, {"lighting_condition": "L1_sweep"}):
        _rewrite_manifest(source, **changes)
        with pytest.raises(ValueError, match="fixed-L0"):
            load_source(source, verify=False)
        restore()
    for field, value in (("capture_run_id", "capture_bbbb"), ("source_flight_id", FLIGHT_B)):
        _rewrite_rows(source, lambda row: row["frame"].update({field: value}))
        assert len(load_source(source, verify=False)[1]) == 2
        with pytest.raises(ValueError, match="another scene, lighting, capture run or flight"):
            load_source(source)
        restore()
    _rewrite_rows(source, lambda row: row["frame"].update(frame_id=7))
    with pytest.raises(ValueError, match="each captured frame once"):
        load_source(source, verify=False)
    restore()
    _rewrite_rows(source, lambda row: row.pop("source_component_gt_sha256"))
    assert len(load_source(source, verify=False)[1]) == 2
    with pytest.raises(ValueError, match="frame 0: row is missing source_component_gt_sha256"):
        load_source(source)
    restore()
    assert len(load_source(source)[1]) == 2


def test_archive_dir_rebuilds_the_relocated_archive_record(tmp_path):
    frame = _frame("capture_aaaa", FLIGHT_A, 3, 150)
    expected = _archive(tmp_path, FLIGHT_A, 150)
    assert archive_dir(frame, tmp_path / "raw") == expected
    # A record written under the current layout needs no prefix swap.
    current = {**frame, "image_storage": {**frame["image_storage"], "archive_record": str(expected / "frame.json")}}
    assert archive_dir(current, tmp_path / "raw") == expected
    (tmp_path / "other").mkdir()
    assert archive_dir(current, tmp_path / "other" / ".." / "raw").resolve() == expected.resolve()
    assert archive_files(frame, tmp_path / "raw") == {
        "rt_rgb": expected / "rgb_rt.png", "pt_rgb": expected / "rgb_pt.png",
        "archive_gt": expected / "component_ids.png"}
    with pytest.raises(ValueError, match="disagrees"):
        archive_dir({**frame, "control_step": 200}, tmp_path / "raw")
    with pytest.raises(ValueError, match="archive"):
        archive_dir({**frame, "image_storage": {**frame["image_storage"], "archive_selected": False}}, tmp_path)


def test_build_and_write_capture_index_without_touching_sources(tmp_path):
    captures = tmp_path / "captures"
    sources = [_write_source(captures, "capture_bbbb", FLIGHT_B, [0, 50]),
               _write_source(captures, "capture_aaaa", FLIGHT_A, [0, 50, 100])]
    frames_before = [file_sha256(source / "frames.jsonl") for source in sources]

    rows = build_capture_index(captures)
    assert [row["physical_view_id"] for row in rows] == [
        "capture_aaaa:0", "capture_aaaa:1", "capture_aaaa:2", "capture_bbbb:0", "capture_bbbb:1"]
    first = rows[0]
    step = f"raw/{FLIGHT_A}/captures/cadence_50/{EPISODE}/step_00000000"
    assert (first["rt_rgb"], first["pt_rgb"], first["archive_gt"]) == (
        f"{step}/rgb_rt.png", f"{step}/rgb_pt.png", f"{step}/component_ids.png")
    assert first["source"] == "sources/capture_aaaa"
    assert first["source_gt"] == "sources/capture_aaaa/source_frames/000000/component_ids.png"
    assert (first["episode_id"], first["seed"], first["control_step"], first["phase"]) == (1, 1009, 0, "approach")
    assert rows[1]["ignore_pixel_count"] == 46266 and rows[1]["visible_pixel_count"]["mirror"] == 272388
    assert first["source_frames_sha256"] == file_sha256(captures / "sources/capture_aaaa/frames.jsonl")
    assert all((captures / row[key]).is_file()
               for row in rows for key in ("rt_rgb", "pt_rgb", "archive_gt", "source_gt"))

    with pytest.raises(ValueError, match="does not hold"):
        write_capture_index(rows, tmp_path / "elsewhere" / INDEX_NAME)
    manifest = write_capture_index(rows, captures / INDEX_NAME)
    lines = (captures / INDEX_NAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == rows
    assert manifest == json.loads((captures / INDEX_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["index_sha256"] == file_sha256(captures / INDEX_NAME) and manifest["frames"] == 5
    assert [(entry["source"], entry["frames"]) for entry in manifest["sources"]] == [
        ("sources/capture_aaaa", 3), ("sources/capture_bbbb", 2)]
    assert [file_sha256(source / "frames.jsonl") for source in sources] == frames_before

    assert main(["--captures-root", str(captures)]) == 0
    assert file_sha256(captures / INDEX_NAME) == manifest["index_sha256"]


def test_build_capture_index_requires_complete_matching_archives(tmp_path):
    captures = tmp_path / "captures"
    _write_source(captures, "capture_aaaa", FLIGHT_A, [0, 50])
    archive = _archive(captures, FLIGHT_A, 50)
    (archive / "rgb_pt.png").unlink()
    with pytest.raises(ValueError, match="missing"):
        build_capture_index(captures)
    (archive / "rgb_pt.png").write_bytes(b"pt")
    (archive / "component_ids.png").write_bytes(b"other mask")
    with pytest.raises(ValueError, match="archived GT differs"):
        build_capture_index(captures)


def test_build_capture_index_requires_sources_named_by_their_capture_run(tmp_path):
    captures = tmp_path / "captures"
    source = _write_source(captures, "capture_aaaa", FLIGHT_A, [0, 50])
    (captures / "sources" / "capture_tmp").mkdir()
    with pytest.raises(ValueError, match="capture_tmp: not a capture source"):
        build_capture_index(captures)
    (captures / "sources" / "capture_tmp").rmdir()
    source.rename(captures / "sources" / "capture_renamed")
    with pytest.raises(ValueError, match="not named by its capture run"):
        build_capture_index(captures)


def test_write_capture_index_rejects_empty_or_repeated_views(tmp_path):
    captures = tmp_path / "captures"
    _write_source(captures, "capture_aaaa", FLIGHT_A, [0, 50])
    rows = build_capture_index(captures)
    for bad in ([], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="unique physical views"):
            write_capture_index(bad, captures / INDEX_NAME)
    assert not (captures / INDEX_NAME).exists() and not list(captures.glob("*.tmp"))


def test_main_defaults_to_the_output_root_captures(tmp_path, monkeypatch):
    captures = tmp_path / "G2_model_output" / "captures"
    _write_source(captures, "capture_aaaa", FLIGHT_A, [0, 50])
    monkeypatch.setenv("JWST_OUTPUT_ROOT", str(tmp_path))
    assert main([]) == 0
    manifest = json.loads((captures / INDEX_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["frames"] == 2 and manifest["index_sha256"] == file_sha256(captures / INDEX_NAME)
    assert {path.name for path in captures.iterdir()} == {INDEX_NAME, INDEX_MANIFEST_NAME, "raw", "sources"}
