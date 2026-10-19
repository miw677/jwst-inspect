"""Portable two-task exports preserve raw identity and prevent answers leaking into independent test inputs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from interface.group2.component_gt import FAMILY_IDS, GT_FIELDS, export_factory, main
from interface.group2.delivery_export import export_delivery
from interface.group2.u2_native_validation import validate_native_package
from tests.interface.group2.test_component_gt import payload, record
from tests.interface.group2.test_u2_recording import _flight


def capture_source(root, *, run="run-1", steps=(1,), kind="auto", seed=20):
    """A completed same-camera archive with distinct body truth, optics and stable capture identities."""
    root.mkdir(parents=True)
    episode_key = "episode_" + run
    if kind == "auto":
        (root / "episode.json").write_text(json.dumps({
            "status": "completed", "episode_id": 1, "episode_key": episode_key,
            "run_id": "capture_" + run, "seed": seed,
        }))
    sources = []
    for step in steps:
        folder = root / (f"step_{step:08d}" if kind == "auto" else f"photo_{step:08d}")
        folder.mkdir()
        truth = payload(folder, frame_id=step)
        (folder / "rt.png").rename(folder / "rgb_rt.png")
        (folder / "pt.png").rename(folder / "rgb_pt.png")
        camera = np.eye(4)
        camera[3, 0] = 35
        metadata = record(step, frame_id=step, seed=seed, run_id="capture_" + run,
            capture_run_id="capture_" + run, source_flight_id=run, episode_key=episode_key,
            capture_id=f"{kind}_{step:08d}", capture_kind="manual" if kind == "manual" else "automatic",
            camera_world_transform_gt=camera.tolist(), camera_in_body_transform=np.eye(4).tolist(),
            body_world_pose_xyzw_gt=[35, 0, 0, 0, 0, 0, 1], intrinsics_pixels=np.eye(3).tolist(),
            scene={"mission_origin_m": [0, 0, 0], "answer_inside_scene": "must_not_export_to_test"},
            camera_calibration={"projection": "perspective", "focal_length": 24,
                                "horizontal_aperture": 24, "vertical_aperture": 24,
                                "clipping_range": [.1, 1000], "answer": "must_not_export_to_test"},
            image_storage={"root": str(root), "archive_record": str(folder / "frame.json")},
            **{key: str(path) for key, path in truth["files"].items()})
        metadata.update(realtime_rgb=str(folder / "rgb_rt.png"), pathtraced_rgb=str(folder / "rgb_pt.png"))
        metadata["realtime"]["rgb"] = str(folder / "rgb_rt.png")
        metadata["pathtraced"]["rgb"] = str(folder / "rgb_pt.png")
        if kind == "manual":
            metadata["option_b_metadata"] = str(root / "external_optionB" / folder.name / "metadata.json")
        source = folder / ("frame.json" if kind == "auto" else "metadata.json")
        source.write_text(json.dumps(metadata))
        sources.append(source)
    return sources


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def all_keys(value):
    if isinstance(value, dict):
        return set(value) | set().union(*(all_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(all_keys(item) for item in value))
    return set()


@pytest.mark.parametrize("kind", ["auto", "manual"])
@pytest.mark.parametrize("option", ["optionA", "optionB"])
def test_selected_option_exports_without_sibling_capture_or_other_option_labels(tmp_path, option, kind):
    source = tmp_path / "group2" / option / f"{kind}_capture" / "run-1"
    metadata_path = capture_source(source, kind=kind)[0]
    metadata = json.loads(metadata_path.read_text())
    if option == "optionA":
        for field, filename in GT_FIELDS.items():
            metadata.pop(field, None)
            (metadata_path.parent / filename).unlink()
        metadata.update(schema_version="group3-live-capture-v2", semantic_gt_verified=False)
    else:
        for field in ("true_state", "camera_world_transform_gt", "body_world_pose_xyzw_gt", "scene"):
            metadata.pop(field, None)
    metadata_path.write_text(json.dumps(metadata))
    before = metadata_path.read_bytes()

    exported = export_delivery([source], tmp_path / "delivery", option=option, dataset_role="train").parent

    assert list((tmp_path / "group2").iterdir()) == [tmp_path / "group2" / option]
    assert metadata_path.read_bytes() == before
    assert not (exported / "u2").exists()
    if option == "optionA":
        assert len(read_rows(exported / "frames.csv")) == 2
        assert len(read_rows(exported / "labels.csv")) == 1
        assert not (exported / "pairs.csv").exists()
        assert not list(exported.rglob("*component_ids*"))
    else:
        pair = read_rows(exported / "pairs.csv")[0]
        assert pair["gt_status"] == "verified"
        assert all((exported / pair[field]).is_file() for field in GT_FIELDS)
        assert not (exported / "labels.csv").exists()
        assert not (exported / "frames.csv").exists()
        with pytest.raises(ValueError, match="non-test Option A"):
            export_delivery([source], tmp_path / "b_with_u2", option=option, u2_packages=[source])


@pytest.mark.parametrize("kind", ["auto", "manual"])
def test_historical_rgb_only_option_b_marks_missing_gt_and_exports_only_prediction_inputs(tmp_path, kind):
    from interface.group2.capture_delivery import append_delivery_tables

    source = tmp_path / "group2/optionB" / f"{kind}_capture" / "run-1"
    metadata_path = capture_source(source, kind=kind)[0]
    metadata = json.loads(metadata_path.read_text())
    for field, filename in GT_FIELDS.items():
        metadata.pop(field, None)
        (metadata_path.parent / filename).unlink()
    metadata.update(schema_version="group3-live-capture-v2", semantic_gt_verified=False)
    metadata_path.write_text(json.dumps(metadata))
    append_delivery_tables(source, metadata, option="optionB", capture_kind=kind)
    pair = read_rows(source / "pairs.csv")[0]
    assert pair["gt_status"] == "not_available"
    assert all(pair[field] == "" for field in GT_FIELDS)
    with pytest.raises(ValueError, match="no verified same-camera semantic GT"):
        export_delivery([source], tmp_path / "training", option="optionB", dataset_role="train")
    assert not (tmp_path / "training").exists()
    exported = export_delivery([source], tmp_path / "prediction", option="optionB", dataset_role="test").parent
    assert len(read_rows(exported / "pairs.csv")) == 1
    assert not (exported / "labels.csv").exists()
    assert not (tmp_path / "group2/optionA").exists()


def test_factory_export_accepts_manual_and_multiple_streams_with_explicit_temporal_order(tmp_path):
    first, second, manual = (tmp_path / name for name in ("first", "second", "manual"))
    capture_source(first, run="flight-a", steps=(10, 2))
    capture_source(second, run="flight-b", steps=(1,))
    capture_source(manual, run="flight-a", steps=(2,), kind="manual")
    manifest_path = export_factory([second, manual, first], tmp_path / "export")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema"] == "group3-factory-gt-export-v1"
    assert manifest["development_only"] is True and manifest["ignore_id"] == 255
    assert manifest["class_ids"] == FAMILY_IDS
    sequence = read_rows(manifest_path.parent / "sequence_index.csv")
    assert [(row["source_flight_id"], int(row["control_step"])) for row in sequence] == [
        ("flight-a", 2), ("flight-a", 2), ("flight-a", 10), ("flight-b", 1),
    ]
    assert len(set(row["frame_key"] for row in sequence)) == 4
    assert len({frame["split"] for frame in manifest["frames"]}) == 1
    assert {row["capture_kind"] for row in sequence} == {"auto", "manual"}
    for entry in manifest["frames"]:
        metadata = json.loads((manifest_path.parent / entry["metadata"]).read_text())
        assert len(entry["files"]) == 6 and len(entry["sha256"]) == 7
        assert metadata["realtime"]["rgb"] == metadata["realtime_rgb"] == entry["files"]["realtime_rgb"]
        assert metadata["pathtraced"]["rgb"] == metadata["pathtraced_rgb"]
        assert "image_storage" not in metadata
        assert "option_b_metadata" not in metadata
        for name, digest in entry["sha256"].items():
            assert hashlib.sha256((manifest_path.parent / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("role,split", [("train", "train"), ("validation", "val"), ("development", None)])
def test_options_share_capture_ids_frame_keys_and_splits(tmp_path, role, split):
    source = tmp_path / "source"
    capture_source(source, steps=(1, 2))
    results = [json.loads(export_delivery([source], tmp_path / option, option=option,
                                         dataset_role=role).read_text()) for option in ("optionA", "optionB")]
    assert [(item["frame_key"], item["split"]) for item in results[0]["frames"]] == [
        (item["frame_key"], item["split"]) for item in results[1]["frames"]]
    if split:
        assert {frame["split"] for frame in results[0]["frames"]} == {split}
    assert len(read_rows(tmp_path / "optionA/frames.csv")) == 4
    assert len(read_rows(tmp_path / "optionA/labels.csv")) == 2
    assert len(read_rows(tmp_path / "optionB/pairs.csv")) == 2
    for option in ("optionA", "optionB"):
        assert (tmp_path / option / "capture_manifest.json").is_file()
        assert (tmp_path / option / "calibration.json").is_file()


@pytest.mark.parametrize("option", ["optionA", "optionB"])
def test_independent_test_export_has_inputs_only_even_when_source_has_all_answers(tmp_path, option):
    source = tmp_path / "source"
    capture_source(source)
    root = export_delivery([source], tmp_path / "test", option=option, dataset_role="test").parent
    forbidden = {"true_state", "camera_world_transform_gt", "body_world_pose_xyzw_gt", "scene", "flight_context",
                 "inspection_task_id", "selected_sample_coverage", "semantic_gt", "semantic_labels", "component_gt",
                 "component_labels", "visible_pixel_count", "answer"}
    for path in root.rglob("*.json"):
        assert not (all_keys(json.loads(path.read_text())) & forbidden), path
        assert "must_not_export_to_test" not in path.read_text()
    assert not list(root.rglob("*segmentation*")) and not list(root.rglob("*component_ids*"))
    assert not (root / "labels.csv").exists() and not (root / "u2").exists()
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["prediction_inputs_only"] is True and manifest["contains_labels"] is False
    assert all(len(frame["files"]) == 2 for frame in manifest["frames"])
    assert {frame["split"] for frame in manifest["frames"]} == {"test"}
    with pytest.raises(ValueError, match="non-test Option A"):
        export_delivery([source], tmp_path / "not_allowed", option=option, dataset_role="test", u2_packages=[source])


def test_missing_gt_cannot_be_manufactured_but_prediction_export_needs_only_rgb(tmp_path):
    source = tmp_path / "source"
    metadata_path = capture_source(source)[0]
    (metadata_path.parent / "component_ids.png").unlink()
    with pytest.raises(ValueError, match="Incomplete GT"):
        export_factory([source], tmp_path / "labelled")
    assert not (tmp_path / "labelled").exists()
    assert export_delivery([source], tmp_path / "inputs", dataset_role="test").is_file()


def test_inconsistent_gt_identity_and_nested_test_calibration_are_rejected(tmp_path):
    source = tmp_path / "source"
    frame = capture_source(source)[0]
    labels = frame.parent / "component_labels.json"
    table = json.loads(labels.read_text())
    table["frame_id"] += 1
    labels.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="identity or taxonomy"):
        export_factory([source], tmp_path / "wrong_frame")
    record = json.loads(frame.read_text())
    record["intrinsics_pixels"] = {"hidden_truth": [1, 2, 3]}
    frame.write_text(json.dumps(record))
    with pytest.raises((ValueError, TypeError)):
        export_delivery([source], tmp_path / "hidden_answer", dataset_role="test")
    assert not (tmp_path / "wrong_frame").exists() and not (tmp_path / "hidden_answer").exists()


@pytest.mark.parametrize("extra,labels", [([], True), (["--option", "optionA", "--dataset-role", "test"], False)])
def test_original_cli_and_explicit_test_role_both_export_real_packages(tmp_path, monkeypatch, capsys, extra, labels):
    source, destination = tmp_path / "source", tmp_path / "export"
    capture_source(source)
    monkeypatch.setattr("sys.argv", ["component_gt", "--episode-dir", str(source), "--output", str(destination), *extra])
    main()
    assert str(destination / "manifest.json") in capsys.readouterr().out
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["contains_labels"] is labels
    assert manifest["development_only"] is True


def test_portable_records_name_no_host_paths_but_keep_prim_paths(tmp_path):
    """The shared tree refuses files naming /data or /home; identities travel as hashes, prim paths are not paths."""
    from interface.group2.delivery_export import portable_paths
    sources = capture_source(tmp_path / "source", run="run-paths", steps=(1,))
    metadata = json.loads(sources[0].read_text())
    metadata["scene"].update(source_usd="/home/someone/jwst_inspect/interface/group1/group1_scene/jwst_scene.usda",
                             source_contract={"surface_survey": {"asset": "/data/groups/autonomous/runs/snap/jwst_inspect_scene_v2.usda",
                                                                 "registry_sha256": "cd" * 32, "source_layers": ["/data/groups/x/a.usd"]}})
    metadata["group2_schema_reference"] = "/data/groups/autonomous/runs/snap/group2/interface/synthetic_schema_v2.json"
    metadata["source_camera_prim"] = "/World/envs/env_0/Inspector/InspectionCamera"
    sources[0].write_text(json.dumps(metadata))
    destination = tmp_path / "delivery"
    export_delivery([tmp_path / "source"], destination, option="optionA", dataset_role="train")
    texts = {path: path.read_text() for path in destination.rglob("*") if path.suffix in {".json", ".csv"}}
    assert texts and not any("/data/" in text or "/home/" in text for text in texts.values()), \
        [str(p) for p, text in texts.items() if "/data/" in text or "/home/" in text]
    frame = json.loads(next(path for path in texts if path.name == "frame.json").read_text())
    assert frame["scene"]["source_usd"] == "jwst_scene.usda" and frame["group2_schema_reference"] == "synthetic_schema_v2.json"
    assert frame["scene"]["source_contract"]["surface_survey"]["registry_sha256"] == "cd" * 32
    assert frame["source_camera_prim"] == "/World/envs/env_0/Inspector/InspectionCamera"
    assert portable_paths({"a": ["/tmp/x/y.png", "/World/Prim", 3]}) == {"a": ["y.png", "/World/Prim", 3]}
    # A path inside a command line or a message, and a path used as a key, are reduced too; prim paths and URLs are not.
    assert portable_paths("--/app/w=1 --portable-root /home/u/.cache/isaac/group1 --/x=2") == "--/app/w=1 --portable-root group1 --/x=2"
    assert portable_paths('saved to "/data/scratch/u/run/gate.json", then /World/Target stayed') == 'saved to "gate.json", then /World/Target stayed'
    assert portable_paths({"/data/shared/assets/a.usd": 1, "/World/A": 2}) == {"a.usd": 1, "/World/A": 2}
    assert portable_paths("https://example.org/data/x and 1.5e-3 and v/data/not-a-root") == "https://example.org/data/x and 1.5e-3 and v/data/not-a-root"


def test_duplicate_and_running_sources_are_rejected_before_publication(tmp_path):
    source = tmp_path / "source"
    capture_source(source)
    with pytest.raises(ValueError, match="Duplicate retained"):
        export_factory([source, source], tmp_path / "duplicate")
    episode = json.loads((source / "episode.json").read_text())
    episode["status"] = "running"
    (source / "episode.json").write_text(json.dumps(episode))
    with pytest.raises(ValueError, match="Stop the episode writer"):
        export_factory([source], tmp_path / "live")
    assert not (tmp_path / "duplicate").exists() and not (tmp_path / "live").exists()


def test_cross_run_manual_ids_are_namespaced_only_in_delivery_with_original_ids_retained(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    originals = [*capture_source(first, run="flight-a", kind="manual"),
                 *capture_source(second, run="flight-b", kind="manual")]
    before = [path.read_bytes() for path in originals]
    manifests = [json.loads(export_delivery([first, second], tmp_path / option,
                                            option=option).read_text()) for option in ("optionA", "optionB")]
    assert [frame["frame_key"] for frame in manifests[0]["frames"]] == [
        frame["frame_key"] for frame in manifests[1]["frames"]]
    for option in ("optionA", "optionB"):
        sequence = read_rows(tmp_path / option / "sequence_index.csv")
        assert len({row["capture_id"] for row in sequence}) == 2
        assert {row["source_capture_id"] for row in sequence} == {"manual_00000001"}
        assert {row["source_flight_id"] for row in sequence} == {"flight-a", "flight-b"}
        assert all(row["capture_id"] == row["frame_key"] for row in sequence)
        for row in sequence:
            metadata = json.loads((tmp_path / option / row["metadata"]).read_text())
            assert "option_b_metadata" not in metadata
            assert "external_optionB" not in json.dumps(metadata)
    assert before == [path.read_bytes() for path in originals]


def test_manual_photos_at_same_control_step_follow_frame_id_before_capture_hash(tmp_path):
    source = tmp_path / "manual"
    for index, path in enumerate(capture_source(source, steps=(1, 2), kind="manual")):
        metadata = json.loads(path.read_text())
        metadata.update(control_step=10, sim_time_s=1.0, capture_id="z_last" if index == 0 else "a_first")
        path.write_text(json.dumps(metadata))
    exported = export_factory([source], tmp_path / "export").parent
    rows = read_rows(exported / "sequence_index.csv")
    assert [int(row["control_step"]) for row in rows] == [10, 10]
    assert [int(row["frame_id"]) for row in rows] == [1, 2]
    assert [row["source_capture_id"] for row in rows] == ["z_last", "a_first"]


def test_option_a_portable_u2_passes_existing_validator_after_original_images_are_removed(tmp_path):
    source = tmp_path / "source"
    paths = capture_source(source, steps=(1,))
    native = _flight(tmp_path / "native", steps=2)
    index = {"schema": "group3-external-photo-index-v1", "images_embedded": False,
             "requires_external_files": True, "roots": [{"path": str(source)}],
             "captures": [{"metadata_path": str(paths[0])}], "capture_available": True}
    (native / "photos_index.json").write_text(json.dumps(index))
    manifest = json.loads((native / "manifest.json").read_text())
    manifest["photos_index"] = "photos_index.json"
    manifest["file_sha256"]["photos_index.json"] = hashlib.sha256((native / "photos_index.json").read_bytes()).hexdigest()
    (native / "manifest.json").write_text(json.dumps(manifest))
    assert not validate_native_package(native).failed
    exported = export_delivery([source], tmp_path / "optionA", option="optionA", u2_packages=[native]).parent
    delivery = json.loads((exported / "manifest.json").read_text())
    copied_native = exported / delivery["u2_packages"][0]["path"]
    for image in paths[0].parent.glob("*.png"):
        image.unlink()
    assert not validate_native_package(copied_native).failed
    copied_index = json.loads((copied_native / "photos_index.json").read_text())
    assert copied_index["path_base"] == "delivery_root"
    for capture in copied_index["captures"]:
        assert (exported / capture["metadata_path"]).is_file()
        for image in capture["images"]:
            assert not Path(image["path"]).is_absolute()
            with Image.open(exported / image["path"]) as pixels:
                assert pixels.size == (11, 1)
    for name in ("truth_state.csv", "observations.csv", "commands.csv", "events.csv", "controller_inputs.jsonl"):
        assert (native / "episode_0001" / name).read_bytes() == (copied_native / "episode_0001" / name).read_bytes()


@pytest.mark.parametrize("mismatch", ["run", "seed", "step", "hash"])
def test_u2_requires_matching_real_flight_identity_and_untampered_records(tmp_path, mismatch):
    source = tmp_path / "source"
    capture_source(source, run="different" if mismatch == "run" else "run-1",
                   seed=21 if mismatch == "seed" else 20, steps=(10 if mismatch == "step" else 1,))
    native = _flight(tmp_path / "native", steps=2)
    if mismatch == "hash":
        path = native / "episode_0001/truth_state.csv"
        path.write_text(path.read_text() + "modified")
    with pytest.raises(ValueError, match="U2"):
        export_delivery([source], tmp_path / "export", option="optionA", u2_packages=[native])
    assert not (tmp_path / "export").exists()
