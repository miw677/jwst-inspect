"""The flight source export: golden L0 hash, the source it writes, its refusals and its launch-time check."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.evaluation.artifact_io import json_safe
from G2_benchmark.capture import flight_export
from G2_benchmark.capture.flight_export import (
    FlightSourceExport, L0_LIGHTING_STATE_SHA256, TONE_SETTINGS, lighting_state_sha256, require_export_settings,
)
from G2_benchmark.capture.pose_restore import COMPOSED_ATOL, apply_pose_usd, flight_poses
from G2_benchmark.capture.source_index import build_capture_index, file_sha256, load_source
from G2_benchmark.capture.check_source import contract_checks
from tests.G2_benchmark.capture_fixtures import (
    CAPTURE_RUN_ID, GOLDEN_L0, L0_FIXTURE, LIGHTS, RENDER_PRODUCT, CaptureRig, build_stage, flight_args,
)


# Short: USD cannot write through Windows paths longer than 260 characters.
RUN_ID = "seed1013_L0"


# ========================================================================================================
# GOLDEN L0 HASH (pure, no pxr)
# ========================================================================================================
def test_golden_l0_fixture_hashes_to_the_recorded_lighting_state():
    fixture = json.loads(L0_FIXTURE.read_text(encoding="utf-8"))
    assert L0_LIGHTING_STATE_SHA256 == GOLDEN_L0 == fixture["source"]["lighting_state_sha256"]
    assert lighting_state_sha256(fixture["lights"], fixture["tone_settings"], fixture["camera_exposure"],
                                 fixture["camera_calibration"], inspector_prim=fixture["inspector_prim"]) == GOLDEN_L0
    assert tuple(fixture["tone_settings"]) == TONE_SETTINGS and len(fixture["lights"]) == 12
    text = L0_FIXTURE.read_text(encoding="utf-8")
    assert "/home/" not in text and "/data/scratch" not in text          # no account paths in a committed file
    # Lamp world matrices ride on the body and stay out of the hash; any other light attribute is in it.
    moved = json.loads(text)
    lamp = next(light for light in moved["lights"] if light["path"].startswith(moved["inspector_prim"] + "/"))
    lamp["world_transform"][3][0] += 1.0
    assert lighting_state_sha256(moved["lights"], moved["tone_settings"], moved["camera_exposure"],
                                 moved["camera_calibration"], inspector_prim=moved["inspector_prim"]) == GOLDEN_L0
    moved["lights"][0]["attributes"]["inputs:intensity"] = 1.0
    assert lighting_state_sha256(moved["lights"], moved["tone_settings"], moved["camera_exposure"],
                                 moved["camera_calibration"], inspector_prim=moved["inspector_prim"]) != GOLDEN_L0


# ========================================================================================================
# END TO END: TWO FRAMES, PUBLISHED SOURCE READ BY THE OFFLINE TOOLS (pxr)
# ========================================================================================================
@pytest.fixture
def flight(tmp_path):
    """A live stage and an Option B capture stream of one collection flight under captures/raw/<run>."""
    pytest.importorskip("pxr")
    captures = tmp_path / "captures"
    (tmp_path / "stage").mkdir()
    stage = build_stage(tmp_path / "stage")
    rig = CaptureRig(captures, RUN_ID, stage=stage)
    yield SimpleNamespace(captures=captures, stage=stage, rig=rig, export=rig.run_dir / "source_export",
                          args=flight_args(RUN_ID, captures))
    rig.close()


def test_two_frames_publish_a_source_every_offline_tool_accepts(flight):
    from pxr import Usd, UsdGeom

    export = FlightSourceExport(flight.export, flight.rig, flight.args)
    assert export.root == (flight.export / CAPTURE_RUN_ID).resolve() and export.root.is_dir()
    # At the hook the capture guard has restored the overview's renderer settings; the record must not use them.
    flight.rig.settings.update({"/rtx/rendermode": "RaytracedLighting", "/rtx/pathtracing/spp": 1})
    records = []
    for frame_id in (0, 1):                             # the body and its lamps move rigidly between frames
        records.append(flight.rig.commit(frame_id, 50 * frame_id))
        export.add_frame(records[-1])
    session = flight.stage.GetSessionLayer()
    assert session.GetAttributeAtPath("/World/FlightVisuals.visibility") is None
    source = flight.captures / "sources" / CAPTURE_RUN_ID
    source.parent.mkdir()
    export.root.rename(source)

    manifest, rows = load_source(source, verify=True)
    assert [row["frame"] for row in rows] == [json_safe(record) for record in records]
    assert {key: manifest[key] for key in ("schema", "lighting_condition", "capture_run_id", "source_flight_id",
                                           "scene_file", "resolution")} == {
        "schema": "group3-scripted-static-replay-source-v1", "lighting_condition": "L0_formal_fixed",
        "capture_run_id": CAPTURE_RUN_ID, "source_flight_id": RUN_ID, "scene_file": "source_scene.usdc",
        "resolution": [32, 24]}
    assert sorted(light["path"] for light in manifest["lights"]) == sorted(LIGHTS)
    assert all(set(row["light_world_transforms"]) == set(LIGHTS) for row in rows)
    assert set(manifest["tone_settings"]) == set(TONE_SETTINGS) and set(manifest["camera_exposure"]) == {
        "exposure", "exposure:time", "exposure:iso", "exposure:fStop", "exposure:responsivity"}
    assert {key: manifest["render_settings"][key] for key in ("realtime_renderer", "pathtracing_spp")} == {
        "realtime_renderer": "RealTimePathTracing", "pathtracing_spp": 128}
    assert manifest["render_settings"]["/rtx/post/tonemap/enableSrgbToGamma"] is True
    assert manifest["render_settings"]["sensor_render_product"]["path"] == RENDER_PRODUCT
    assert manifest["render_settings"]["sensor_render_product"]["omni:rtx:rendermode"] == "RaytracedLighting"
    assert manifest["material_variant_selections"] == {"/World/envs/env_0/Looks/GoldOvercoated": "mdl"}
    assert manifest["exporter"] == {"module": "G2_benchmark.capture.flight_export",
                                    "sha256": file_sha256(flight_export.__file__)}
    files = {row["path"]: row for row in manifest["source_layers"] if row["path"]}
    asset = flight.captures.parent / "stage" / "asset_layer.usda"
    assert [row["sha256"] for row in files.values()] == [file_sha256(asset)]
    assert all(row["sha256"] is None for row in manifest["source_layers"] if row["path"] is None)
    assert not list(source.glob("source_frames/*/frame.json"))
    assert [row["source_component_gt"] for row in rows] == [f"source_frames/{n:06d}/component_ids.png" for n in (0, 1)]

    index = build_capture_index(flight.captures)
    assert len(index) == 2
    for entry in index:
        assert ((flight.captures / entry["archive_gt"]).read_bytes()
                == (flight.captures / entry["source_gt"]).read_bytes())
    flight_poses(rows)
    assert contract_checks(source, flight.captures)["passed"]

    scene = Usd.Stage.Open(str(source / manifest["scene_file"]))
    scene.SetEditTarget(scene.GetSessionLayer())
    for row in rows:
        pose = apply_pose_usd(scene, row)
        assert np.allclose(pose["body_world"], np.array(UsdGeom.XformCache().GetLocalToWorldTransform(
            scene.GetPrimAtPath(pose["inspector_prim"]))), atol=COMPOSED_ATOL, rtol=0)
    guides = scene.GetPrimAtPath("/World/FlightVisuals")
    assert UsdGeom.Imageable(guides).GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible
    assert file_sha256(source / manifest["scene_file"]) == manifest["scene_sha256"]


def test_a_changed_light_between_frames_stops_the_export(flight):
    export = FlightSourceExport(flight.export, flight.rig, flight.args)
    export.add_frame(flight.rig.commit(0, 0))
    flight.stage.GetPrimAtPath("/World/envs/env_0/Environment/Sun").GetAttribute("inputs:intensity").Set(5.0)
    with pytest.raises(ValueError, match="L0"):
        export.add_frame(flight.rig.commit(1, 50))
    assert len((export.root / "frames.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert not (export.root / "source_frames" / "000001").exists()


@pytest.mark.parametrize("change", ["manual", "freeze", "archive", "component_gt", "other_run"])
def test_frames_that_cannot_form_a_source_are_refused(flight, change):
    export = FlightSourceExport(flight.export, flight.rig, flight.args)
    record = flight.rig.commit(0, 0)
    edited = json.loads(json.dumps(record))
    if change == "manual":
        edited["capture_kind"] = "manual"
    elif change == "freeze":
        edited["freeze_check"] = "failed_or_incomplete"
    elif change == "archive":
        edited["image_storage"]["archive_selected"] = False
    elif change == "component_gt":
        edited.pop("component_gt")
    else:
        edited["source_flight_id"] = "another_flight"
    with pytest.raises(ValueError):
        export.add_frame(edited)
    assert not any(export.root.iterdir())
    export.add_frame(record)
    assert (export.root / "manifest.json").is_file()


def test_a_thirteenth_light_or_a_dirty_file_layer_is_refused_on_the_first_frame(flight):
    from pxr import Sdf, UsdLux

    UsdLux.SphereLight.Define(flight.stage, "/World/envs/env_0/Environment/ExtraLamp")
    export = FlightSourceExport(flight.export, flight.rig, flight.args)
    with pytest.raises(ValueError, match="L0 light"):
        export.add_frame(flight.rig.commit(0, 0))
    flight.stage.RemovePrim("/World/envs/env_0/Environment/ExtraLamp")
    layer = next(layer for layer in flight.stage.GetUsedLayers() if layer.realPath)
    Sdf.CreatePrimInLayer(layer, "/UnsavedEdit")
    with pytest.raises(ValueError, match="unsaved edits"):
        export.add_frame(flight.rig.commit(1, 50))
    assert not (export.root / "manifest.json").exists() and not (export.root / "source_scene.usdc").exists()


def test_used_layers_name_a_non_file_layer_apart_from_unsaved_edits(tmp_path):
    """A package member or resolver layer is not an edited layer; each refusal says which one it is."""
    plain = tmp_path / "asset.usda"
    plain.write_text("#usda 1.0\n", encoding="utf-8")

    def stage(*layers):
        return SimpleNamespace(GetUsedLayers=lambda: [SimpleNamespace(identifier=name, realPath=path, dirty=dirty)
                                                      for name, path, dirty in layers])

    rows = flight_export._used_layers(stage(("anon:session", "", False), ("asset", str(plain), False)))
    assert rows == [{"identifier": "anon:session", "path": None, "sha256": None},
                    {"identifier": "asset", "path": str(plain), "sha256": file_sha256(plain)}]
    with pytest.raises(ValueError, match="not a plain file"):
        flight_export._used_layers(stage(("inner", f"{tmp_path / 'look.usdz'}[inner.usdc]", False)))
    with pytest.raises(ValueError, match="unsaved edits"):
        flight_export._used_layers(stage(("asset", str(plain), True)))


def test_an_existing_export_directory_is_never_reused(flight):
    (flight.export / CAPTURE_RUN_ID).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        FlightSourceExport(flight.export, flight.rig, flight.args)


# ========================================================================================================
# CONSTRUCTOR REFUSALS (no pxr: the stream's attributes only)
# ========================================================================================================
def _capture(tmp_path, **changes):
    storage = SimpleNamespace(root=(tmp_path / "captures/raw" / RUN_ID / "captures").resolve(), retention_root=None,
                              archive_enabled=True, cadence_steps=50)
    for key in ("root", "retention_root", "archive_enabled", "cadence_steps"):
        if key in changes:
            setattr(storage, key, changes.pop(key))
    capture = SimpleNamespace(storage=storage, delivery_option="optionB", output=tmp_path / CAPTURE_RUN_ID,
                              scene={"scene_source": "group1", "group1_scene_mode": "jwst",
                                     "inspector_prim": "/World/envs/env_0/Inspector"},
                              viewport=SimpleNamespace(stage=None))
    for key, value in changes.items():
        setattr(capture, key, value)
    return capture


@pytest.mark.parametrize("changes,problem", [
    ({"delivery_option": "optionA"}, "Option B"), ({"delivery_option": "both"}, "Option B"),
    ({"scene": {"scene_source": "group1", "group1_scene_mode": "roman"}}, "JWST"),
    ({"scene": {"scene_source": "group1", "group1_scene_mode": "solar"}}, "JWST"),
    ({"archive_enabled": False}, "archived"), ({"cadence_steps": 100}, "archived"),
    ({"retention_root": "managed"}, "retention"), ({"root": "elsewhere/captures"}, "raw"),
    ({"storage": None}, "automatic capture"),
])
def test_unusable_capture_streams_are_refused_before_any_directory_exists(tmp_path, changes, problem):
    with pytest.raises(ValueError, match=problem):
        FlightSourceExport(tmp_path / "export", _capture(tmp_path, **changes), flight_args(RUN_ID, tmp_path))
    with pytest.raises(ValueError, match="Scripted"):
        FlightSourceExport(tmp_path / "export", _capture(tmp_path), flight_args(RUN_ID, tmp_path, episodes=2))
    assert not (tmp_path / "export").exists()


# ========================================================================================================
# LAUNCH-TIME CHECK (before Kit starts)
# ========================================================================================================
def _launch(tmp_path, **changes):
    config = {"stream": True, "scene": "group1", "group1_scene_mode": "jwst",
              "capture": {"enabled": True, "archive": True, "option": "optionB"}}
    arguments = {"group2_factory_root": "/factory", "controller": "scripted", "episodes": 1, "run_id": RUN_ID,
                 "group2_storage_root": str(tmp_path / "captures/raw" / RUN_ID / "captures"),
                 "group2_retention_root": ""}
    for key, value in changes.items():
        if key in config:
            config[key] = value
        elif key in config["capture"]:
            config["capture"][key] = value
        else:
            arguments[key] = value
    return SimpleNamespace(**arguments), config


def test_launch_settings_that_cannot_produce_a_source_are_named_together(tmp_path):
    require_export_settings(*_launch(tmp_path))
    for changes, problem in (
            ({"stream": False}, "visualized"), ({"group2_factory_root": ""}, "visualized"),
            ({"archive": False}, "--capture-archive"), ({"option": "both"}, "--group2-option B"),
            ({"group1_scene_mode": "solar"}, "JWST"), ({"controller": "bc"}, "--controller scripted"),
            ({"episodes": 3}, "--episodes 1"), ({"group2_storage_root": ""}, "raw"),
            ({"group2_retention_root": str(tmp_path)}, "retention"), ({"run_id": ""}, "--run-id")):
        with pytest.raises(ValueError, match=problem):
            require_export_settings(*_launch(tmp_path, **changes))
    with pytest.raises(ValueError, match="--group2-option B.*--controller scripted"):
        require_export_settings(*_launch(tmp_path, option="optionA", controller="ppo"))


def test_a_render_profile_other_than_legacy_cannot_produce_a_source(tmp_path):
    """A non-legacy profile rewrites the tone keys and the denoiser per capture, which a source reads from carb and the Factory."""
    args, config = _launch(tmp_path)
    config["capture"]["render_profile"] = "legacy"
    require_export_settings(args, config)
    config["capture"]["render_profile"] = "production_v1"
    with pytest.raises(ValueError, match="capture.render_profile legacy"):
        require_export_settings(args, config)
