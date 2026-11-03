"""Tests corresponding to interface/group2/render_profiles.py.

The exposure record and the lighting layer are Group 1's published JWST v3 files, read in place or copied byte for
byte into a release folder whose root carries the v3 root's name; the stages are composed with the installed pxr
exactly as a flight mounts a wrapper, and Group 3's own L0 wrapper text and Roman v3's published lighting layer are
the cases production_v1 must refuse.
"""

import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest

from interface.group2 import render_profiles as rp
from interface.isaac.isaac_camera_display import CAPTURE_PROFILE_SETTINGS_TO_RESTORE, RENDER_SETTINGS_TO_RESTORE
from tests.helpers import Settings

V3 = rp.EXPOSURE_VERSION_DIR
LIGHTING_LAYER = V3 / "layers" / "lighting_presets_v1.usda"
ROMAN_V3 = V3.parents[2] / "roman_inspect_scene" / "versions" / "v3"
ROOT_TEXT = '#usda 1.0\n(\n    defaultPrim = "World"\n    subLayers = [\n        @%s@\n    ]\n)\n'
JWST_WRAPPER = Path(__file__).resolve().parents[3] / "interface" / "group1" / "group1_scene" / "jwst_scene.usda"
MOUNT = "/World/envs/env_0"
ENVIRONMENT = f"{MOUNT}/{rp.ENVIRONMENT_CHILD}"
SELECT_ONLY = 'over "Environment" (\n        variants = {\n            string lighting = "%s"\n        }\n    )\n    {\n    }'


@pytest.fixture(scope="module")
def published():
    """Require the published v3 exposure record and lighting layer this module reads."""
    for path in (V3 / rp.EXPOSURE_FILE, V3 / rp.EXPOSURE_MANIFEST, LIGHTING_LAYER):
        if not path.is_file():
            pytest.skip(f"published JWST v3 file {path} is absent")
    return json.loads((V3 / rp.EXPOSURE_FILE).read_text(encoding="utf-8"))


def l0_environment_block() -> str:
    """Cut the Environment block, Sun, StarDome and six fills, out of Group 3's own JWST wrapper."""
    text = JWST_WRAPPER.read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.index('    over "Environment"')
    depth, position = 0, text.index("{", start)
    for position in range(position, len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            break
    block = text[start:position + 1]
    assert "InspectionFillPositiveZ" in block and "66050" in block
    return block.strip()


def sha256(path: Path) -> str:
    """Return the sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release(tmp_path, name="release", *, lighting=None) -> tuple[Path, str]:
    """Lay out a release folder: a root named as v3's that sublayers its own copy of the v3 lighting layer (or LIGHTING
    by absolute path), the real exposure record, and a manifest of the three; return the folder and the manifest digest."""
    folder = tmp_path / name
    (folder / "layers").mkdir(parents=True)
    shutil.copyfile(LIGHTING_LAYER, folder / "layers" / LIGHTING_LAYER.name)
    shutil.copyfile(V3 / rp.EXPOSURE_FILE, folder / rp.EXPOSURE_FILE)
    sublayer = Path(lighting).as_posix() if lighting else f"./layers/{LIGHTING_LAYER.name}"
    (folder / rp.EXPOSURE_SCENE_ROOT).write_text(ROOT_TEXT % sublayer, encoding="utf-8")
    listed = (rp.EXPOSURE_SCENE_ROOT, f"layers/{LIGHTING_LAYER.name}", rp.EXPOSURE_FILE)
    text = "path,bytes,sha256\n" + "".join(f"{item},{(folder / item).stat().st_size},{sha256(folder / item)}\n" for item in listed)
    (folder / rp.EXPOSURE_MANIFEST).write_text(text, encoding="utf-8")
    return folder, hashlib.sha256(text.encode("utf-8")).hexdigest()


def compose(tmp_path, body: str, *, as_file=False, root=None):
    """Mount a wrapper holding BODY over ROOT, by default a published root that sublayers the real v3 lighting layer."""
    from pxr import Sdf, Usd

    if root is None:
        root = tmp_path / "published_root.usda"
        root.write_text(ROOT_TEXT % LIGHTING_LAYER.as_posix(), encoding="utf-8")
    text = f'#usda 1.0\n(\n    defaultPrim = "World"\n)\n\ndef Xform "World" (\n    prepend references = @{root.as_posix()}@\n)\n{{\n    {body}\n}}\n'
    if as_file:
        wrapper_path = tmp_path / "wrapper.usda"
        wrapper_path.write_text(text, encoding="utf-8")
        identifier, keep = wrapper_path.as_posix(), None
    else:
        keep = Sdf.Layer.CreateAnonymous("wrapper.usda")
        assert keep.ImportFromString(text)
        identifier = keep.identifier
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim(MOUNT, "Xform").GetReferences().AddReference(identifier)
    stage.keep_alive = keep
    return stage


def test_run_config_fields_are_checked_and_normalized():
    """Unknown names, a stall window out of range and production_v1 at another spp are refused."""
    capture = {"render_profile": rp.LEGACY, "pt_wait": rp.PT_WAIT_FRAMES, "pt_wait_stall_s": 30, "pt_spp": 64}
    rp.validate_capture_fields(capture)
    assert capture["pt_wait_stall_s"] == 30.0 and isinstance(capture["pt_wait_stall_s"], float)
    for change, message in (({"render_profile": "fast"}, "render_profile"), ({"pt_wait": "converge"}, "pt_wait"),
                            ({"pt_wait_stall_s": 0.5}, "pt_wait_stall_s"), ({"pt_wait_stall_s": True}, "pt_wait_stall_s"),
                            ({"pt_wait_stall_s": math.inf}, "pt_wait_stall_s"),
                            ({"render_profile": rp.PRODUCTION_V1}, "128 samples per pixel")):
        with pytest.raises(ValueError, match=message):
            rp.validate_capture_fields({**capture, **change})
    rp.validate_capture_fields({**capture, "render_profile": rp.PRODUCTION_V1, "pt_spp": rp.PRODUCTION_V1_SPP})


def test_exposure_record_is_read_only_after_its_manifest_and_bytes_match(published, tmp_path):
    """The real v3 record loads; a changed manifest or a changed record is refused before its values are used."""
    record = rp.load_exposure_record()
    assert record["document"] == published
    assert record["provenance"]["sha256"] == hashlib.sha256((V3 / rp.EXPOSURE_FILE).read_bytes()).hexdigest()
    assert record["provenance"]["manifest_sha256"] == rp.EXPOSURE_MANIFEST_SHA256
    copy = tmp_path / "v3"
    copy.mkdir()
    for name in (rp.EXPOSURE_FILE, rp.EXPOSURE_MANIFEST):
        shutil.copyfile(V3 / name, copy / name)
    assert rp.load_exposure_record(copy)["document"] == published
    edited = published | {"presets": {**published["presets"], "sunshield_backlit": {**published["presets"]["sunshield_backlit"], "exposure_time_s": 1.0}}}
    (copy / rp.EXPOSURE_FILE).write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(rp.RenderProfileError, match="its manifest row lists"):
        rp.load_exposure_record(copy)
    (copy / rp.EXPOSURE_MANIFEST).write_text("path,bytes,sha256\n", encoding="utf-8")
    with pytest.raises(rp.RenderProfileError, match="differs from the pinned"):
        rp.load_exposure_record(copy)
    with pytest.raises(rp.RenderProfileError, match="0 times"):
        rp.load_exposure_record(copy, manifest_sha256=hashlib.sha256(b"path,bytes,sha256\n").hexdigest())


def test_exposure_items_follow_the_record_and_refuse_uncalibrated_presets(published):
    """Every preset maps its six tonemap fields to their carb paths with the record's values and types."""
    for preset, entry in published["presets"].items():
        items = dict(rp.exposure_items(published, preset))
        assert items == {path: kind(entry[name]) for name, path, kind in rp.EXPOSURE_FIELDS}
        assert type(items["/rtx/post/tonemap/op"]) is int and type(items["/rtx/post/tonemap/enableSrgbToGamma"]) is bool
    entry = published["presets"]["sunshield_backlit"]
    for document, message in (
        (published, "no preset 'absent'"),
        ({**published, "presets_failed": {"sunshield_backlit": "clipped"}}, "as failed"),
        ({**published, "presets": {"sunshield_backlit": {**entry, "reached_band": False}}}, "not calibrated"),
        ({**published, "presets": {"sunshield_backlit": {**entry, "exposure_time_s": -1.0}}}, "exposure_time_s"),
        ({**published, "presets": {"sunshield_backlit": {**entry, "tonemap_op": 1.0}}}, "tonemap_op"),
    ):
        with pytest.raises(rp.RenderProfileError, match=message):
            rp.exposure_items(document, "absent" if document is published else "sunshield_backlit")


def test_lighting_preset_reads_the_selected_published_variant(published, tmp_path):
    """A wrapper that only selects a variant renders that published preset; with no selection the layer default holds."""
    preset = rp.lighting_preset(compose(tmp_path, SELECT_ONLY % "sunshield_backlit"), ENVIRONMENT)
    assert (preset["preset"], preset["variant_selection"]) == ("sunshield_backlit", "sunshield_backlit")
    assert preset["lights"] == [f"{ENVIRONMENT}/Sun", f"{ENVIRONMENT}/StarDome"]
    default = rp.lighting_preset(compose(tmp_path, ""), ENVIRONMENT)
    assert default["preset"] == "mirror_specular" and default["preset"] in published["presets"]


def test_lighting_preset_refuses_group3_l0_lighting(published, tmp_path):
    """Our L0 wrapper alters the Sun and adds six fills, so its frames are not any published preset."""
    with pytest.raises(rp.RenderProfileError, match="opinions outside the published scene") as refused:
        rp.lighting_preset(compose(tmp_path, l0_environment_block()), ENVIRONMENT)
    assert "InspectionFillPositiveZ" in str(refused.value) and f"{ENVIRONMENT}/Sun from anon:" in str(refused.value)


def test_lighting_preset_refuses_other_wrapper_opinions(published, tmp_path):
    """A renamed preset, a wrapper file's own light edit and a missing Environment are refused."""
    renamed = 'over "Environment"\n    {\n        custom string lighting:presetName = "sunshield_backlit"\n    }'
    with pytest.raises(rp.RenderProfileError, match="selects lighting variant 'mirror_specular'"):
        rp.lighting_preset(compose(tmp_path, renamed), ENVIRONMENT)
    sun = 'over "Environment"\n    {\n        over "Sun"\n        {\n            float inputs:intensity = 1\n        }\n    }'
    stage = compose(tmp_path, sun, as_file=True)
    with pytest.raises(rp.RenderProfileError, match="wrapper.usda"):
        rp.lighting_preset(stage, ENVIRONMENT, wrapper_paths=(tmp_path / "wrapper.usda",))
    with pytest.raises(rp.RenderProfileError, match="no lighting Environment prim"):
        rp.lighting_preset(stage, f"{MOUNT}/Absent")


def test_production_v1_resolves_applies_and_reads_back(published, tmp_path, monkeypatch):
    """The profile writes the preset's exposure on both renderers and G1-27's switches on PT, and refuses drift."""
    folder, digest = release(tmp_path)
    pinned = {"version_dir": folder, "manifest_sha256": digest}
    stage = compose(tmp_path, SELECT_ONLY % "sunshield_backlit", root=folder / rp.EXPOSURE_SCENE_ROOT)
    assert rp.resolve_render_profile(rp.LEGACY, stage=stage) is None
    profile = rp.resolve_render_profile(rp.PRODUCTION_V1, stage=stage, environment_path=ENVIRONMENT, pt_spp=rp.PRODUCTION_V1_SPP, **pinned)
    assert profile.record["scene_root"] == {"path": (folder / rp.EXPOSURE_SCENE_ROOT).as_posix(), "bytes": (folder / rp.EXPOSURE_SCENE_ROOT).stat().st_size,
                                            "sha256": sha256(folder / rp.EXPOSURE_SCENE_ROOT), "manifest_row": rp.EXPOSURE_SCENE_ROOT, "version_dir": folder.as_posix()}
    exposure = rp.exposure_items(published, "sunshield_backlit")
    assert profile.items["realtime"] == (*exposure, *rp.PRODUCTION_V1_SHARED)
    assert profile.items["pathtraced"] == (*exposure, *rp.PRODUCTION_V1_SHARED, *rp.PRODUCTION_V1_PATHTRACED)
    assert dict(profile.items["pathtraced"])["/rtx/pathtracing/fireflyFilter/enabled"] is False
    assert dict(profile.items["pathtraced"])["/rtx/pathtracing/optixDenoiser/enabled"] is True
    assert profile.record["exposure_record"]["preset"] == "sunshield_backlit"
    assert profile.record["exposure_record"]["preset_fields"]["exposure_time_s"] == published["presets"]["sunshield_backlit"]["exposure_time_s"]
    json.dumps(profile.record, allow_nan=False)
    settings = Settings({"/rtx/post/tonemap/exposureTime": 0.02})
    held = profile.apply(settings, "pathtraced")
    assert held == {path: value for path, value in profile.items["pathtraced"]} and settings["/rtx/post/histogram/enabled"] is False

    class Ignoring(Settings):
        def set(self, key, value):
            if key != "/rtx/post/tonemap/exposureTime":
                self[key] = value

    with pytest.raises(rp.RenderProfileError, match="exposureTime holds 0.02 against"):
        profile.apply(Ignoring({"/rtx/post/tonemap/exposureTime": 0.02}), "realtime")
    with pytest.raises(rp.RenderProfileError, match="no settings for renderer"):
        profile.apply(settings, "raster")
    for kwargs, message in (({"pt_spp": 64}, "128 samples"), ({"pt_spp": 128, "stage": None}, "no stage")):
        with pytest.raises(rp.RenderProfileError, match=message):
            rp.resolve_render_profile(rp.PRODUCTION_V1, **{"stage": stage, "environment_path": ENVIRONMENT, **pinned, **kwargs})
    l0 = compose(tmp_path, l0_environment_block(), root=folder / rp.EXPOSURE_SCENE_ROOT)
    with pytest.raises(rp.RenderProfileError, match="opinions outside"):
        rp.resolve_render_profile(rp.PRODUCTION_V1, stage=l0, environment_path=ENVIRONMENT, pt_spp=128, **pinned)
    monkeypatch.setenv("JWST_RENDER_PROFILE_READBACK_RTOL", "-1")
    with pytest.raises(ValueError, match="JWST_RENDER_PROFILE_READBACK_RTOL"):
        profile.apply(settings, "realtime")


def test_read_back_comparison_is_by_kind():
    """Switches accept 0/1, integers must be integral, floats sit within the tolerance and a missing value never matches."""
    assert rp.held_matches(False, False, 0) and rp.held_matches(1, True, 0) and not rp.held_matches(None, False, 0)
    assert not rp.held_matches(0.0, False, 0) and not rp.held_matches(2, True, 0)
    assert rp.held_matches(1.0, 1, 0) and not rp.held_matches(1.5, 1, 0) and not rp.held_matches(True, 1, 0)
    assert rp.held_matches(100.00001, 100.0, 1e-6) and not rp.held_matches(100.001, 100.0, 1e-6)
    assert not rp.held_matches("100", 100.0, 1e-6) and not rp.held_matches(math.nan, 100.0, 1e-6)


def test_every_profile_setting_is_restored_after_capture():
    """The display guard saves and restores every path production_v1 can write, so the overview keeps its own look."""
    written = {path for _name, path, _kind in rp.EXPOSURE_FIELDS}
    written |= {path for path, _value in (*rp.PRODUCTION_V1_SHARED, *rp.PRODUCTION_V1_PATHTRACED)}
    assert written <= set(RENDER_SETTINGS_TO_RESTORE) | set(CAPTURE_PROFILE_SETTINGS_TO_RESTORE)


def test_frame_progression_reads_only_a_count():
    """A frame_info dict yields its integer progression; anything else yields None rather than a guess."""
    assert rp.frame_progression({"progression": 128}) == 128 and rp.frame_progression({"progression": 64.0}) == 64
    for info in (None, {}, {"progression": None}, {"progression": True}, {"progression": math.nan}, ["progression"]):
        assert rp.frame_progression(info) is None


def test_production_v1_refuses_a_stage_that_is_not_the_published_jwst_v3_root(published, tmp_path):
    """Roman v3 ships the same lighting layer bytes with its own calibration, so only the v3 root's bytes name the target."""
    roman_layer = ROMAN_V3 / "layers" / LIGHTING_LAYER.name
    if not (roman_layer.is_file() and (ROMAN_V3 / rp.EXPOSURE_FILE).is_file()):
        pytest.skip(f"published Roman v3 files under {ROMAN_V3} are absent")
    roman = json.loads((ROMAN_V3 / rp.EXPOSURE_FILE).read_text(encoding="utf-8"))
    assert sha256(roman_layer) == sha256(LIGHTING_LAYER)
    assert roman["presets"]["mirror_specular"]["exposure_time_s"] != published["presets"]["mirror_specular"]["exposure_time_s"]
    kwargs = {"environment_path": ENVIRONMENT, "pt_spp": rp.PRODUCTION_V1_SPP}
    roman_root = tmp_path / "roman" / "roman_inspect_scene_v3.usda"
    roman_root.parent.mkdir()
    roman_root.write_text(ROOT_TEXT % roman_layer.as_posix(), encoding="utf-8")
    with pytest.raises(rp.RenderProfileError, match=f"uses no layer named {rp.EXPOSURE_SCENE_ROOT}"):
        rp.resolve_render_profile(rp.PRODUCTION_V1, stage=compose(tmp_path, "", root=roman_root), **kwargs)
    # a root that carries the v3 name but not the published v3 bytes is refused by the real manifest
    folder, digest = release(tmp_path, "renamed")
    with pytest.raises(rp.RenderProfileError, match="its manifest row lists"):
        rp.resolve_render_profile(rp.PRODUCTION_V1, stage=compose(tmp_path, "", root=folder / rp.EXPOSURE_SCENE_ROOT), **kwargs)
    # the release root matches its manifest, but its lighting comes from a layer outside the release folder
    outside, outside_digest = release(tmp_path, "outside", lighting=roman_layer)
    stage = compose(tmp_path, "", root=outside / rp.EXPOSURE_SCENE_ROOT)
    with pytest.raises(rp.RenderProfileError, match="outside the published version"):
        rp.resolve_render_profile(rp.PRODUCTION_V1, stage=stage, version_dir=outside, manifest_sha256=outside_digest, **kwargs)
    profile = rp.resolve_render_profile(rp.PRODUCTION_V1, stage=compose(tmp_path, "", root=folder / rp.EXPOSURE_SCENE_ROOT),
                                        version_dir=folder, manifest_sha256=digest, **kwargs)
    assert profile.record["lighting"]["preset"] == "mirror_specular" and profile.record["scene_root"]["version_dir"] == folder.as_posix()


def test_lighting_preset_sees_inactive_lights_and_lights_beside_the_environment(published, tmp_path):
    """A wrapper that deactivates the Sun or adds a light anywhere under the mount is refused; a light outside the mount is recorded."""
    inactive = 'over "Environment"\n    {\n        over "Sun" (active = false)\n        {\n        }\n    }'
    with pytest.raises(rp.RenderProfileError, match=f"{ENVIRONMENT}/Sun from anon:"):
        rp.lighting_preset(compose(tmp_path, inactive), ENVIRONMENT)
    dome = 'over "Environment"\n    {\n        over "StarDome" (active = false)\n        {\n        }\n    }'
    with pytest.raises(rp.RenderProfileError, match="StarDome from anon:"):
        rp.lighting_preset(compose(tmp_path, dome), ENVIRONMENT)
    extra = 'def DistantLight "ExtraFill"\n    {\n        float inputs:intensity = 30000\n    }'
    with pytest.raises(rp.RenderProfileError, match=f"{MOUNT}/ExtraFill from anon:"):
        rp.lighting_preset(compose(tmp_path, extra), ENVIRONMENT)
    stage = compose(tmp_path, SELECT_ONLY % "grazing_relief")
    stage.DefinePrim("/OutsideLight", "DistantLight")
    preset = rp.lighting_preset(stage, ENVIRONMENT)
    assert preset["preset"] == "grazing_relief" and preset["mount_lights"] == []
    assert preset["lights_outside_mount"] == [{"path": "/OutsideLight", "active": True}]


def test_profile_scene_must_be_a_jwst_composition():
    """The run-config check accepts the JWST modes and refuses the other targets; legacy renders anywhere."""
    for mode in ("jwst", "jwst_eval"):
        rp.validate_profile_scene(rp.PRODUCTION_V1, "group1", mode)
    for scene, mode in (("group1", "roman"), ("group1", "solar"), ("simple", "jwst"), ("group1", "jwstish"), ("group1", None)):
        with pytest.raises(ValueError, match="needs scene 'group1'"):
            rp.validate_profile_scene(rp.PRODUCTION_V1, scene, mode)
    rp.validate_profile_scene(rp.LEGACY, "simple", "roman")


def test_vehicle_lamps_take_only_their_profile_pins_and_body_pose(published, tmp_path):
    """Inspector lamps pass when the session pins exactly the profile inputs and poses them; any other edit is refused."""
    from pxr import Gf, Sdf, UsdGeom

    asset = tmp_path / "inspector_asset.usda"
    asset.write_text('#usda 1.0\n(\n    defaultPrim = "Inspector"\n)\n\ndef Xform "Inspector"\n{\n    def SphereLight "Lamp"\n    {\n        float inputs:intensity = 5000\n    }\n}\n', encoding="utf-8")
    body = SELECT_ONLY % "sunshield_backlit" + f'\n    def Xform "Inspector" (\n        prepend references = @{asset.as_posix()}@</Inspector>\n    )\n    {{\n    }}'
    stage = compose(tmp_path, body)
    path, vehicle = f"{MOUNT}/Inspector/Lamp", f"{MOUNT}/Inspector"
    pins = {path: {"inputs:intensity": 1.0, "photometric:power": 87951.390625}}
    lamp = stage.GetPrimAtPath(path)
    lamp.AddAppliedSchema("PhotometricAreaLightAPI")
    lamp.GetAttribute("inputs:intensity").Set(1.0)
    lamp.CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(87951.390625)
    UsdGeom.Imageable(lamp).MakeVisible()
    transform = UsdGeom.Xformable(lamp)
    transform.AddTransformOp(opSuffix="g3FlightPose").Set(Gf.Matrix4d(1.0))
    transform.SetResetXformStack(True)
    preset = rp.lighting_preset(stage, ENVIRONMENT, vehicle_path=vehicle, vehicle_lamp_inputs=pins)
    assert preset["preset"] == "sunshield_backlit" and preset["mount_lights"] == []
    [recorded] = preset["vehicle_lights"]
    assert recorded["path"] == path and recorded["visible"] and recorded["pinned"] == ["inputs:intensity", "photometric:power"]
    assert recorded["inputs"]["inputs:intensity"] == 1.0 and recorded["session_layers"] == [stage.GetRootLayer().identifier]
    with pytest.raises(rp.RenderProfileError, match="Lamp from anon:"):
        rp.lighting_preset(stage, ENVIRONMENT)
    with pytest.raises(rp.RenderProfileError, match=r"photometric:power.*beyond the pinned lamp inputs"):
        rp.lighting_preset(stage, ENVIRONMENT, vehicle_path=vehicle, vehicle_lamp_inputs={path: {"inputs:intensity": 1.0}})
    lamp.GetAttribute("inputs:intensity").Set(2.0)
    with pytest.raises(rp.RenderProfileError, match=r"input inputs:intensity reads 2.0, pinned 1.0"):
        rp.lighting_preset(stage, ENVIRONMENT, vehicle_path=vehicle, vehicle_lamp_inputs=pins)
    with pytest.raises(rp.RenderProfileError, match="not under the scene mount"):
        rp.lighting_preset(stage, ENVIRONMENT, vehicle_path="/Elsewhere/Inspector", vehicle_lamp_inputs=pins)
