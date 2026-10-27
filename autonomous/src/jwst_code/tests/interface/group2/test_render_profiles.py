"""Tests corresponding to interface/group2/render_profiles.py.

The exposure record and the lighting layer are Group 1's published JWST v3 files, read in place; the stages are
composed with the installed pxr exactly as a flight mounts a wrapper, and Group 3's own L0 wrapper text is the case
production_v1 must refuse.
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


def compose(tmp_path, body: str, *, as_file=False):
    """Mount a wrapper holding BODY over a published root that sublayers the real v3 lighting layer."""
    from pxr import Sdf, Usd

    root = tmp_path / "published_root.usda"
    root.write_text(f'#usda 1.0\n(\n    defaultPrim = "World"\n    subLayers = [\n        @{LIGHTING_LAYER.as_posix()}@\n    ]\n)\n', encoding="utf-8")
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
    stage = compose(tmp_path, SELECT_ONLY % "sunshield_backlit")
    assert rp.resolve_render_profile(rp.LEGACY, stage=stage) is None
    profile = rp.resolve_render_profile(rp.PRODUCTION_V1, stage=stage, environment_path=ENVIRONMENT, pt_spp=rp.PRODUCTION_V1_SPP)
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
            rp.resolve_render_profile(rp.PRODUCTION_V1, **{"stage": stage, "environment_path": ENVIRONMENT, **kwargs})
    with pytest.raises(rp.RenderProfileError, match="opinions outside"):
        rp.resolve_render_profile(rp.PRODUCTION_V1, stage=compose(tmp_path, l0_environment_block()), environment_path=ENVIRONMENT, pt_spp=128)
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
