"""Render profiles and the path-traced wait of the Group 2 capture, resolved without a running Kit.

`legacy` writes exactly the settings the capture wrote before profiles existed. `production_v1` adds the three
switches Group 1's G1-27 owner settled on 2026-10-21 (firefly filter off, OptiX denoiser on, 128 samples per pixel),
the candidate's auto exposure off, and the tonemap and exposure of the scene's active lighting preset from the
per-preset calibration published with JWST scene v3, which Group 1 still lists as open (evaluation_exposure). It
renders only a stage that composes the published JWST v3 root, identified by its bytes against the same version
manifest that holds the exposure record, so another target never renders at JWST's exposure. Every value a profile
writes is read back and a difference is refused. The path-traced wait is either the original three frame
notifications (`frames`) or those frames followed by a wait until the sensor viewport reports that accumulation
reached totalSpp (`converged`), bounded by a stall window. pxr is imported inside the functions that read a stage, so
run_config can import this module without Isaac.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path


# ========================================================================================================
# PROFILE AND WAIT NAMES, RUN-CONFIG DEFAULTS AND RANGES
# ========================================================================================================
LEGACY = "legacy"
PRODUCTION_V1 = "production_v1"
RENDER_PROFILES = (LEGACY, PRODUCTION_V1)
PT_WAIT_FRAMES = "frames"
PT_WAIT_CONVERGED = "converged"
PT_WAIT_MODES = (PT_WAIT_FRAMES, PT_WAIT_CONVERGED)
# Converged-wait stall window: no change in accumulated samples for this long fails the capture. Four times the slowest
# whole path-traced capture we measured (30.47 s under co-tenant load, job 26804, attempt r2p_20261027T014816Z_56b95db5).
PT_WAIT_STALL_S_DEFAULT = 120.0
PT_WAIT_STALL_S_RANGE = (1.0, 3600.0)
# Relative tolerance of a float read-back; JWST_RENDER_PROFILE_READBACK_RTOL overrides it.
READBACK_RTOL_DEFAULT = 1e-6

# omni.kit.hydra_texture 1.6.0 _hydra_texture.pyi types get_frame_info()['progression'] as uint without describing it;
# its meaning, the samples accumulated in the delivered frame, rests on omni.kit.viewport.window 109.0.2
# stats/__init__.py:357, which shows it under PathTracing as "<progression>/<totalSpp> spp".
PROGRESSION_KEY = "progression"
TOTAL_SPP_SETTING = "/rtx/pathtracing/totalSpp"
CLAMP_SPP_SETTING = "/rtx/pathtracing/clampSpp"


# ========================================================================================================
# PRODUCTION_V1: GROUP 1'S G1-27 CANDIDATE AND THE PUBLISHED EXPOSURE RECORD IT READS
# ========================================================================================================
# production_settings_v1.yaml settled_decisions: firefly filter, denoiser and sample count, by the G1-27 owner on
# 2026-10-21; its renderer.tone_mapping gives histogram false; its open_items keep evaluation_exposure open, as section 4
# of the G1-21 notice does, so the per-preset exposure below is the v3 release's calibration, not a settled value.
PRODUCTION_V1_SOURCES = (
    "/data/groups/digital_twin/config/render/production_settings_v1.yaml",
    "/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md",
    "/data/groups/digital_twin/docs/handoffs/notices/g1_27_render_lanes_notice.md",
)
PRODUCTION_V1_SPP = 128
# Path-traced settings of the candidate; paths verified in omni.rtx.settings.core 0.7.1 pt_widgets.py.
PRODUCTION_V1_PATHTRACED = (
    ("/rtx/pathtracing/fireflyFilter/enabled", False),
    ("/rtx/pathtracing/optixDenoiser/enabled", True),
)
# Auto exposure off (production_settings_v1.yaml renderer.tone_mapping.histogram), for both renderers of the pair.
PRODUCTION_V1_SHARED = (("/rtx/post/histogram/enabled", False),)
# Exposure record field -> carb setting and type; paths verified in omni.rtx.settings.core 0.7.1 post_widgets.py and
# matching Group 1's src/programs/exposure.py ExposureSettings.carb_items.
EXPOSURE_FIELDS = (
    ("tonemap_op", "/rtx/post/tonemap/op", int),
    ("film_iso", "/rtx/post/tonemap/filmIso", float),
    ("f_number", "/rtx/post/tonemap/fNumber", float),
    ("responsivity", "/rtx/post/tonemap/responsivity", float),
    ("srgb_to_gamma", "/rtx/post/tonemap/enableSrgbToGamma", bool),
    ("exposure_time_s", "/rtx/post/tonemap/exposureTime", float),
)
# JWST scene v3 by its version path, never through current/; the manifest digest is PUBLICATION.json manifest_sha256.
EXPOSURE_VERSION_DIR = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3")
EXPOSURE_FILE = "lighting_exposure_v1.json"
EXPOSURE_MANIFEST = "PUBLICATION_MANIFEST.csv"
EXPOSURE_MANIFEST_SHA256 = "24140f732b1d00246b3c2fb7c8c09f7d320b0d21d88c580bac9c07a0c783cd97"
EXPOSURE_SCHEMA = "lighting_exposure_v1"
# The release's root, which the composed stage must use with its manifest bytes (Roman v3 ships a byte-identical lighting
# layer with another calibration, so the lighting layer alone cannot name the target).
EXPOSURE_SCENE_ROOT = "jwst_inspect_scene_v3.usda"
# Run-config scene a profile renders: production_v1 needs the Group 1 source with a JWST composition (mode "jwst" or a
# "jwst_<variant>" wrapper); the stage check in resolve_render_profile is the authority, this only refuses a launch early.
PROFILE_SCENE_SOURCE = "group1"
PROFILE_TARGETS = {PRODUCTION_V1: "jwst"}

# The lighting preset is the Environment prim's lighting variant (v3 layers/lighting_presets_v1.usda).
ENVIRONMENT_CHILD = "Environment"
LIGHTING_VARIANT_SET = "lighting"
LIGHTING_PRESET_ATTRIBUTE = "lighting:presetName"
# A composition wrapper may select the lighting variant on the Environment prim and author nothing else there.
SELECTION_ONLY_INFO = frozenset({"specifier", "variantSelection"})
# Session opinions a vehicle lamp may carry: interface/group1/group1_inspector.py pins each Inspector lamp's inputs from
# the hash-pinned inspector_profile.json (with the photometric schema and visibility), and interface/isaac/isaac_lighting.py
# bind_pose moves it with the body through one transform op and a reset xform stack. Effective inputs must equal the pins.
VEHICLE_POSE_PROPERTY_PREFIX = "xformOp:"
VEHICLE_POSE_PROPERTIES = frozenset({"xformOpOrder", "visibility"})
VEHICLE_POSE_INFO = frozenset({"specifier", "apiSchemas"})
# Read and recorded for every vehicle lamp; the first present of the two brightness inputs is its calibrated output.
VEHICLE_LAMP_INPUTS = ("inputs:intensity", "photometric:power", "inputs:exposure", "inputs:color", "inputs:enableColorTemperature", "inputs:colorTemperature")


class RenderProfileError(RuntimeError):
    """A render profile cannot be resolved, applied or held exactly as declared."""


# ========================================================================================================
# RUN-CONFIG VALIDATION
# ========================================================================================================
def validate_capture_fields(capture: dict) -> None:
    """Check the capture section's profile, path-traced wait and stall window in place, refusing unknown names."""
    if capture.get("render_profile") not in RENDER_PROFILES:
        raise ValueError(f"capture.render_profile must be one of {list(RENDER_PROFILES)}, detected {capture.get('render_profile')!r}")
    if capture.get("pt_wait") not in PT_WAIT_MODES:
        raise ValueError(f"capture.pt_wait must be one of {list(PT_WAIT_MODES)}, detected {capture.get('pt_wait')!r}")
    stall = capture.get("pt_wait_stall_s")
    low, high = PT_WAIT_STALL_S_RANGE
    if isinstance(stall, bool) or not isinstance(stall, (int, float)) or not math.isfinite(stall) or not low <= stall <= high:
        raise ValueError(f"capture.pt_wait_stall_s must be a number of seconds between {low} and {high}, detected {stall!r}")
    capture["pt_wait_stall_s"] = float(stall)
    if capture["render_profile"] == PRODUCTION_V1 and capture.get("pt_spp") != PRODUCTION_V1_SPP:
        raise ValueError(f"capture.render_profile={PRODUCTION_V1!r} renders at {PRODUCTION_V1_SPP} samples per pixel (G1-27), detected capture.pt_spp={capture.get('pt_spp')!r}")


def validate_profile_scene(render_profile, scene, group1_scene_mode) -> None:
    """Refuse a non-legacy profile unless the run-config scene is a composition of the target its exposure was calibrated for."""
    target = PROFILE_TARGETS.get(render_profile)
    if render_profile == LEGACY or target is None:
        return
    mode = group1_scene_mode if isinstance(group1_scene_mode, str) else ""
    if scene != PROFILE_SCENE_SOURCE or not (mode == target or mode.startswith(f"{target}_")):
        raise ValueError(f"capture.render_profile={render_profile!r} renders at the exposure calibrated for the {target} scene v3 release, so it needs scene {PROFILE_SCENE_SOURCE!r} with group1_scene_mode {target!r} or '{target}_<variant>', detected scene={scene!r} group1_scene_mode={group1_scene_mode!r}")


def readback_rtol() -> float:
    """Return the float read-back tolerance named by JWST_RENDER_PROFILE_READBACK_RTOL, refusing a bad value."""
    text = os.environ.get("JWST_RENDER_PROFILE_READBACK_RTOL", "").strip()
    value = float(text) if text else READBACK_RTOL_DEFAULT
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"JWST_RENDER_PROFILE_READBACK_RTOL={text!r}; expected a finite non-negative number")
    return value


# ========================================================================================================
# THE PUBLISHED EXPOSURE RECORD, HELD TO ITS VERSION MANIFEST
# ========================================================================================================
def pinned_manifest(version_dir=EXPOSURE_VERSION_DIR, *, manifest_sha256=EXPOSURE_MANIFEST_SHA256) -> dict:
    """Read a published version's manifest after holding its bytes to the pinned digest, returning its path, digest and rows."""
    root = Path(version_dir)
    manifest_path = root / EXPOSURE_MANIFEST
    manifest_bytes = manifest_path.read_bytes()
    detected = hashlib.sha256(manifest_bytes).hexdigest()
    if detected != manifest_sha256:
        raise RenderProfileError(f"{manifest_path} sha256 {detected} differs from the pinned {manifest_sha256}")
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8"))))
    return {"root": root, "path": manifest_path, "sha256": detected, "rows": rows}


def manifest_row(manifest: dict, name: str) -> dict:
    """Return the one row a pinned manifest lists for NAME, refusing none or several."""
    rows = [row for row in manifest["rows"] if row.get("path") == name]
    if len(rows) != 1:
        raise RenderProfileError(f"{manifest['path']} lists {name} {len(rows)} times; expected exactly once")
    return rows[0]


def held_file(path: Path, row: dict) -> tuple[bytes, str]:
    """Read PATH and refuse it unless its byte count and sha256 equal its manifest ROW; return the bytes and digest."""
    data = Path(path).read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != row["sha256"] or str(len(data)) != row["bytes"]:
        raise RenderProfileError(f"{path} holds {len(data)} bytes sha256 {sha256}; its manifest row lists {row['bytes']} bytes sha256 {row['sha256']}")
    return data, sha256


def load_exposure_record(version_dir=EXPOSURE_VERSION_DIR, *, manifest_sha256=EXPOSURE_MANIFEST_SHA256, manifest=None) -> dict:
    """Read the exposure record of a published scene version after holding the manifest and the file to their digests."""
    manifest = manifest or pinned_manifest(version_dir, manifest_sha256=manifest_sha256)
    path = Path(version_dir) / EXPOSURE_FILE
    data, sha256 = held_file(path, manifest_row(manifest, EXPOSURE_FILE))
    document = json.loads(data.decode("utf-8"))
    if document.get("schema") != EXPOSURE_SCHEMA or not isinstance(document.get("presets"), dict):
        raise RenderProfileError(f"{path} declares schema {document.get('schema')!r} with presets {type(document.get('presets')).__name__}; expected {EXPOSURE_SCHEMA} with a presets object")
    provenance = {"path": path.as_posix(), "bytes": len(data), "sha256": sha256, "manifest_path": manifest["path"].as_posix(),
                  "manifest_sha256": manifest["sha256"], "schema": document["schema"], "run_id": document.get("run_id")}
    print(f"render_profile exposure_record path={path} bytes={len(data)} sha256={sha256[:16]} manifest_sha256={manifest['sha256'][:16]} presets={sorted(document['presets'])} run_id={document.get('run_id')}", flush=True)
    return {"document": document, "provenance": provenance}


def published_scene_root(stage, manifest: dict) -> dict:
    """Find the one layer of STAGE named EXPOSURE_SCENE_ROOT and hold its bytes to MANIFEST, so the rendered target is that release."""
    row = manifest_row(manifest, EXPOSURE_SCENE_ROOT)
    used = [layer for layer in stage.GetUsedLayers() if layer.realPath]
    candidates = sorted({os.path.realpath(layer.realPath) for layer in used if Path(layer.realPath).name == EXPOSURE_SCENE_ROOT})
    if not candidates:
        names = sorted({Path(layer.realPath).name for layer in used})
        raise RenderProfileError(f"the composed stage uses no layer named {EXPOSURE_SCENE_ROOT}; the exposure record of {manifest['root']} calibrates that release only, so another target would render at its exposure (stage layers {names[:12]})")
    if len(candidates) > 1:
        raise RenderProfileError(f"the composed stage uses {len(candidates)} layers named {EXPOSURE_SCENE_ROOT} ({candidates}); expected the one published root")
    path = Path(candidates[0])
    _data, sha256 = held_file(path, row)
    record = {"path": path.as_posix(), "bytes": int(row["bytes"]), "sha256": sha256, "manifest_row": EXPOSURE_SCENE_ROOT,
              "version_dir": path.parent.as_posix()}
    print(f"render_profile scene_root path={path} bytes={row['bytes']} sha256={sha256[:16]} manifest={manifest['path']}", flush=True)
    return record


def exposure_items(document: dict, preset: str) -> tuple:
    """Return the (carb path, value) exposure and tonemap items of one calibrated preset, refusing a missing or failed one."""
    presets = document.get("presets") or {}
    if preset not in presets:
        raise RenderProfileError(f"the exposure record has no preset {preset!r}; it lists {sorted(presets)}")
    if preset in (document.get("presets_failed") or {}):
        raise RenderProfileError(f"the exposure record lists preset {preset!r} as failed: {document['presets_failed'][preset]!r}")
    entry = presets[preset]
    if entry.get("reached_band") is not True:
        raise RenderProfileError(f"preset {preset!r} reached_band={entry.get('reached_band')!r}; its exposure is not calibrated")
    items = []
    for name, path, kind in EXPOSURE_FIELDS:
        value = entry.get(name)
        if kind is bool:
            valid = isinstance(value, bool)
        elif kind is int:
            valid = isinstance(value, int) and not isinstance(value, bool)
        else:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
        if not valid:
            raise RenderProfileError(f"preset {preset!r} field {name}={value!r} is not a valid {kind.__name__}")
        items.append((path, kind(value)))
    return tuple(items)


# ========================================================================================================
# THE ACTIVE LIGHTING PRESET OF THE COMPOSED STAGE
# ========================================================================================================
def lighting_preset(stage, environment_path: str, *, wrapper_paths=(), published_dir=None, vehicle_path: str = "",
                    vehicle_lamp_inputs=None) -> dict:
    """Read the active lighting preset under ENVIRONMENT_PATH and refuse lights under the scene mount that a wrapper altered.

    Every prim of the Environment subtree, inactive ones included, must take its opinions from the published scene's
    layers, inside PUBLISHED_DIR when given: an anonymous layer (a bound wrapper), the stage root or session layer, or
    a WRAPPER_PATHS file may only select the lighting variant on the Environment prim itself. Every other light under
    the scene mount (ENVIRONMENT_PATH's parent) must carry no opinion from those layers either. This refuses Group 3's
    L0 lighting (an altered Sun plus six fills) for production_v1. Lights outside the mount are recorded, not judged.
    Lights under VEHICLE_PATH are the Inspector's own lamps: a composing layer may only pin the inputs VEHICLE_LAMP_INPUTS
    names for that lamp (path to inputs, from the Inspector profile) and move it with the body; the effective inputs must
    equal those pins, and each lamp is recorded with its inputs, visibility and the layers that author it.
    """
    from pxr import Usd, UsdLux

    prim = stage.GetPrimAtPath(environment_path)
    if not prim or not prim.IsValid():
        raise RenderProfileError(f"no lighting Environment prim at {environment_path}")
    attribute = prim.GetAttribute(LIGHTING_PRESET_ATTRIBUTE)
    preset = attribute.Get() if attribute and attribute.HasAuthoredValue() else None
    if not isinstance(preset, str) or not preset:
        raise RenderProfileError(f"{environment_path} carries no {LIGHTING_PRESET_ATTRIBUTE}; the scene names no lighting preset")
    variant_sets = prim.GetVariantSets()
    selection = variant_sets.GetVariantSet(LIGHTING_VARIANT_SET).GetVariantSelection() if variant_sets.HasVariantSet(LIGHTING_VARIANT_SET) else ""
    if selection != preset:
        raise RenderProfileError(f"{environment_path} selects lighting variant {selection!r} but its {LIGHTING_PRESET_ATTRIBUTE} reads {preset!r}")
    excluded = {stage.GetRootLayer().identifier, stage.GetSessionLayer().identifier}
    wrappers = {os.path.realpath(str(path)) for path in wrapper_paths if path}
    published = os.path.realpath(str(published_dir)) if published_dir else None

    def composing(layer) -> bool:
        """Say whether LAYER belongs to the composition rather than to the published scene."""
        return layer.anonymous or layer.identifier in excluded or bool(layer.realPath and os.path.realpath(layer.realPath) in wrappers)

    foreign, layers = [], set()
    # PrimAllPrimsPredicate: a wrapper that deactivates the Sun or the StarDome must be seen, not skipped
    for node in Usd.PrimRange(prim, Usd.PrimAllPrimsPredicate):
        for spec in node.GetPrimStack():
            layer = spec.layer
            if not composing(layer):
                real = os.path.realpath(layer.realPath) if layer.realPath else layer.identifier
                if published and not _inside(published, real):
                    foreign.append(f"{node.GetPath()} from {layer.identifier} outside the published version {published}")
                layers.add(real)
                continue
            if node == prim and not spec.properties and not spec.nameChildren and set(spec.ListInfoKeys()) <= SELECTION_ONLY_INFO:
                continue
            foreign.append(f"{node.GetPath()} from {layer.identifier}")
    lights, mount_lights, other_lights, vehicle_lights = [], [], [], []
    mount = environment_path.rsplit("/", 1)[0] or "/"
    environment_prefix, mount_prefix = f"{environment_path}/", f"{mount.rstrip('/')}/"
    vehicle_prefix = f"{vehicle_path.rstrip('/')}/" if vehicle_path else None
    if vehicle_prefix and not vehicle_prefix.startswith(mount_prefix):
        raise RenderProfileError(f"vehicle path {vehicle_path} is not under the scene mount {mount}")
    for node in stage.Traverse(Usd.PrimAllPrimsPredicate):
        if not node.HasAPI(UsdLux.LightAPI):
            continue
        path = str(node.GetPath())
        if path.startswith(environment_prefix):
            lights.append(path)
        elif vehicle_prefix and path.startswith(vehicle_prefix):
            pinned = (vehicle_lamp_inputs or {}).get(path, {})
            session = [spec for spec in node.GetPrimStack() if composing(spec.layer)]
            foreign.extend(f"{path} from {spec.layer.identifier} ({_vehicle_opinion(spec, pinned)})" for spec in session if _vehicle_opinion(spec, pinned))
            lamp = _vehicle_lamp(node, session, pinned)
            foreign.extend(f"{path} input {name} reads {lamp['inputs'].get(name)!r}, pinned {value!r}" for name, value in pinned.items()
                           if not held_matches(lamp["inputs"].get(name), _json_value(value), readback_rtol()))
            vehicle_lights.append(lamp)
        elif path.startswith(mount_prefix):
            mount_lights.append({"path": path, "active": bool(node.IsActive())})
            foreign.extend(f"{path} from {spec.layer.identifier}" for spec in node.GetPrimStack() if composing(spec.layer))
        else:
            other_lights.append({"path": path, "active": bool(node.IsActive())})
    if foreign:
        raise RenderProfileError(f"the lighting under {mount} carries opinions outside the published scene ({len(foreign)}: {foreign[:8]}); preset {preset!r} is not the lighting being rendered")
    print(f"render_profile lighting preset={preset} environment={environment_path} lights={lights} mount_lights={[entry['path'] for entry in mount_lights]} vehicle_lamps={[(entry['path'], entry['visible'], entry['inputs'].get('photometric:power')) for entry in vehicle_lights]} lights_outside_mount={[entry['path'] for entry in other_lights]} layers={len(layers)} published_dir={published or 'unchecked'}", flush=True)
    return {"preset": preset, "variant_selection": selection, "environment_prim": environment_path,
            "preset_attribute": LIGHTING_PRESET_ATTRIBUTE, "lights": lights, "mount_lights": mount_lights,
            "vehicle_path": vehicle_path, "vehicle_lights": vehicle_lights, "lights_outside_mount": other_lights}


def _vehicle_opinion(spec, pinned) -> str:
    """Name what a composing-layer spec on a vehicle lamp authors beyond its pinned inputs and body pose, or return ''."""
    extra = [prop.name for prop in spec.properties
             if not (prop.name.startswith(VEHICLE_POSE_PROPERTY_PREFIX) or prop.name in VEHICLE_POSE_PROPERTIES or prop.name in pinned)]
    info = sorted(set(spec.ListInfoKeys()) - VEHICLE_POSE_INFO)
    children = list(spec.nameChildren.keys())
    if not (extra or info or children):
        return ""
    return f"authors {extra + info + children} beyond the pinned lamp inputs and body pose"


def _vehicle_lamp(node, session, pinned) -> dict:
    """Record one Inspector lamp: its pinned and brightness inputs, visibility, activation and the layers that author it."""
    from pxr import UsdGeom

    inputs = {}
    for name in dict.fromkeys((*VEHICLE_LAMP_INPUTS, *pinned)):
        attribute = node.GetAttribute(name)
        if attribute and attribute.HasAuthoredValue():
            inputs[name] = _json_value(attribute.Get())
    return {"path": str(node.GetPath()), "active": bool(node.IsActive()),
            "visible": UsdGeom.Imageable(node).ComputeVisibility() != UsdGeom.Tokens.invisible,
            "inputs": inputs, "pinned": sorted(pinned), "session_layers": [spec.layer.identifier for spec in session]}


# ========================================================================================================
# A RESOLVED PROFILE: ITS ITEMS PER RENDERER, APPLIED AND READ BACK
# ========================================================================================================
@dataclass(frozen=True)
class RenderProfile:
    """One resolved non-legacy profile: the settings each renderer of the pair writes and the frame.json provenance."""

    name: str
    items: dict
    record: dict = field(default_factory=dict)

    def apply(self, settings, renderer: str) -> dict:
        """Write RENDERER's items, read every one back and refuse a difference; return the read-back values."""
        if renderer not in self.items:
            raise RenderProfileError(f"profile {self.name} has no settings for renderer {renderer!r}; expected {sorted(self.items)}")
        rtol = readback_rtol()
        for path, value in self.items[renderer]:
            settings.set(path, value)
        held = {path: settings.get(path) for path, _value in self.items[renderer]}
        mismatches = [f"{path} holds {held[path]!r} against {value!r}" for path, value in self.items[renderer] if not held_matches(held[path], value, rtol)]
        if mismatches:
            raise RenderProfileError(f"profile {self.name} {renderer}: the renderer does not hold the declared settings: " + "; ".join(mismatches))
        return {path: _json_value(value) for path, value in held.items()}


def held_matches(held, declared, rtol: float) -> bool:
    """Compare a read-back with its declared value by kind: booleans and integers exactly, floats within RTOL."""
    if held is None:
        return False
    if isinstance(declared, bool):
        # carb may hand a switch back as 0 or 1; anything else, or a missing value, is not the switch we set
        return isinstance(held, (bool, int)) and held in (0, 1) and bool(held) is declared
    if isinstance(held, bool) or not isinstance(held, (int, float)):
        return False
    if isinstance(declared, int):
        return float(held).is_integer() and int(held) == declared
    return math.isfinite(float(held)) and math.isclose(float(held), declared, rel_tol=rtol, abs_tol=0.0)


def resolve_render_profile(name: str, *, stage=None, environment_path: str = "", wrapper_paths=(), pt_spp=None,
                           version_dir=EXPOSURE_VERSION_DIR, manifest_sha256=EXPOSURE_MANIFEST_SHA256, vehicle_path: str = "",
                           vehicle_lamp_inputs=None):
    """Return None for legacy, or the resolved production_v1 profile for the stage's active lighting preset.

    The stage must use the release root the exposure record calibrates (by its manifest bytes), and the lighting
    under the Environment prim must come from that release's own folder, so another target is refused.
    """
    if name == LEGACY:
        return None
    if name != PRODUCTION_V1:
        raise RenderProfileError(f"unknown render profile {name!r}; expected one of {list(RENDER_PROFILES)}")
    if pt_spp != PRODUCTION_V1_SPP:
        raise RenderProfileError(f"{PRODUCTION_V1} renders at {PRODUCTION_V1_SPP} samples per pixel, detected pt_spp={pt_spp!r}")
    if stage is None:
        raise RenderProfileError(f"{PRODUCTION_V1} reads the lighting preset from the composed stage; no stage was given")
    manifest = pinned_manifest(version_dir, manifest_sha256=manifest_sha256)
    scene_root = published_scene_root(stage, manifest)
    lighting = lighting_preset(stage, environment_path, wrapper_paths=wrapper_paths, published_dir=scene_root["version_dir"],
                               vehicle_path=vehicle_path, vehicle_lamp_inputs=vehicle_lamp_inputs)
    record = load_exposure_record(version_dir, manifest_sha256=manifest_sha256, manifest=manifest)
    exposure = exposure_items(record["document"], lighting["preset"])
    shared = (*exposure, *PRODUCTION_V1_SHARED)
    items = {"realtime": shared, "pathtraced": (*shared, *PRODUCTION_V1_PATHTRACED)}
    provenance = {
        "profile": PRODUCTION_V1, "sources": list(PRODUCTION_V1_SOURCES), "samples_per_pixel": PRODUCTION_V1_SPP,
        "scene_root": scene_root, "lighting": lighting, "exposure_record": {**record["provenance"], "preset": lighting["preset"],
                                                  "preset_fields": {name: _json_value(dict(exposure)[path]) for name, path, _kind in EXPOSURE_FIELDS}},
        "declared": {renderer: {path: _json_value(value) for path, value in pairs} for renderer, pairs in items.items()},
    }
    print(f"render_profile resolved profile={PRODUCTION_V1} preset={lighting['preset']} spp={PRODUCTION_V1_SPP} realtime_items={len(items['realtime'])} pathtraced_items={len(items['pathtraced'])} exposure_time_s={dict(exposure)['/rtx/post/tonemap/exposureTime']}", flush=True)
    return RenderProfile(PRODUCTION_V1, items, provenance)


def frame_progression(info):
    """Return the accumulated-sample count a frame_info dict reports, or None when it carries none."""
    if not isinstance(info, dict):
        return None
    value = info.get(PROGRESSION_KEY)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return int(value)


def _inside(directory: str, path: str) -> bool:
    """Say whether the absolute PATH lies inside the absolute DIRECTORY; a non-file identifier never does."""
    try:
        return os.path.commonpath([directory, path]) == directory
    except ValueError:
        return False


def _json_value(value):
    """Return a JSON-ready copy of a carb scalar."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)
