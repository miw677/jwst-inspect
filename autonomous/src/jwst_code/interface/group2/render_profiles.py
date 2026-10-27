"""Render profiles and the path-traced wait of the Group 2 capture, resolved without a running Kit.

`legacy` writes exactly the settings the capture wrote before profiles existed. `production_v1` adds Group 1's
G1-27 production candidate (firefly filter off, OptiX denoiser on, 128 samples per pixel) and the calibrated exposure
and tonemap of the scene's active lighting preset, read at run time from Group 1's published exposure record, whose
bytes we hold to its version manifest. Every value a profile writes is read back and a difference is refused.
The path-traced wait is either the original three frame notifications (`frames`) or those frames followed by a wait
until the sensor viewport reports that accumulation reached totalSpp (`converged`), bounded by a stall window.
pxr is imported inside the functions that read a stage, so run_config can import this module without Isaac.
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

# omni.kit.hydra_texture 1.6.0 get_frame_info documents 'progression' as the samples accumulated in the delivered frame;
# omni.kit.viewport.window 109.0.2 stats/__init__.py:357 shows it as "PathTracing: <progression>/<totalSpp> spp".
PROGRESSION_KEY = "progression"
TOTAL_SPP_SETTING = "/rtx/pathtracing/totalSpp"
CLAMP_SPP_SETTING = "/rtx/pathtracing/clampSpp"


# ========================================================================================================
# PRODUCTION_V1: GROUP 1'S G1-27 CANDIDATE AND THE PUBLISHED EXPOSURE RECORD IT READS
# ========================================================================================================
# Settled by the G1-27 owner on 2026-10-21 (/data/groups/digital_twin/config/render/production_settings_v1.yaml,
# settled_decisions; docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md section 4).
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

# The lighting preset is the Environment prim's lighting variant (v3 layers/lighting_presets_v1.usda).
ENVIRONMENT_CHILD = "Environment"
LIGHTING_VARIANT_SET = "lighting"
LIGHTING_PRESET_ATTRIBUTE = "lighting:presetName"
# A composition wrapper may select the lighting variant on the Environment prim and author nothing else there.
SELECTION_ONLY_INFO = frozenset({"specifier", "variantSelection"})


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
def load_exposure_record(version_dir=EXPOSURE_VERSION_DIR, *, manifest_sha256=EXPOSURE_MANIFEST_SHA256) -> dict:
    """Read the exposure record of a published scene version after holding the manifest and the file to their digests."""
    root = Path(version_dir)
    manifest_path = root / EXPOSURE_MANIFEST
    manifest_bytes = manifest_path.read_bytes()
    detected = hashlib.sha256(manifest_bytes).hexdigest()
    if detected != manifest_sha256:
        raise RenderProfileError(f"{manifest_path} sha256 {detected} differs from the pinned {manifest_sha256}")
    rows = [row for row in csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8"))) if row.get("path") == EXPOSURE_FILE]
    if len(rows) != 1:
        raise RenderProfileError(f"{manifest_path} lists {EXPOSURE_FILE} {len(rows)} times; expected exactly once")
    path = root / EXPOSURE_FILE
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != rows[0]["sha256"] or str(len(data)) != rows[0]["bytes"]:
        raise RenderProfileError(f"{path} holds {len(data)} bytes sha256 {sha256}; its manifest row lists {rows[0]['bytes']} bytes sha256 {rows[0]['sha256']}")
    document = json.loads(data.decode("utf-8"))
    if document.get("schema") != EXPOSURE_SCHEMA or not isinstance(document.get("presets"), dict):
        raise RenderProfileError(f"{path} declares schema {document.get('schema')!r} with presets {type(document.get('presets')).__name__}; expected {EXPOSURE_SCHEMA} with a presets object")
    provenance = {"path": path.as_posix(), "bytes": len(data), "sha256": sha256, "manifest_path": manifest_path.as_posix(),
                  "manifest_sha256": detected, "schema": document["schema"], "run_id": document.get("run_id")}
    print(f"render_profile exposure_record path={path} bytes={len(data)} sha256={sha256[:16]} manifest_sha256={detected[:16]} presets={sorted(document['presets'])} run_id={document.get('run_id')}", flush=True)
    return {"document": document, "provenance": provenance}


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
def lighting_preset(stage, environment_path: str, *, wrapper_paths=()) -> dict:
    """Read the active lighting preset under ENVIRONMENT_PATH and refuse lights a composition wrapper authored or altered.

    Opinions on the Environment subtree must come from the published scene's layers: an anonymous layer (a bound
    wrapper), the stage root or session layer, or a WRAPPER_PATHS file may only select the lighting variant on the
    Environment prim itself. This refuses Group 3's L0 lighting (an altered Sun plus six fills) for production_v1.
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
    foreign, layers = [], set()
    for node in Usd.PrimRange(prim):
        for spec in node.GetPrimStack():
            layer = spec.layer
            outside = layer.anonymous or layer.identifier in excluded or (layer.realPath and os.path.realpath(layer.realPath) in wrappers)
            if not outside:
                layers.add(layer.realPath or layer.identifier)
                continue
            if node == prim and not spec.properties and not spec.nameChildren and set(spec.ListInfoKeys()) <= SELECTION_ONLY_INFO:
                continue
            foreign.append(f"{node.GetPath()} from {layer.identifier}")
    if foreign:
        raise RenderProfileError(f"the lighting under {environment_path} carries opinions outside the published scene ({len(foreign)}: {foreign[:8]}); preset {preset!r} is not the lighting being rendered")
    lights = [str(node.GetPath()) for node in Usd.PrimRange(prim) if node.HasAPI(UsdLux.LightAPI)]
    print(f"render_profile lighting preset={preset} environment={environment_path} lights={lights} layers={len(layers)}", flush=True)
    return {"preset": preset, "variant_selection": selection, "environment_prim": environment_path,
            "preset_attribute": LIGHTING_PRESET_ATTRIBUTE, "lights": lights}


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
                           version_dir=EXPOSURE_VERSION_DIR, manifest_sha256=EXPOSURE_MANIFEST_SHA256):
    """Return None for legacy, or the resolved production_v1 profile for the stage's active lighting preset."""
    if name == LEGACY:
        return None
    if name != PRODUCTION_V1:
        raise RenderProfileError(f"unknown render profile {name!r}; expected one of {list(RENDER_PROFILES)}")
    if pt_spp != PRODUCTION_V1_SPP:
        raise RenderProfileError(f"{PRODUCTION_V1} renders at {PRODUCTION_V1_SPP} samples per pixel, detected pt_spp={pt_spp!r}")
    if stage is None:
        raise RenderProfileError(f"{PRODUCTION_V1} reads the lighting preset from the composed stage; no stage was given")
    lighting = lighting_preset(stage, environment_path, wrapper_paths=wrapper_paths)
    record = load_exposure_record(version_dir, manifest_sha256=manifest_sha256)
    exposure = exposure_items(record["document"], lighting["preset"])
    shared = (*exposure, *PRODUCTION_V1_SHARED)
    items = {"realtime": shared, "pathtraced": (*shared, *PRODUCTION_V1_PATHTRACED)}
    provenance = {
        "profile": PRODUCTION_V1, "sources": list(PRODUCTION_V1_SOURCES), "samples_per_pixel": PRODUCTION_V1_SPP,
        "lighting": lighting, "exposure_record": {**record["provenance"], "preset": lighting["preset"],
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


def _json_value(value):
    """Return a JSON-ready copy of a carb scalar."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)
