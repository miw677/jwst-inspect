"""We compose one Group 1 scene mode in memory through the flights' own load_scene path and report what it composes.

pxr only: no Kit and no GPU, so it runs as a CPU job. The report names the composition errors, the lighting the mode
selects (variant, preset and every light under Environment), the authored zones and mission origin, the target prims,
semantic labels and survey triangles, the Inspector and both cameras, the colour space of every asset input, and the
published versions read in place. Two modes compare section by section, which is how we show that the JWST evaluation
mode changes lighting and materials and nothing a flight reads.

    python -m interface.group1.scene_composition --scene-mode jwst_eval --compare jwst \
        --require-equal zones geometry inspector [--output PATH]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

from interface.group1.group1_adapter import GROUP1_SCENE_FILES, GROUP1_SCENE_MODES

SCHEMA = "jwst-scene-composition-v1"
SECTIONS = ("lighting", "zones", "geometry", "inspector", "materials", "provenance")
# Lights live under this child of the mount; geometry, labels and materials are read outside it.
LIGHTING_SUBTREE = "Environment"
INSPECTOR_SUBTREE = "Inspector"
FILL_PREFIX = "InspectionFill"
LIGHT_ATTRIBUTES = ("inputs:intensity", "inputs:exposure", "inputs:angle", "inputs:color", "inputs:diffuse",
                    "inputs:specular", "inputs:normalize", "inputs:enableColorTemperature", "photometric:power",
                    "visibleInPrimaryRay", "xformOp:orient", "xformOp:rotateXYZ")
CAMERA_ATTRIBUTES = ("focalLength", "focusDistance", "horizontalAperture", "verticalAperture", "clippingRange",
                     "exposure", "fStop", "xformOp:translate", "xformOp:rotateXYZ", "xformOpOrder")
ZONE_FIELDS = ("mission_origin_m", "keepout_m", "standoff_m", "outer_range_m", "mirror_survey_m", "sunshield_survey_m",
               "visual_target_center_m")
UNSET_COLOR_SPACE = "unset"
_ABSENT = object()


def describe_scene(scene_mode: str) -> dict:
    """We compose SCENE_MODE in an in-memory stage exactly as a flight mounts it and return its report."""
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.isaac.isaac_scene_loader import DEFAULT_SIMPLE_SCENE_USD, MOUNT_PRIM, load_scene

    started = time.monotonic()
    entry = Path(GROUP1_SCENE_FILES[scene_mode])
    print(f"scene_composition start scene_mode={scene_mode} entry={entry} pxr={'.'.join(map(str, Usd.GetVersion()))} "
          f"python={sys.version.split()[0]}", flush=True)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    loaded = load_scene(stage, scene_source="group1", simple_scene_usd_path=DEFAULT_SIMPLE_SCENE_USD,
                        group1_scene_usd_path="", target_usd_path=None, mission=FreeFlyerConfig(),
                        group1_scene_mode=scene_mode)
    contract = loaded.source_metadata
    print(f"scene_composition composed scene_mode={scene_mode} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    mount = stage.GetPrimAtPath(MOUNT_PRIM)

    def relative(prim) -> str:
        """We name a prim by its path below the mount."""
        return str(prim.GetPath()).removeprefix(MOUNT_PRIM + "/")

    environment = stage.GetPrimAtPath(f"{MOUNT_PRIM}/{LIGHTING_SUBTREE}")
    variant_sets = environment.GetVariantSets() if environment else None
    lights, outside, fills = {}, [], []
    for prim in Usd.PrimRange(mount):
        name = relative(prim)
        if prim.GetName().startswith(FILL_PREFIX):
            fills.append(name)
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        if name.split("/")[0] == LIGHTING_SUBTREE:
            lights[name] = {"type": prim.GetTypeName(), **_attributes(prim, LIGHT_ATTRIBUTES)}
        elif name.split("/")[0] != INSPECTOR_SUBTREE:
            outside.append(name)
    lighting = {
        "variant_selection": (variant_sets.GetVariantSelection("lighting")
                              if variant_sets is not None and variant_sets.HasVariantSet("lighting") else None),
        "preset_name": _plain(environment.GetAttribute("lighting:presetName").Get()) if environment else None,
        "sun_direction": _plain(environment.GetAttribute("lighting:sunDirection").Get()) if environment else None,
        "environment_lights": lights, "inspection_fills": sorted(fills), "lights_outside_environment": sorted(outside),
    }

    paths, labels, classes, color_spaces, raw_inputs = [], [], {}, {}, []
    for prim in Usd.PrimRange(mount):
        name = relative(prim)
        if prim == mount or name.split("/")[0] == LIGHTING_SUBTREE:
            continue
        paths.append(name)
        label = prim.GetAttribute("semantic:class")
        if label and label.HasAuthoredValue():
            labels.append([name, label.Get()])
            classes[label.Get()] = classes.get(label.Get(), 0) + 1
        for attribute in prim.GetAttributes():
            if attribute.GetTypeName() != Sdf.ValueTypeNames.Asset or not attribute.HasAuthoredValue():
                continue
            space = str(attribute.GetColorSpace()) or UNSET_COLOR_SPACE
            color_spaces[space] = color_spaces.get(space, 0) + 1
            if space == "raw":
                raw_inputs.append(f"{name}.{attribute.GetName()}")
    survey = loaded.survey_geometry
    triangles = survey.visibility.triangles
    import numpy as np

    geometry = {
        "prim_count": len(paths), "prims_sha256": _digest(sorted(paths)),
        "labelled_prims": len(labels), "semantic_labels_sha256": _digest(sorted(labels)),
        "semantic_class_counts": dict(sorted(classes.items())),
        "survey_vertex_count": int(np.asarray(triangles).reshape(-1, 3).shape[0]),
        "survey_triangles_sha256": hashlib.sha256(np.ascontiguousarray(triangles).tobytes()).hexdigest(),
        "survey_mesh_spans_sha256": _digest(survey.provenance["triangle_spans"]),
        "survey_registry_sha256": survey.provenance["registry_sha256"],
        "survey_target": survey.provenance["target"],
    }
    zones = {field: _plain(contract[field]) for field in ZONE_FIELDS}
    zones.update(mission_keepout_m=loaded.mission.keepout_m, mission_standoff_m=loaded.mission.standoff_m,
                 mission_max_range_m=loaded.mission.max_range_m)

    inspector_prim = stage.GetPrimAtPath(f"{MOUNT_PRIM}/{INSPECTOR_SUBTREE}")
    lamps = {relative(prim): {"type": prim.GetTypeName(), **_attributes(prim, LIGHT_ATTRIBUTES)}
             for prim in Usd.PrimRange(inspector_prim) if prim.HasAPI(UsdLux.LightAPI)}
    inspector = {
        "rigid_body": bool(inspector_prim and inspector_prim.HasAPI(UsdPhysics.RigidBodyAPI)),
        "asset_usd": contract["inspector"]["asset_usd"], "profile": contract["inspector"]["profile"],
        "mass_kg": contract["inspector"]["mass_kg"], "lamps": lamps,
        "inspection_camera": _attributes(stage.GetPrimAtPath(loaded.inspection_camera_prim), CAMERA_ATTRIBUTES),
        "overview_camera": _attributes(stage.GetPrimAtPath(loaded.overview_camera_prim), CAMERA_ATTRIBUTES),
    }
    materials = {"asset_inputs_by_color_space": dict(sorted(color_spaces.items())), "raw_inputs": sorted(raw_inputs)}
    errors = [str(error.GetMessage()) if hasattr(error, "GetMessage") else str(error)
              for error in stage.GetCompositionErrors()]
    provenance = {
        "source_usd": loaded.source_usd, "source_usd_sha256": hashlib.sha256(Path(loaded.source_usd).read_bytes()).hexdigest(),
        "survey_asset": survey.provenance["asset"], "survey_registry": survey.provenance["registry"],
        "runtime_assets_manifest_sha256": contract["runtime_assets"]["manifest_sha256"],
        "published_assets": contract.get("published_assets"),
    }
    report = {"schema": SCHEMA, "scene_mode": scene_mode, "composition_errors": errors, "lighting": lighting,
              "zones": zones, "geometry": geometry, "inspector": inspector, "materials": materials,
              "provenance": provenance}
    sun = lights.get(f"{LIGHTING_SUBTREE}/Sun", {}).get("inputs:intensity")
    print(f"scene_composition done scene_mode={scene_mode} composition_errors={len(errors)} "
          f"lighting_variant={lighting['variant_selection']} preset={lighting['preset_name']} sun_intensity={sun} "
          f"environment_lights={len(lights)} inspection_fills={len(fills)} keepout_m={zones['keepout_m']} "
          f"standoff_m={zones['standoff_m']} outer_range_m={zones['outer_range_m']} prims={len(paths)} "
          f"labelled_prims={len(labels)} survey_triangles_sha256={geometry['survey_triangles_sha256'][:16]} "
          f"raw_color_space_inputs={len(raw_inputs)} published={sorted((provenance['published_assets'] or {}).get('entries', {}))} "
          f"elapsed_s={time.monotonic() - started:.1f}", flush=True)
    return report


def compare_reports(first: dict, second: dict) -> dict:
    """We flatten both reports section by section and list every key whose value differs or exists in one only."""
    result = {}
    for section in SECTIONS:
        left, right = _flatten(first.get(section)), _flatten(second.get(section))
        differing = [key for key in sorted(set(left) | set(right)) if left.get(key, _ABSENT) != right.get(key, _ABSENT)]
        result[section] = {"equal": not differing, "differing": differing}
    return result


def _attributes(prim, names) -> dict:
    """We read the named attributes a prim holds a value for, as JSON values."""
    if not prim:
        return {}
    values = {}
    for name in names:
        attribute = prim.GetAttribute(name)
        if attribute and attribute.HasValue():
            values[name] = _plain(attribute.Get())
    return values


def _plain(value):
    """We turn pxr values (vectors, quaternions, arrays, tokens, asset paths) into JSON values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "GetReal") and hasattr(value, "GetImaginary"):
        return [float(value.GetReal()), *(float(part) for part in value.GetImaginary())]
    if hasattr(value, "path") and not isinstance(value, (list, tuple)):
        return str(value.path)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    try:
        return [_plain(item) for item in value]
    except TypeError:
        return str(value)


def _flatten(value, prefix="") -> dict:
    """We flatten nested dicts into dotted keys, keeping lists and scalars as leaf values."""
    if not isinstance(value, dict):
        return {prefix: value} if prefix else {}
    flat = {}
    for key, item in value.items():
        flat.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)) if isinstance(item, dict) and item
                    else {f"{prefix}.{key}" if prefix else str(key): item})
    return flat


def _digest(value) -> str:
    """We hash a JSON value in canonical form."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_atomic(path: Path, document: dict) -> None:
    """We write through a temporary file beside PATH and replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None) -> int:
    """We report one mode, optionally compare it with another, and fail on composition errors or a required difference."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene-mode", choices=GROUP1_SCENE_MODES, required=True)
    parser.add_argument("--compare", choices=GROUP1_SCENE_MODES, default=None)
    parser.add_argument("--require-equal", nargs="*", choices=SECTIONS, default=[],
                        help="sections that must be equal between the two modes; exit 1 otherwise")
    parser.add_argument("--output", default="", help="write the reports and the comparison as JSON")
    args = parser.parse_args(argv)
    if args.require_equal and not args.compare:
        parser.error("--require-equal needs --compare")
    started = time.monotonic()
    reports = {args.scene_mode: describe_scene(args.scene_mode)}
    document = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(), "reports": reports}
    failures = []
    if args.compare:
        reports[args.compare] = describe_scene(args.compare)
        comparison = compare_reports(reports[args.scene_mode], reports[args.compare])
        document["comparison"] = {"modes": [args.scene_mode, args.compare], "sections": comparison}
        for section, verdict in comparison.items():
            print(f"scene_composition compare {args.scene_mode} vs {args.compare} section={section} "
                  f"equal={verdict['equal']} differing={verdict['differing']}", flush=True)
        failures += [f"section {section} differs" for section in args.require_equal if not comparison[section]["equal"]]
    failures += [f"{mode} has {len(report['composition_errors'])} composition error(s)"
                 for mode, report in reports.items() if report["composition_errors"]]
    if args.output:
        _write_atomic(Path(args.output), document)
        print(f"scene_composition wrote {args.output} bytes={Path(args.output).stat().st_size}", flush=True)
    print(f"scene_composition verdict={'fail' if failures else 'pass'} failures={failures} "
          f"required_equal={args.require_equal} elapsed_s={time.monotonic() - started:.1f}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
