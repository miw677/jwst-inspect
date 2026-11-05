"""Build inspector_microsat_v2: the VERITAS H exterior rebuilt on the preserved engineering skeleton, with materials, semantic labels, engineering v3, contract checks and an adapter manifest the observatory demo composes."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils

from observatory import inspector_geometry as ig
from observatory import inspector_materials as imat
from observatory import veritas_asset
from programs.semantics import author_labels

MANIFEST_SCHEMA = "observatory-veritas-adapter-v1"
BUILD_SCHEMA = "inspector-microsat-build-v2"
BUILD_SCHEMA_PAYLOAD = "inspector-microsat-build-v3"
BUILD_SCHEMA_BRAKING = "inspector-microsat-build-v4"
PAYLOAD_PREFIX = "PayloadV3/"
ROOT = Path(__file__).resolve().parents[2]
NUMERIC_TOLERANCE = float(os.environ.get("OBS_INSPECTOR_ENGINEERING_TOLERANCE", "1e-9"))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def knob_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else float(default)


def knob_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def atomic_json(path: Path, payload: Any) -> Path:
    temporary = path.with_suffix(path.suffix + ".tmp")
    # a non-finite number is not JSON; its consumers checkpoint with allow_nan off, so it is refused here where it is made
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def build_identity(source_usdz: Path, specification: Path, design: Path, materials: Path, payload: dict[str, Path] | None = None) -> str:
    """Immutable identity of every input that changes the asset: sources, configs, the payload's design and published record, builder modules, overrides and library versions."""
    digest = hashlib.sha256()
    braking = (payload or {}).get("braking")
    for path in (source_usdz, specification, design, materials, *((payload["design"], payload["engineering"]) if payload else ()), *((braking,) if braking else ())):
        digest.update(sha256(path).encode())
    modules = (ig.__file__, imat.__file__, veritas_asset.__file__, __file__, str(ROOT / "src/observatory/inspector_mesh.py"), *((str(ROOT / "src/observatory/inspector_payload_v3.py"),) if payload else ()), *((str(ROOT / "src/observatory/braking_design.py"),) if braking else ()))
    for module in modules:
        digest.update(sha256(Path(module)).encode())
    for key in sorted(k for k in os.environ if k.startswith("OBS_INSPECTOR_") or k.startswith("OBS_VERITAS_") or k == "DT_SEED"):
        digest.update(f"{key}={os.environ[key]}".encode())
    digest.update(f"python={platform.python_version()} usd={Usd.GetVersion()} numpy={np.__version__} pillow={PIL.__version__}".encode())
    return digest.hexdigest()


def compare_numeric(a: Any, b: Any, path: str, tolerance: float, diffs: list[str]) -> None:
    """Recursively compare two JSON-like records numerically."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                diffs.append(f"{path}.{key}: present in one record only")
            else:
                compare_numeric(a[key], b[key], f"{path}.{key}", tolerance, diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            compare_numeric(x, y, f"{path}[{i}]", tolerance, diffs)
    elif isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool):
        if abs(float(a) - float(b)) > tolerance * max(1.0, abs(float(a))):
            diffs.append(f"{path}: {a} vs {b}")
    elif a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")


def author_floodlight_sources(stage: Usd.Stage, root: str, design: dict[str, Any], lamps: dict[str, dict[str, Any]]) -> list[str]:
    """One point SphereLight per lamp at the aperture in front of its cover glass, carried by the tilting head, shaped to the design cone at the colour temperature, carrying the beam flux the LEDs send through the glass and reflector."""
    from pxr import UsdLux

    flood = design["floodlights"]
    photometry = ig.floodlight_photometry(design)
    flux_lm = float(photometry["beam_flux_lm"])
    aperture = float(flood["head"]["aperture_radius_m"])
    cone = float(flood["cone_half_angle_deg"])
    # the scene's lights are photometric (the Sun carries PhotometricAreaLightAPI illuminance at one astronomical unit), so each lamp declares its luminous power in lumens the same way;
    # a point sphere light keeps the inverse square on the kilometre world, where a disk light does not (tools/observatory/probe_lamp_authoring.py, config/observatory/photometric_units.json)
    scale = float(knob_float("OBS_INSPECTOR_FLOODLIGHT_INTENSITY_SCALE", 1.0))
    paths = []
    for name, lamp in lamps.items():
        path = f"{root}/{lamp['tilt_prim']}/Light"
        light = UsdLux.SphereLight.Define(stage, path)
        light.CreateRadiusAttr(aperture)
        light.CreateTreatAsPointAttr(True)
        light.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI"]))
        light.GetPrim().CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int).Set(2505)
        light.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(flux_lm * scale)
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(float(flood["colour_temperature_k"]))
        light.CreateNormalizeAttr(True)
        shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
        shaping.CreateShapingConeAngleAttr(cone)
        shaping.CreateShapingConeSoftnessAttr(float(knob_float("OBS_INSPECTOR_FLOODLIGHT_CONE_SOFTNESS", 0.3)))
        xform = UsdGeom.Xformable(light)
        parent_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(f"{root}/{lamp['tilt_prim']}"))
        local = Gf.Matrix4d(parent_world).GetInverse().Transform(Gf.Vec3d(*lamp["lens_centre_body_m"]))
        # a shaped UsdLux light emits along its local -Z; the beam is body +Y, read in the head's parent frame (the left arm's frame is turned half a turn about Z)
        beam_local = Gf.Matrix4d(parent_world).GetInverse().TransformDir(Gf.Vec3d(*lamp["beam_axis_body"])).GetNormalized()
        xform.ClearXformOpOrder()
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(local))
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), beam_local).GetQuat())
        emitted = np.array(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(light.GetPrim()).TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)))
        if not np.allclose(emitted / np.linalg.norm(emitted), lamp["beam_axis_body"], atol=1e-9):
            raise ValueError(f"floodlight {name} emits toward {emitted.round(6).tolist()}, not its beam axis {lamp['beam_axis_body']}")
        light.GetPrim().CreateAttribute("inspector:luminousFluxLm", Sdf.ValueTypeNames.Double).Set(flux_lm)
        light.GetPrim().CreateAttribute("inspector:electricalPowerW", Sdf.ValueTypeNames.Double).Set(float(photometry["electrical_power_w"]))
        light.GetPrim().CreateAttribute("inspector:lamp", Sdf.ValueTypeNames.Token).Set(name)
        light.GetPrim().SetActive(bool(knob_int("OBS_INSPECTOR_FLOODLIGHTS_ON", 1)))
        paths.append(path)
    return paths


def engineering_specification_v4(spec: dict[str, Any], design: dict[str, Any], skeleton: Any, lamps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The v3 mass specification plus one lump per rear array and per floodlight, each with a declared basis, so the engineering derivation counts the new components."""
    import copy

    out = copy.deepcopy(spec)
    lumps = out["mass_model"]["lumps"]
    rear = design["rear_arrays"]
    areal = float(rear["areal_density_kg_m2"]["value"])
    y_centre = float(skeleton.root_bounds[0][1] - rear["standoff_m"] - rear["thickness_m"] / 2)
    inner, outer = float(rear["inner_half_width_m"]), float(rear["outer_half_width_m"])
    z_in, z_out = float(rear["z_inner_m"]), float(rear["z_outer_m"])
    area = (inner + outer) * (z_out - z_in)
    for name, sign in (("rear_array_upper", 1.0), ("rear_array_lower", -1.0)):
        lumps.append(
            {
                "name": name,
                "mass_kg": float(area * areal),
                "center_m": [0.0, y_centre, float(sign * (z_in + z_out) / 2)],
                "dimensions_m": [float(2 * outer), float(rear["thickness_m"]), float(z_out - z_in)],
                "basis": f"trapezoid array of {area:.3f} m2 at the declared areal density ({rear['areal_density_kg_m2']['basis']}); standoffs and harness folded into the panel mass",
            }
        )
    flood = design["floodlights"]
    mass = ig.floodlight_mass(design)
    parts = ", ".join(f"{part} {kg:.3f} kg" for part, kg in mass["parts_kg"].items())
    for name, lamp in lamps.items():
        # the lump is the lamp's keep volume about its gimbal centre, which holds the lamp at every pan and tilt
        lumps.append(
            {
                "name": f"floodlight_{name.lower()}",
                "mass_kg": float(mass["mass_kg"]),
                "center_m": [float(v) for v in lamp["housing_centre_body_m"]],
                "dimensions_m": [float(2 * flood["keep_radius_m"]), float(flood["keep_length_m"]), float(2 * flood["keep_radius_m"])],
                "basis": f"derived from the lamp geometry ({mass['basis']}): {parts}",
            }
        )
    out["mass_model"]["method"] = spec["mass_model"]["method"] + "; v4 adds the rear arrays and the four floodlights as declared lumps"
    return out


def power_model_v4(design: dict[str, Any]) -> dict[str, Any]:
    """Array geometry the encounter power model reads: driven wing area and normal, fixed rear array area and normal, floodlight loads."""
    rear = design["rear_arrays"]
    inner, outer = float(rear["inner_half_width_m"]), float(rear["outer_half_width_m"])
    area_each = (inner + outer) * (float(rear["z_outer_m"]) - float(rear["z_inner_m"]))
    return {
        "wing_drive": {
            "axis_body": [0.0, 0.0, 1.0],
            "rest_normal_body": [0.0, 1.0, 0.0],
            "limit_rad": float(design["solar_wing"]["drive_limit_rad"]),
            "stow_angle_rad": float(design["solar_wing"]["stow_angle_rad"]),
            "both_faces_active": True,
            "closed": "only the outboard face of a closed wing is exposed",
        },
        "rear_arrays": {"count": 2, "area_each_m2": float(area_each), "normal_body": [0.0, -1.0, 0.0]},
        "floodlights": {"count": int(design["floodlights"]["count"]), "electrical_power_each_w": float(ig.floodlight_photometry(design)["electrical_power_w"])},
    }


def compose_payload(destination: Path, vehicle: Path, payload: dict[str, Path], engineering_v2: dict[str, Any], relocate: Any) -> tuple[Usd.Stage, dict[str, Any]]:
    """The v3 payload over the rebuilt vehicle: the overlay authored from the payload design and the published v3 record's selection and spot power, refused unless every camera and spot head lands where that record placed it, then flattened into the adapter stage; returns the stage and the payload record with its mass lumps and loads."""
    from observatory import inspector_payload_v3 as payload_v3

    design = json.loads(Path(payload["design"]).read_text(encoding="utf-8"))
    published = json.loads(Path(payload["engineering"]).read_text(encoding="utf-8"))
    block = published["payload_v3"]
    base = destination / "vehicle_v2.usdc"
    os.replace(vehicle, base)
    design["extends"] = {**design["extends"], "asset": f"./{base.name}"}
    overlay = destination / "payload_v3.usda"
    build = payload_v3.build_overlay(overlay, design, engineering_v2, block["selection"], spot_power_lm=float(block["spot_power"]["final_lm"]), zoom=block["selection"].get("thermal_zoom"))
    tolerance = knob_float("OBS_INSPECTOR_PAYLOAD_TOLERANCE_M", 1e-9)
    moved = []
    for kind, ours, theirs in (("camera", build["cameras"], block["cameras"]), ("spot", build["spots"], block["spots"])):
        mine = {row["name"]: np.asarray(row["position_body_m"], dtype=float) for row in ours}
        for row in theirs:
            if row["name"] not in mine or float(np.abs(mine[row["name"]] - np.asarray(row["position_body_m"], dtype=float)).max()) > tolerance:
                moved.append(f"{kind} {row['name']}")
        moved += [f"{kind} {name} not in the published record" for name in set(mine) - {row["name"] for row in theirs}]
    if moved:
        raise ValueError(f"the payload overlay does not reproduce the published v3 record {payload['engineering']}: {moved}")
    flat = Usd.Stage.Open(str(overlay)).Flatten()
    UsdUtils.ModifyAssetPaths(flat, relocate)
    flat.documentation = f"inspector_microsat_v3: the rebuilt VERITAS H with the v3 payload (telephoto and LWIR pairs{', thermal zoom' if block['selection'].get('thermal_zoom') else ''}, star trackers, strobe heads); textures relative to this layer"
    output = destination / "veritas_h.usdc"
    flat.Export(str(destination / ".partial.usdc"))
    os.replace(destination / ".partial.usdc", output)
    # the rebuilt vehicle was opened from this same path; its cached layer must not stand in for the payload stage
    cached = Sdf.Layer.Find(str(output))
    if cached:
        cached.Reload(force=True)
    stage = Usd.Stage.Open(str(output))
    if not stage.GetPrimAtPath(build["group"]):
        raise ValueError(f"the payload stage {output} lacks the payload group {build['group']}")
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(output))
    external = [str(u) for u in unresolved if not (str(u).endswith(".mdl") and Path(str(u)).name.startswith(("OmniPBR", "OmniSurface")))]
    if external or stage.GetCompositionErrors():
        raise ValueError(f"payload stage dependency failure: {external} {stage.GetCompositionErrors()}")
    lumps = [{"name": c["name"], "mass_kg": float(c["mass_kg"]), "center_m": [float(v) for v in c["center_m"]], "inertia_com_kg_m2": c["inertia_com_kg_m2"], "basis": c["basis"]} for c in published["dry"]["components"] if c["name"].startswith(PAYLOAD_PREFIX)]
    spot = block["selection"]["spot"]
    totals = block["selection"]["totals"]
    strobes = {"count": int(spot["heads"]), "peak_power_each_w": float(spot["peak_w"]), "duty": float(spot["duty"]), "average_power_each_w": float(spot["average_w"]), "pulse_s": float(spot["pulse_s"]),
               "lights": [row["light"] for row in build["spots"]], "basis": "strobe heads pulsed with the telephoto exposure at the selected duty; the battery carries their average power (payload_trade_v1 selection)"}
    continuous = float(totals["added_power_w"]) - strobes["count"] * strobes["average_power_each_w"]
    record = {"design": str(payload["design"]), "design_sha256": sha256(Path(payload["design"])), "engineering": str(payload["engineering"]), "engineering_sha256": sha256(Path(payload["engineering"])),
              "overlay": overlay.name, "vehicle_v2": base.name, "build": build, "lumps": lumps, "strobes": strobes, "continuous_power_w": continuous, "published_dry_mass_kg_v3": float(published["dry"]["mass_kg_v3"]),
              "selection": block["selection"], "spot_power": block["spot_power"]}
    print(f"[INSPECTOR payload] cameras={len(build['cameras'])} spots={len(build['spots'])} trackers={len(build['trackers'])} lumps={len(lumps)} lump_kg={sum(l['mass_kg'] for l in lumps):.3f} continuous_w={continuous:.2f} strobe_average_each_w={strobes['average_power_each_w']:.3f} stage={output}", flush=True)
    return stage, record


def portable(path: Path, destination: Path | None = None) -> str:
    """A recorded input or output path: relative to the build directory or to the package root when it lies inside one, else as given, so a published record names no private clone or scratch path."""
    resolved = Path(path).resolve()
    for base in (destination, ROOT):
        if base is not None and resolved.is_relative_to(Path(base).resolve()):
            return str(resolved.relative_to(Path(base).resolve()))
    return str(resolved)


BRAKING_CLUSTERS = ("LeftArmPivot/Top", "LeftArmPivot/Bottom", "RightArmPivot/Top", "RightArmPivot/Bottom")


def wet_inspector_radius(engineering: dict[str, Any]) -> float:
    """The encounter solver's inspector radius at launch: the farthest body-bounds corner from the wet centre of mass."""
    from itertools import product

    corners = np.array(list(product(*np.asarray(engineering["body_bounds_m"], dtype=float).T)))
    return float(np.linalg.norm(corners - np.asarray(engineering["initial_wet"]["center_of_mass_body_m"], dtype=float), axis=1).max())


def add_braking_ports(exterior: Any, skeleton: Any, design: dict[str, Any], spec: dict[str, Any], payload: dict[str, Path]) -> dict[str, Any]:
    """Derive the braking cant on the design target at the design clearance and add one braking port per arm end to the exterior; returns the derivation the engineering record keeps."""
    from observatory import braking_design as bd

    braking = json.loads(Path(payload["braking"]).read_text(encoding="utf-8"))
    published = json.loads(Path(payload["engineering"]).read_text(encoding="utf-8"))
    encounter = json.loads((ROOT / braking["encounter_configuration"]).read_text(encoding="utf-8"))["parameters"]
    half_spec = float(spec["propulsion"]["plume_half_angle_deg"]["value"])
    if abs(float(braking["plume_half_angle_deg"]) - half_spec) > 1e-12:
        raise ValueError(f"braking design plume half-angle detected={braking['plume_half_angle_deg']} deg configured={half_spec} deg in the engineering specification")
    axis = np.asarray(braking["braking_axis_body"], dtype=float)
    fronts = {"+X": [1.0, 0.0, 0.0], "-X": [-1.0, 0.0, 0.0], "+Y": [0.0, 1.0, 0.0], "-Y": [0.0, -1.0, 0.0], "+Z": [0.0, 0.0, 1.0], "-Z": [0.0, 0.0, -1.0]}
    optical = np.asarray(fronts[design["frame"]["optical_front"]])
    if design["frame"]["optical_front"] != "+Y" or np.abs(axis / np.linalg.norm(axis) - optical).max() > 1e-12:
        raise ValueError(f"braking axis {axis.tolist()} is not the design's optical front {design['frame']['optical_front']}; the ports are laid out about +Y")
    half = math.radians(half_spec)
    target_radius = float(braking["design_target"]["radius_m"])
    clearance = float(encounter["minimum_surface_clearance_m"])
    com = np.asarray(published["initial_wet"]["center_of_mass_body_m"], dtype=float)
    inspector_radius = wet_inspector_radius(published)
    distance = target_radius + inspector_radius + clearance
    arms = {name: skeleton.get(f"{name.split('/')[0]}/Arm/Structure") for name in BRAKING_CLUSTERS}
    probe = math.radians(89.0)
    exits = np.array([ig.braking_port_layout(design, braking, *arms[name], name.endswith("Top"), probe)["exit"] for name in BRAKING_CLUSTERS])
    signs = [(1.0 if (arms[name][0][0] + arms[name][1][0]) > 0 else -1.0, 1.0 if name.endswith("Top") else -1.0) for name in BRAKING_CLUSTERS]

    def directions(cant: float) -> np.ndarray:
        return np.array([ig.braking_port_direction(half, cant, out, sign) for out, sign in signs])

    margin = math.radians(float(braking["cant_margin_deg"]["value"]))
    tolerance = math.radians(float(braking["cant_tolerance_deg"]))
    solved = bd.braking_cant(exits, directions, com, axis, target_radius, distance, half, margin, tolerance)
    cant = solved["cant_rad"]
    ports = []
    for name in BRAKING_CLUSTERS:
        side, end = name.split("/")
        lay = ig.build_braking_port(exterior, design, braking, f"{side}/Arm/Thrusters/{end}", *arms[name], end == "Top", cant)
        ports.append({"cluster": name, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in lay.items()}})
    print(
        f"[INSPECTOR braking] ports={len(ports)} cant_deg={math.degrees(cant):.4f} worst_margin_deg={math.degrees(solved['worst_margin_rad']):.4f} configured_margin_deg={math.degrees(margin):.3f} design_distance_m={distance:.4f} target_radius_m={target_radius:.6f} inspector_radius_m={inspector_radius:.6f} clearance_m={clearance}",
        flush=True,
    )
    return {
        "design": portable(payload["braking"]),
        "design_sha256": sha256(Path(payload["braking"])),
        "braking": braking,
        "encounter_configuration": braking["encounter_configuration"],
        "minimum_surface_clearance_m": clearance,
        "braking_acceleration_fraction": float(encounter["braking_acceleration_fraction"]),
        "design_target_radius_m": target_radius,
        "design_inspector_radius_m": inspector_radius,
        "design_com_body_m": com.tolist(),
        "design_distance_m": distance,
        "cant_rad": cant,
        "cant_solution": solved,
        "ports": ports,
    }


def finish_braking_record(engineering: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Re-measure the protected-cone margins on the finished vehicle and its plume-safe outward capacity over the declared clearances; refuse a vehicle that cannot brake at the encounter's braking acceleration down to the minimum clearance."""
    from observatory import braking_design as bd

    braking = record["braking"]
    thrusters = engineering["propulsion"]["thrusters"]
    ports = [t for t in thrusters if fnmatch.fnmatchcase(t["source_prim"], braking["selector"])]
    if len(ports) != len(record["ports"]):
        raise ValueError(f"the engineering derivation found {len(ports)} braking ports, the build authored {len(record['ports'])}")
    axis = np.asarray(braking["braking_axis_body"], dtype=float)
    com = np.asarray(engineering["initial_wet"]["center_of_mass_body_m"], dtype=float)
    radius = wet_inspector_radius(engineering)
    half = math.radians(float(engineering["propulsion"]["plume_half_angle_deg"]["value"]))
    target = record["design_target_radius_m"]
    distance = target + radius + record["minimum_surface_clearance_m"]
    exits = np.array([t["position_body_m"] for t in ports], dtype=float)
    exhausts = np.array([t["exhaust_direction_body"] for t in ports], dtype=float)
    final_margin = float(bd.protected_margins(exits, exhausts, com, axis, target, distance, half).min())
    configured = math.radians(float(braking["cant_margin_deg"]["value"]))
    if final_margin < configured - math.radians(float(braking["margin_drift_tolerance_deg"])):
        raise ValueError(f"finished vehicle braking-port margin detected={math.degrees(final_margin):.4f} deg configured={math.degrees(configured):.4f} deg at {distance:.4f} m")
    nominal = float(engineering["propulsion"]["nominal_thrust_n"])
    required = record["braking_acceleration_fraction"] * nominal
    clearances = sorted({float(c) for c in braking["capacity_clearances_m"]} | {record["minimum_surface_clearance_m"]}, reverse=True)
    ladder = bd.braking_capacity(thrusters, com, axis, target, [target + radius + c for c in clearances], half, nominal)
    for c, row in zip(clearances, ladder, strict=True):
        row["surface_clearance_m"] = c
        print(f"[INSPECTOR braking capacity] clearance_m={c:.4f} distance_m={row['distance_m']:.4f} enabled={row['enabled']} outward_capacity_mn={row['outward_capacity_n'] * 1e3:.3f} required_mn={required * 1e3:.3f}", flush=True)
    short = [row for row in ladder if row["outward_capacity_n"] < required]
    if short:
        raise ValueError(f"plume-safe outward capacity below the encounter's braking force {required:.5f} N at {[(r['surface_clearance_m'], round(r['outward_capacity_n'], 6)) for r in short]}")
    return {
        "basis": braking["basis"],
        "selector": braking["selector"],
        "ports": [t["name"] for t in ports],
        "cant_deg": math.degrees(record["cant_rad"]),
        "cant_margin_deg": float(braking["cant_margin_deg"]["value"]),
        "finished_margin_deg": math.degrees(final_margin),
        "design_target": braking["design_target"],
        "design_distance_m": distance,
        "inspector_radius_m": radius,
        "minimum_surface_clearance_m": record["minimum_surface_clearance_m"],
        "required_outward_force_n": required,
        "required_basis": f"braking_acceleration_fraction {record['braking_acceleration_fraction']} of the nominal thrust, from {record['encounter_configuration']}",
        "capacity": ladder,
    }


def build_inspector_asset(source_usdz: Path, output_directory: Path, specification_path: Path, design_path: Path, materials_path: Path, payload: dict[str, Path] | None = None) -> dict[str, Any]:
    """Build the rebuilt asset into a fresh immutable candidate directory and return its manifest paths."""
    started = time.perf_counter()
    source = Path(source_usdz).resolve()
    destination = Path(output_directory).resolve()
    spec_path, design_path, materials_path = Path(specification_path).resolve(), Path(design_path).resolve(), Path(materials_path).resolve()
    payload = {key: Path(value).resolve() for key, value in payload.items()} if payload else None
    identity = build_identity(source, spec_path, design_path, materials_path, payload)
    if destination.exists():
        raise FileExistsError(f"use a fresh immutable candidate directory: {destination}")
    destination.mkdir(parents=True)
    design = json.loads(design_path.read_text(encoding="utf-8"))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    print(f"[INSPECTOR build start] source={source.name} destination={destination} identity={identity[:16]}", flush=True)
    # 1. baseline adapter from the unchanged source: preserved geometry record and engineering v2
    baseline = veritas_asset.build_adapter(source, destination / "baseline", spec_path)
    baseline_stage = Usd.Stage.Open(baseline["stage"])
    root = spec["source"]["vehicle_root"]
    suffixes = tuple(design["skeleton"]["exact_bounds_suffixes"])
    skeleton = ig.record_skeleton(baseline_stage, root, suffixes)
    baseline_engineering = json.loads(Path(baseline["engineering"]).read_text(encoding="utf-8"))
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    preserved_xforms = {rel: [[float(v) for v in row] for row in xform_cache.GetLocalToWorldTransform(baseline_stage.GetPrimAtPath(f"{root}/{rel}"))] for rel in design["skeleton"]["preserved_xform_prims"] if baseline_stage.GetPrimAtPath(f"{root}/{rel}")}
    print(f"[INSPECTOR skeleton] prims={len(skeleton.bounds)} root_bounds={[skeleton.root_bounds[0].round(4).tolist(), skeleton.root_bounds[1].round(4).tolist()]} preserved_xforms={len(preserved_xforms)}", flush=True)
    # 2. rebuilt stage: open the baseline, strip every gprim and material, regenerate
    working = Usd.Stage.Open(baseline["stage"])
    to_remove = [str(p.GetPath()) for p in Usd.PrimRange(working.GetPrimAtPath(root)) if p.IsA(UsdGeom.Gprim) or p.IsA(UsdShade.Material) or p.GetName() == "Looks"]
    for path in sorted(to_remove, key=len, reverse=True):
        if working.GetPrimAtPath(path):
            working.RemovePrim(path)
    if working.GetPrimAtPath("/World/Looks"):
        working.RemovePrim("/World/Looks")
    exterior, counts = ig.build_exterior(skeleton, design)
    braking_record = None
    if payload is not None and payload.get("braking") is not None:
        braking_record = add_braking_ports(exterior, skeleton, design, spec, payload)
        counts["braking_ports"] = len(braking_record["ports"])
        counts["meshes"] = len(exterior.meshes)
        counts["triangles"] = exterior.triangles()
    budget = knob_int("INSPECTOR_MAX_TRIANGLES", 6000000)
    if counts["triangles"] > budget:
        raise ValueError(f"triangle budget exceeded detected={counts['triangles']} configured={budget}")
    written = ig.author(working, root, exterior)
    # the solar wings and the lamp gimbals become driven articulations; each lamp head carries its light source
    hinges = ig.wing_hinges(design, skeleton)
    lamps = ig.floodlight_centres(design, skeleton)
    articulations = ig.author_articulations(working, root, design, hinges, lamps)
    light_paths = author_floodlight_sources(working, root, design, lamps)
    print(f"[INSPECTOR geometry] meshes={len(written)} triangles={counts['triangles']} budget={budget} articulations={len(articulations)} lights={len(light_paths)}", flush=True)
    # every wing angle and lamp pose in the declared travel must stay clear of the fixed vehicle, checked on the array device the textures use
    xp, device = imat.array_module()
    margin = knob_float("OBS_INSPECTOR_ARTICULATION_MARGIN_M", 0.001)
    step = np.radians(knob_float("OBS_INSPECTOR_ARTICULATION_STEP_DEG", 1.0))
    started_sweep = time.perf_counter()
    print(f"[INSPECTOR articulation sweep start] device={device} margin_m={margin} step_deg={np.degrees(step):.3f} wings={len(hinges)} lamps={len(lamps)}", flush=True)
    clearance = ig.articulation_clearance(working, root, design, hinges, lamps, xp=xp, margin=margin, step_rad=step)
    clearance["device"] = device
    for side, row in clearance["wings"].items():
        print(f"[INSPECTOR articulation wing] side={side} range_deg={[round(v, 1) for v in row['range_deg']]} stow_deg={row['stow_deg']:.1f} angles={row['angles']} fixed_polygons={row['fixed_polygons']} hits={len(row['hits'])}", flush=True)
    for name, row in clearance["lamps"].items():
        print(f"[INSPECTOR articulation lamp] lamp={name} sweep_m={row['head_sweep_radius_m']:.5f} keep_m={row['keep_radius_m']:.5f} cheek_m={row['cheek_clearance_m']:.5f} crossbar_m={row['crossbar_clearance_m']:.5f} pan_radius_m={row['pan_radius_m']:.5f} design_radius_m={row['design_pan_radius_m']:.5f} swept_clearance_m={row['swept_clearance_m']:.5f} support_margin_m={row['support_margin_m']:.5f}", flush=True)
    print(f"[INSPECTOR articulation sweep done] passed={clearance['passed']} elapsed_s={time.perf_counter() - started_sweep:.1f}", flush=True)
    # 3. materials and bindings
    resolution = knob_int("INSPECTOR_TEXTURE_RESOLUTION", 2048)
    atlas = knob_int("INSPECTOR_PANEL_TEXTURE_RESOLUTION", 4096)
    looks_root = f"{root}/Looks"
    UsdGeom.Scope.Define(working, looks_root)
    leds = ig.floodlight_led_luminance(design)
    print(f"[INSPECTOR lamp emitters] domes={leds['domes']} area_m2={leds['emitting_area_m2']:.4e} flux_lm={leds['luminous_flux_lm']:.0f} luminance_cd_m2={leds['luminance_cd_m2']:.4e}", flush=True)
    material_summary = imat.author_material_set(working, looks_root, destination, materials_path, resolution=resolution, atlas_resolution=atlas, texture_prefix="./textures", luminances={"floodlight_leds": leds})
    unbound = []
    for path in written:
        prim = working.GetPrimAtPath(path)
        name = prim.GetAttribute("inspector:material").Get()
        material = working.GetPrimAtPath(f"{looks_root}/{name}")
        if not material:
            unbound.append(f"{path}:{name}")
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(material))
    if unbound:
        raise ValueError(f"meshes without a declared material: {unbound[:10]}")
    # 4. semantic labels on component groups
    label_counts: dict[str, int] = {}
    for label, groups in design["semantic_classes"].items():
        for rel in groups:
            prim = working.GetPrimAtPath(f"{root}/{rel}")
            if not prim:
                continue
            author_labels(prim, label)
            label_counts[label] = label_counts.get(label, 0) + 1
    author_labels(working.GetPrimAtPath(root), "inspector")
    # 5. flatten and export with texture paths relative to the candidate
    flat = working.Flatten()
    texture_names = {row["path"] for row in material_summary["textures"]}

    def relocate(asset: str) -> str:
        name = Path(asset).name
        if name in texture_names:
            return f"./textures/{name}"
        return asset

    UsdUtils.ModifyAssetPaths(flat, relocate)
    # the flattened layer's documentation would otherwise carry the build directory, tying the stage's bytes to where it was built
    flat.documentation = "inspector_microsat_v2: VERITAS H exterior rebuilt on the preserved engineering skeleton; textures relative to this layer"
    output = destination / "veritas_h.usdc"
    flat.Export(str(destination / ".partial.usdc"))
    os.replace(destination / ".partial.usdc", output)
    check = Usd.Stage.Open(str(output))
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(output))
    unresolved_names = [str(u) for u in unresolved]
    external = [u for u in unresolved_names if not (u.endswith(".mdl") and Path(u).name.startswith(("OmniPBR", "OmniSurface")))]
    if external or check.GetCompositionErrors():
        raise ValueError(f"asset dependency failure: {external} {check.GetCompositionErrors()}")
    # 6. contract checks: skeleton bounds, root bounds, preserved transforms
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    tolerance = float(design["skeleton"]["bounds_tolerance_m"])
    bound_rows = []
    violations = []
    for rel, (lo, hi) in skeleton.bounds.items():
        prim = check.GetPrimAtPath(f"{root}/{rel}")
        if not prim:
            violations.append(f"{rel}: missing")
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        nlo, nhi = np.array(box.GetMin()), np.array(box.GetMax())
        err = float(max(np.abs(nlo - lo).max(), np.abs(nhi - hi).max()))
        bound_rows.append({"path": rel, "error_m": err})
        if err > tolerance:
            violations.append(f"{rel}: bound error {err:.3e} m")
    rbox = cache.ComputeWorldBound(check.GetPrimAtPath(root)).ComputeAlignedRange()
    new_root = [np.array(rbox.GetMin()), np.array(rbox.GetMax())]
    # the rebuilt exterior may only grow past the source envelope where the design declares it: the rear arrays behind the bus and the lamp keep volumes past the arm ends
    growth_lo, growth_hi = ig.envelope_growth(design, skeleton)
    expected_root = [skeleton.root_bounds[0] - growth_lo, skeleton.root_bounds[1] + growth_hi]
    outside = float(max((expected_root[0] - new_root[0]).max(), (new_root[1] - expected_root[1]).max()))
    if outside > tolerance:
        violations.append(f"rest-pose bounds {new_root[0].round(4).tolist()} {new_root[1].round(4).tolist()} leave the declared envelope {expected_root[0].round(4).tolist()} {expected_root[1].round(4).tolist()} by {outside:.3e} m")
    # faces no articulation owns are still filled exactly; the arm-end faces belong to the lamp keep volumes, which the swept heads stay inside
    swept_top = max(abs(lamp["gimbal_centre_body_m"][2]) + clearance["lamps"][name]["head_sweep_radius_m"] for name, lamp in lamps.items())
    root_err = float(max(np.abs(new_root[0][:2] - expected_root[0][:2]).max(), np.abs(new_root[1][:2] - expected_root[1][:2]).max()))
    if root_err > tolerance:
        violations.append(f"rest-pose bounds {new_root[0].round(4).tolist()} {new_root[1].round(4).tolist()} differ from the declared envelope across X and Y by {root_err:.3e} m")
    if swept_top > max(abs(expected_root[0][2]), abs(expected_root[1][2])) + tolerance:
        violations.append(f"a swept lamp head reaches {swept_top:.5f} m, past the declared arm-end envelope")
    # X and Y are the rest-pose faces as the stage bounds them; the arm-end faces bound the swept lamp keeps, at the stage's float32 point precision
    declared = [np.r_[new_root[0][:2], np.float32(expected_root[0][2])].astype(float), np.r_[new_root[1][:2], np.float32(expected_root[1][2])].astype(float)]
    envelope = {
        "declared_m": [declared[0].tolist(), declared[1].tolist()],
        "rest_pose_m": [new_root[0].tolist(), new_root[1].tolist()],
        "swept_arm_end_m": float(swept_top),
        "basis": "the engineering body bounds are the declared envelope; the rest pose and every articulated pose lie inside it",
    }
    new_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for rel, matrix in preserved_xforms.items():
        prim = check.GetPrimAtPath(f"{root}/{rel}")
        current = [[float(v) for v in row] for row in new_cache.GetLocalToWorldTransform(prim)] if prim else None
        if current is None or np.abs(np.asarray(current) - np.asarray(matrix)).max() > tolerance:
            violations.append(f"{rel}: transform changed")
    if violations:
        raise ValueError(f"skeleton contract violated: {violations[:12]}")
    # 7. engineering v4 from the rebuilt stage: the v3 shells and lumps plus the declared rear arrays and floodlights as lumps
    # the record keeps the shared derived schema every consumer validates; the re-derivation is versioned in its provenance
    spec_v4 = engineering_specification_v4(spec, design, skeleton, lamps)
    spec_v4["declared_body_bounds_m"] = envelope["declared_m"]
    if braking_record is not None:
        spec_v4["propulsion"]["braking_selector"] = braking_record["braking"]["selector"]
    payload_record = None
    if payload is not None:
        # the payload's navigation cameras are the rebuilt vehicle's own, read from its engineering before the payload joins it
        check, payload_record = compose_payload(destination, output, payload, veritas_asset.engineering(check, spec_v4), relocate)
        spec_v4["mass_model"]["lumps"] += payload_record["lumps"]
        spec_v4["mass_model"]["method"] += "; v7 adds the v3 payload (cameras, star trackers, strobe heads, processor) as the published v3 record's lumps"
        measured = veritas_asset.bounds(check, root)
        grown = [np.minimum(np.asarray(envelope["declared_m"][0]), measured[0]).tolist(), np.maximum(np.asarray(envelope["declared_m"][1]), measured[1]).tolist()]
        envelope["declared_m_v2"], envelope["declared_m"] = envelope["declared_m"], grown
        envelope["payload_growth_basis"] = "the declared envelope grown to hold the payload parts in the rest pose"
        spec_v4["declared_body_bounds_m"] = grown
    engineering = veritas_asset.engineering(check, spec_v4)
    if braking_record is not None:
        engineering["propulsion"]["braking_axis_body"] = [float(v) for v in braking_record["braking"]["braking_axis_body"]]
        engineering["propulsion"]["braking"] = finish_braking_record(engineering, braking_record)
    # every thruster's exclusion cone must miss the vehicle, the wings over their drive and the lamps over their pan and tilt
    half_angle = float(engineering["propulsion"]["plume_half_angle_deg"]["value"])
    cant = float(design["thruster_cluster"]["axial_exhaust"]["cant_deg"])
    if abs(cant - half_angle) > 1e-9:
        raise ValueError(f"axial exhaust cant detected={cant} deg configured plume half-angle={half_angle} deg; the cant is declared equal to the half-angle")
    started_plume = time.perf_counter()
    spacing = knob_float("OBS_INSPECTOR_PLUME_SAMPLE_M", 0.003)
    print(f"[INSPECTOR plume check start] device={device} thrusters={len(engineering['propulsion']['thrusters'])} half_angle_deg={half_angle} sample_m={spacing} step_deg={np.degrees(step):.3f}", flush=True)
    # the relocated axial exhausts are this build's own and must reach nothing; the source bells' reaches are recorded findings
    strict = {row["name"] for row in engineering["propulsion"]["thrusters"] if fnmatch.fnmatchcase(row["source_prim"], spec["propulsion"]["axial_selector"])}
    if braking_record is not None:
        strict |= set(engineering["propulsion"]["braking"]["ports"])
    plume = ig.plume_clearance(check, root, engineering["propulsion"]["thrusters"], np.radians(half_angle), lamps, clearance["lamp_cylinders"], hinges, xp=xp, step_rad=step, spacing=spacing, chunk=knob_int("OBS_INSPECTOR_PLUME_CHUNK_POINTS", 200000), strict=strict)
    for name, row in plume["lamps"].items():
        print(f"[INSPECTOR plume lamp] lamp={name} samples={row['samples']} minimum_angular_margin_deg={row['minimum_angular_margin_deg']:.3f} nearest={row['nearest_thruster']}", flush=True)
    for finding in plume["findings"]:
        print(f"[INSPECTOR plume finding] source thruster cone reaches the vehicle: {finding}", flush=True)
    print(f"[INSPECTOR plume check done] passed={plume['passed']} strict={len(strict)} rest_vertices={plume['rest_vertices']} problems={len(plume['problems'])} findings={len(plume['findings'])} elapsed_s={time.perf_counter() - started_plume:.1f}", flush=True)
    if not plume["passed"]:
        raise ValueError(f"thruster exclusion cones reach the vehicle: {plume['problems'][:8]}")
    thermal = ig.floodlight_thermal(design)
    if not thermal["passed"]:
        raise ValueError(f"a floodlight head radiates {thermal['rejection_capability_w']:.1f} W at its housing limit, less than the {thermal['dissipation_w']:.1f} W it draws; enlarge the head or its ribs")
    engineering["geometry_provenance"] = {
        "derivation": "v6",
        "design": design_path.name,
        "design_sha256": sha256(design_path),
        "skeleton_prims": len(skeleton.bounds),
        "baseline_engineering_sha256": sha256(Path(baseline["engineering"])),
        "added_lumps": [row["name"] for row in spec_v4["mass_model"]["lumps"] if row not in spec["mass_model"]["lumps"]],
        "articulation": {"wings": hinges, "drives": articulations, "clearance": clearance},
        "plume_clearance": plume,
        "axial_exhausts": {name: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ig.axial_exhaust_layout(design, *skeleton.get(f"{name.split('/')[0]}/Arm/Structure"), name.endswith("Top")).items()} for name in ("LeftArmPivot/Top", "LeftArmPivot/Bottom", "RightArmPivot/Top", "RightArmPivot/Bottom")},
        "floodlights": {"lights": light_paths, "centres": lamps, "emitters": leds, "photometry": ig.floodlight_photometry(design), "thermal": thermal, "mass": ig.floodlight_mass(design)},
        "envelope": envelope,
        "power": power_model_v4(design),
    }
    if payload_record is not None:
        engineering["geometry_provenance"]["derivation"] = "v7"
        engineering["geometry_provenance"]["payload_v3"] = {k: payload_record[k] for k in ("design", "design_sha256", "engineering", "engineering_sha256", "overlay", "vehicle_v2", "published_dry_mass_kg_v3")}
        engineering["geometry_provenance"]["power"]["strobes"] = payload_record["strobes"]
        engineering["geometry_provenance"]["power"]["payload_continuous_w"] = payload_record["continuous_power_w"]
        build = payload_record["build"]
        engineering["payload_v3"] = {"cameras": build["cameras"], "star_trackers": build["trackers"], "spots": build["spots"], "spot_dims": build["spot_dims"], "temperature_points": build["temperature_points"], "selection": payload_record["selection"], "spot_power": payload_record["spot_power"]}
    if braking_record is not None:
        engineering["geometry_provenance"]["derivation"] = "v8"
        engineering["geometry_provenance"]["braking_ports"] = {k: braking_record[k] for k in ("design", "design_sha256", "encounter_configuration", "design_target_radius_m", "design_inspector_radius_m", "design_com_body_m", "design_distance_m", "cant_rad", "cant_solution", "ports")}
    diffs: list[str] = []
    compare_numeric({k: v for k, v in baseline_engineering.items() if k not in ("schema",)}, {k: v for k, v in engineering.items() if k not in ("schema", "geometry_provenance")}, "engineering", NUMERIC_TOLERANCE, diffs)
    # the added lumps move the centre of mass, so every quantity taken about the initial COM (thruster wrench arms) moves with it
    allowed = (
        "engineering.body_bounds_m",
        "engineering.dry",
        "engineering.initial_wet",
        "engineering.resolved_mass_parameters",
        "engineering.propulsion.wrench_matrix_about_initial_com",
        "engineering.transfer_propulsion",
        *(("engineering.payload_v3",) if payload_record is not None else ()),
        # the braking ports join the thruster list after every source thruster, so the source thrusters keep their indices
        *(("engineering.propulsion.thrusters: length", "engineering.propulsion.braking", "engineering.propulsion.braking_axis_body", "engineering.propulsion.braking_selector") if braking_record is not None else ()),
    )
    # the embedded axial thrusters exhaust from their rebuilt tailpipe nozzles, not the source ports
    relocated = [i for i, row in enumerate(engineering["propulsion"]["thrusters"]) if fnmatch.fnmatchcase(row["source_prim"], spec["propulsion"]["axial_selector"])]
    allowed += tuple(f"engineering.propulsion.thrusters[{i}].{key}" for i in relocated for key in ("position_body_m", "exhaust_direction_body", "thrust_direction_body"))
    unexpected = [d for d in diffs if not d.startswith(allowed)]
    atomic_json(destination / "engineering.json", engineering)
    atomic_json(
        destination / "engineering_v4_comparison.json",
        {"schema": "inspector-engineering-comparison-v2", "baseline": portable(baseline["engineering"], destination), "tolerance": NUMERIC_TOLERANCE, "differences": diffs, "expected_prefixes": list(allowed), "unexpected": unexpected},
    )
    if unexpected:
        raise ValueError(f"engineering v4 differs from the baseline outside the declared mass and envelope fields: {unexpected[:8]}")
    # 8. retained inputs and manifest
    shutil.copy2(source, destination / "source.usdz")
    shutil.copy2(spec_path, destination / "specification.json")
    shutil.copy2(design_path, destination / "design.json")
    shutil.copy2(materials_path, destination / "materials.json")
    textures = [{"path": f"textures/{row['path']}", "bytes": row["bytes"], "sha256": row["sha256"]} for row in material_summary["textures"]]
    atomic_json(destination / "materials_summary.json", material_summary)
    atomic_json(
        destination / "geometry.json",
        {
            "schema": "inspector-geometry-record-v3",
            "counts": counts,
            "meshes": written,
            "skeleton_bounds": bound_rows,
            "root_bounds_error_m": root_err,
            "envelope": envelope,
            "articulations": articulations,
            "articulation_clearance": clearance,
            "labels": label_counts,
            "triangle_budget": budget,
        },
    )
    record = {
        "schema": MANIFEST_SCHEMA,
        "build_schema": BUILD_SCHEMA_PAYLOAD if payload_record is not None else BUILD_SCHEMA,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cache_key": identity,
        "source": {"path": str(source), "sha256": sha256(source), "retained_path": "source.usdz"},
        "specification_sha256": sha256(spec_path),
        "implementation_sha256": sha256(Path(veritas_asset.__file__)),
        "builder_sha256": sha256(Path(__file__)),
        "design_sha256": sha256(design_path),
        "materials_sha256": sha256(materials_path),
        "stage": "veritas_h.usdc",
        "stage_sha256": sha256(output),
        "engineering": "engineering.json",
        "engineering_sha256": sha256(destination / "engineering.json"),
        "textures": textures,
        "default_prim": "/World",
        "vehicle_path": root,
        "mesh_count": sum(p.IsA(UsdGeom.Mesh) for p in check.Traverse()),
        "material_count": sum(p.IsA(UsdShade.Material) for p in check.Traverse()),
        "triangle_count": counts["triangles"],
        "bounds_m": engineering["body_bounds_m"],
        "processing": "exterior rebuilt procedurally from inspector_design_v2 on the preserved skeleton (pivots, structure envelopes, bells, throats, lenses, baffles); the four axial thrusters embedded in the arm ends with side tailpipe exhausts; two driven wing hinges and four pan and tilt lamp gimbals with their travel swept clear of the fixed vehicle and every thruster plume; engineering recomputed with the declared envelope as body bounds; materials authored with mdl and preview variants; semantic labels per component group",
        "source_limitations": dict(baseline_stage.GetRootLayer().customLayerData),
        "reference_design": design["reference_design"],
        "unresolved_mdl_modules": unresolved_names,
        "native_acceptance": "pending",
        "distribution": "supplied reconstruction reinterpreted for simulation appearance; source image and license provenance remain with the asset owner",
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    if payload_record is not None:
        shutil.copy2(payload["design"], destination / "payload_design.json")
        shutil.copy2(payload["engineering"], destination / "payload_engineering_v3.json")
        record["payload"] = {"overlay": payload_record["overlay"], "vehicle_v2": payload_record["vehicle_v2"], "design": "payload_design.json", "design_sha256": payload_record["design_sha256"], "published_record": "payload_engineering_v3.json", "published_record_sha256": payload_record["engineering_sha256"], "source_record": payload_record["engineering"],
                             "dry_mass_kg": engineering["dry"]["mass_kg"], "published_dry_mass_kg_v3": payload_record["published_dry_mass_kg_v3"]}
        record["processing"] += "; the v3 payload overlay (telephoto and LWIR pairs, star trackers, strobe heads) composed on the rebuilt vehicle from the published v3 record and flattened, its parts entered as that record's mass lumps"
    if braking_record is not None:
        shutil.copy2(payload["braking"], destination / "braking_design.json")
        record["build_schema"] = BUILD_SCHEMA_BRAKING
        record["braking"] = {"design": "braking_design.json", "design_sha256": braking_record["design_sha256"], "source_design": braking_record["design"], "ports": engineering["propulsion"]["braking"]["ports"], "cant_deg": engineering["propulsion"]["braking"]["cant_deg"], "braking_axis_body": engineering["propulsion"]["braking_axis_body"]}
        record["processing"] += f"; four braking ports, one beside each arm-end axial exhaust, canted {engineering['propulsion']['braking']['cant_deg']:.3f} deg off the camera axis so their exhaust clears the encounter's protected cone down to the minimum clearance on the design target"
    atomic_json(destination / "manifest.json", record)
    print(f"[INSPECTOR build done] stage={output} meshes={record['mesh_count']} materials={record['material_count']} triangles={counts['triangles']} textures={len(textures)} elapsed_s={record['elapsed_s']}", flush=True)
    return {"directory": str(destination), "stage": str(output), "manifest": str(destination / "manifest.json"), "engineering": str(destination / "engineering.json"), "baseline": baseline}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-usdz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--specification", type=Path, default=ROOT / "config/observatory/veritas_engineering.json")
    parser.add_argument("--design", type=Path, default=ROOT / "config/observatory/inspector_design_v2.json")
    parser.add_argument("--materials", type=Path, default=ROOT / "config/observatory/inspector_materials_v2.json")
    args = parser.parse_args(argv)
    result = build_inspector_asset(args.source_usdz, args.output, args.specification, args.design, args.materials)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
