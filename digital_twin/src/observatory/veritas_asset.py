"""Preserve the supplied vehicle and derive an explicitly assumed encounter specification."""

import fnmatch
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils, Vt

from .common import atomic_json, knob, sha256, utc
from .veritas_mass import box_inertia, combine_mass, mass_ledger, mass_properties, propellant_stores, rigid_body_from_dry  # noqa: F401

# ISO 80000-3 standard acceleration of free fall; converts specific impulse in seconds to exhaust speed
STANDARD_GRAVITY_M_S2 = 9.80665
ENGINEERING_SCHEMA = "observatory-veritas-engineering-v2"
DERIVED_SCHEMA = "observatory-veritas-derived-v2"


def parameter(section, key, prefix):
    value = float(knob(prefix + key.upper(), section[key]["value"]))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"positive finite design parameter required: {key}")
    return value


def bounds(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError(f"configured asset prim missing: {path}")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedBox()
    result = np.array([box.GetMin(), box.GetMax()], dtype=float)
    if not np.isfinite(result).all() or np.any(result[1] <= result[0]):
        raise ValueError(f"asset bound is empty or invalid: {path}")
    return result


def body_bounds(stage, root, declared=None):
    """The vehicle envelope: the stage bounds, or a declared envelope that holds the rest pose and every articulated pose when the vehicle has moving parts."""
    measured = bounds(stage, root)
    if declared is None:
        return measured
    envelope = np.asarray(declared, dtype=float)
    tolerance = float(knob("OBS_VERITAS_ENVELOPE_TOLERANCE_M", 1e-6))
    if envelope.shape != (2, 3) or not np.isfinite(envelope).all() or np.any(envelope[1] <= envelope[0]):
        raise ValueError("declared body bounds must be a finite nonempty box")
    if np.any(measured[0] < envelope[0] - tolerance) or np.any(measured[1] > envelope[1] + tolerance):
        raise ValueError(f"vehicle geometry {measured.round(5).tolist()} leaves its declared envelope {envelope.round(5).tolist()}")
    return envelope


def mesh_world_bounds(prim, transforms):
    """Bound every transformed polygon point without trusting an authored extent."""
    if not prim.IsA(UsdGeom.Mesh):
        raise ValueError(f"mount inventory requires explicit polygon meshes: {prim.GetPath()}")
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    if (
        mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none
        or points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"mount inventory mesh is unsupported or invalid: {prim.GetPath()}")
    matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
    world = points @ matrix[:3, :3] + matrix[3, :3]
    return np.stack((world.min(axis=0), world.max(axis=0)))


def vehicle_geometry_inventory(adapter_manifest, engineering_sha256):
    """Retain conservative source-geometry bounds in the unchanged static vehicle frame."""
    manifest = Path(adapter_manifest).resolve()
    record = json.loads(manifest.read_text())
    directory = manifest.parent
    if record["schema"] != "observatory-veritas-adapter-v1" or record["engineering_sha256"] != engineering_sha256:
        raise ValueError("mount audit adapter engineering identity differs")
    pins = [
        (manifest, sha256(manifest)),
        (directory / record["stage"], record["stage_sha256"]),
        (directory / record["engineering"], engineering_sha256),
        (directory / record["source"]["retained_path"], record["source"]["sha256"]),
        (directory / "specification.json", record["specification_sha256"]),
    ]
    if any(sha256(path) != expected for path, expected in pins):
        raise ValueError("mount audit retained adapter bytes changed")
    stage = Usd.Stage.Open(str(directory / record["stage"]))
    root = stage.GetPrimAtPath(record["vehicle_path"])
    if not root or stage.GetCompositionErrors() or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("mount audit requires composed metre/Z vehicle geometry")
    transforms = UsdGeom.XformCache()
    matrix = np.asarray(transforms.GetLocalToWorldTransform(root))
    if not np.array_equal(matrix, np.eye(4)):
        raise ValueError("mount audit requires the unchanged supplied body origin")
    rows = []
    for prim in Usd.PrimRange(root):
        if any(attr.GetNumTimeSamples() for attr in prim.GetAttributes()):
            raise ValueError(f"mount audit cannot certify animated geometry: {prim.GetPath()}")
        if prim.IsInstance() or prim.IsA(UsdGeom.PointInstancer):
            raise ValueError(f"mount audit requires expanded explicit geometry: {prim.GetPath()}")
        if not prim.IsA(UsdGeom.Gprim):
            continue
        values = mesh_world_bounds(prim, transforms)
        if not np.isfinite(values).all() or np.any(values[1] < values[0]):
            raise ValueError(f"mount audit geometry has invalid bounds: {prim.GetPath()}")
        rows.append(
            {
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "bounds_body_m": values.tolist(),
                "visibility": str(UsdGeom.Imageable(prim).ComputeVisibility()),
            }
        )
    if not rows:
        raise ValueError("mount audit source has no bounded geometry")
    boxes = np.asarray([row["bounds_body_m"] for row in rows])
    combined = np.stack((boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)))
    if any(sha256(path) != expected for path, expected in pins):
        raise ValueError("mount audit source changed during inspection")
    return {
        "schema": "observatory-veritas-geometry-inventory-v1",
        "sources": [{"path": str(path), "sha256": expected} for path, expected in pins],
        "vehicle_path": str(root.GetPath()),
        "frame": json.loads((directory / record["engineering"]).read_text())["frame"],
        "bounds_body_m": combined.tolist(),
        "geometry": rows,
        "implementation_sha256": sha256(__file__),
        "qualification": "Static conservative bounds from transformed polygon points including hidden geometry; authored extents are ignored and instances/subdivision refused; no contact, structural, deployment or renderer-displacement certification",
    }


def wrench_matrix(engineering_record, center_of_mass_body_m):
    center = np.asarray(center_of_mass_body_m, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("invalid body-frame center of mass")
    return np.array(
        [
            row["thrust_direction_body"] + np.cross(np.asarray(row["position_body_m"]) - center, row["thrust_direction_body"]).tolist()
            for row in engineering_record["propulsion"]["thrusters"]
        ]
    ).T


def transfer_engine(stage, root, transfer_spec):
    """Resolve the single transfer engine and its tank from the aft bus face; returns the derived block with the mass components it adds, or None without a transfer section."""
    if transfer_spec is None:
        return None
    thruster = transfer_spec["thruster"]
    mount = transfer_spec["mount"]
    face_axis = {"X": 0, "Y": 1, "Z": 2}[mount["face"][1]]
    face_sign = -1 if mount["face"][0] == "-" else 1
    thrust = np.asarray(mount["thrust_direction_body"], dtype=float)
    exhaust = np.asarray(mount["exhaust_direction_body"], dtype=float)
    if not np.allclose(thrust, -exhaust) or not np.isclose(np.linalg.norm(thrust), 1) or not np.isclose(thrust[face_axis], -face_sign):
        raise ValueError("transfer engine must thrust through the mounting face along the face normal")
    box = bounds(stage, root + "/" + mount["structure"])
    face_center = box.mean(axis=0)
    face_center[face_axis] = box[0 if face_sign < 0 else 1, face_axis]
    length = float(thruster["engine_length_m"])
    exit_position = face_center + exhaust * length
    engine_center = face_center + exhaust * (length / 2)
    envelope = np.full(3, float(thruster["exit_diameter_m"]))
    envelope[face_axis] = length
    tank = transfer_spec["tank"]
    tank_dry = parameter(tank, "dry_mass_kg", "OBS_VERITAS_TANK_")
    propellant = parameter(transfer_spec, "initial_propellant_kg", "OBS_VERITAS_TRANSFER_")
    components = [
        {
            "name": "transfer_engine",
            "mass_kg": float(thruster["mass_kg"]),
            "center_m": engine_center.tolist(),
            "inertia_com_kg_m2": box_inertia(float(thruster["mass_kg"]), envelope).tolist(),
            "basis": "datasheet engine mass over the engine length and exit diameter envelope on the aft bus face",
        },
        {
            "name": "transfer_tank",
            "mass_kg": tank_dry,
            "center_m": tank["center_m"],
            "inertia_com_kg_m2": box_inertia(tank_dry, tank["dimensions_m"]).tolist(),
            "basis": tank["dry_mass_kg"]["basis"],
        },
    ]
    return {
        **{key: value for key, value in transfer_spec.items() if key not in ("tank", "initial_propellant_kg")},
        "tank": {**tank, "dry_mass_kg": tank_dry},
        "initial_propellant_kg": propellant,
        "engine": {
            "name": thruster["name"],
            "position_body_m": exit_position.tolist(),
            "center_body_m": engine_center.tolist(),
            "thrust_direction_body": thrust.tolist(),
            "exhaust_direction_body": exhaust.tolist(),
            "maximum_thrust_n": float(thruster["steady_state_thrust_n"]),
            "specific_impulse_s": float(thruster["specific_impulse_s"]),
            "minimum_impulse_bit_ns": float(thruster["minimum_impulse_bit_ns"]),
            "valve_power_w": float(thruster["valve_power_w"]),
            "mass_flow_kg_s": float(thruster["steady_state_thrust_n"] / (thruster["specific_impulse_s"] * STANDARD_GRAVITY_M_S2)),
        },
        "components": components,
    }


def engineering(stage, spec):
    root = spec["source"]["vehicle_root"]
    mass_spec = spec["mass_model"]
    propulsion = spec["propulsion"]
    camera = spec["camera"]
    density = parameter(mass_spec, "density_kg_m3", "OBS_VERITAS_")
    thickness = parameter(mass_spec, "shell_thickness_m", "OBS_VERITAS_")
    components = []
    for path in mass_spec["shell_roots"]:
        box = bounds(stage, root + "/" + path)
        sides = box[1] - box[0]
        inner = sides - 2 * thickness
        if np.any(inner <= 0):
            raise ValueError("shell thickness exceeds source dimensions")
        outer_mass = density * np.prod(sides)
        inner_mass = density * np.prod(inner)
        components.append(
            {
                "name": path,
                "mass_kg": float(outer_mass - inner_mass),
                "center_m": box.mean(axis=0).tolist(),
                "inertia_com_kg_m2": (box_inertia(outer_mass, sides) - box_inertia(inner_mass, inner)).tolist(),
                "basis": "assumed hollow-box envelope; source geometry bounds, assumed density/thickness",
            }
        )
    for row in mass_spec["lumps"]:
        # a lump carried over from a published record keeps the inertia that record derived; every other lump is a box of its dimensions
        inertia = row["inertia_com_kg_m2"] if "inertia_com_kg_m2" in row else box_inertia(row["mass_kg"], row["dimensions_m"]).tolist()
        components.append({**row, "inertia_com_kg_m2": inertia})
    force = parameter(propulsion, "nominal_thrust_n", "OBS_VERITAS_")
    impulse = parameter(propulsion, "specific_impulse_s", "OBS_VERITAS_")
    head_mass = parameter(propulsion, "head_dry_mass_kg", "OBS_VERITAS_")
    thrusters = []
    # braking ports are appended after every source thruster, so the source thrusters keep their indices in the wrench matrix and in published records
    braking_selector = propulsion.get("braking_selector")
    braking_ports = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        path = str(prim.GetPath())
        if braking_selector and fnmatch.fnmatchcase(path, braking_selector):
            authored = prim.GetAttribute("inspector:exhaustDirectionBody")
            if not (authored and authored.HasAuthoredValue()):
                raise ValueError(f"braking port carries no authored exhaust axis: {path}")
            direction = np.asarray(authored.Get(), dtype=float)
            direction /= np.linalg.norm(direction)
            box = bounds(stage, path)
            braking_ports.append((path, np.asarray(prim.GetAttribute("inspector:exitPositionBodyM").Get(), dtype=float), direction, box))
            continue
        if fnmatch.fnmatchcase(path, propulsion["bell_selector"]):
            box = bounds(stage, path)
            throat = bounds(stage, str(prim.GetParent().GetPath()) + "/DarkThroat")
            direction = box.mean(axis=0) - throat.mean(axis=0)
            direction /= np.linalg.norm(direction)
            axis = int(np.argmax(abs(direction)))
            if not np.isclose(abs(direction[axis]), 1, atol=knob("OBS_VERITAS_AXIS_TOLERANCE", 1e-5)):
                raise ValueError(f"nozzle axis is not supported by source geometry: {path}")
            direction = np.eye(3)[axis] * np.sign(direction[axis])
            position = box.mean(axis=0)
            position[axis] = box[1 if direction[axis] > 0 else 0, axis]
        elif fnmatch.fnmatchcase(path, propulsion["axial_selector"]):
            box = bounds(stage, path)
            authored = prim.GetAttribute("inspector:exhaustDirectionBody")
            if authored and authored.HasAuthoredValue():
                # a rebuilt embedded axial thruster records its canted nozzle's exit and exhaust axis in the body frame
                direction = np.asarray(authored.Get(), dtype=float)
                direction /= np.linalg.norm(direction)
                position = np.asarray(prim.GetAttribute("inspector:exitPositionBodyM").Get(), dtype=float)
            else:
                position = box.mean(axis=0)
                direction = np.array([0.0, 0.0, np.sign(position[2])])
                position[2] = box[1 if direction[2] > 0 else 0, 2]
        else:
            continue
        thrusters.append(
            {
                "name": path.removeprefix(root + "/"),
                "source_prim": path,
                "position_body_m": position.tolist(),
                "exhaust_direction_body": direction.tolist(),
                "thrust_direction_body": (-direction).tolist(),
                "maximum_thrust_n": force,
            }
        )
        components.append(
            {
                "name": path,
                "mass_kg": head_mass,
                "center_m": box.mean(axis=0).tolist(),
                "inertia_com_kg_m2": box_inertia(head_mass, box[1] - box[0]).tolist(),
                "basis": "NASA reference head mass distributed over authored nozzle envelope",
            }
        )
    if not thrusters:
        raise ValueError("no source-supported thruster mounts found")
    for path, position, direction, box in braking_ports:
        thrusters.append(
            {
                "name": path.removeprefix(root + "/"),
                "source_prim": path,
                "position_body_m": position.tolist(),
                "exhaust_direction_body": direction.tolist(),
                "thrust_direction_body": (-direction).tolist(),
                "maximum_thrust_n": force,
            }
        )
        components.append(
            {
                "name": path,
                "mass_kg": head_mass,
                "center_m": box.mean(axis=0).tolist(),
                "inertia_com_kg_m2": box_inertia(head_mass, box[1] - box[0]).tolist(),
                "basis": "NASA reference head mass distributed over the authored braking nozzle envelope",
            }
        )
    transfer = transfer_engine(stage, root, spec.get("transfer_propulsion"))
    if transfer is not None:
        components.extend(transfer.pop("components"))
    dry = combine_mass(components)
    propellant = parameter(propulsion, "initial_propellant_kg", "OBS_VERITAS_")
    stores = [
        {
            "name": "nitrogen_kg",
            "mass_kg": propellant,
            "center_m": propulsion["propellant_center_m"],
            "inertia_com_kg_m2": box_inertia(propellant, propulsion["propellant_dimensions_m"]).tolist(),
            "basis": "assumed uniform tank contents; depletion requires recomputing COM and inertia",
        }
    ]
    if transfer is not None:
        stores.append(
            {
                "name": "hydrazine_kg",
                "mass_kg": transfer["initial_propellant_kg"],
                "center_m": transfer["tank"]["center_m"],
                "inertia_com_kg_m2": box_inertia(transfer["initial_propellant_kg"], transfer["tank"]["dimensions_m"]).tolist(),
                "basis": "assumed uniform tank contents; depletion requires recomputing COM and inertia",
            }
        )
    wet = combine_mass(components + stores)
    if transfer is not None:
        transfer["delta_v_capability_m_s"] = float(
            transfer["thruster"]["specific_impulse_s"] * STANDARD_GRAVITY_M_S2 * np.log(wet["mass_kg"] / (wet["mass_kg"] - transfer["initial_propellant_kg"]))
        )
        allocation = float(sum(value for key, value in transfer["delta_v_allocation_m_s"].items() if key != "basis"))
        transfer["delta_v_allocation_total_m_s"] = allocation
        transfer["delta_v_margin_fraction"] = float(transfer["delta_v_capability_m_s"] / allocation - 1)
        if transfer["delta_v_capability_m_s"] <= allocation:
            raise ValueError(
                f"transfer propellant {transfer['initial_propellant_kg']} kg gives {transfer['delta_v_capability_m_s']:.1f} m/s, below the {allocation:.1f} m/s allocation"
            )
        transfer["initial_acceleration_m_s2"] = float(transfer["thruster"]["steady_state_thrust_n"] / wet["mass_kg"])
    center = np.asarray(wet["center_of_mass_body_m"])
    matrix = np.array(
        [row["thrust_direction_body"] + np.cross(np.asarray(row["position_body_m"]) - center, row["thrust_direction_body"]).tolist() for row in thrusters]
    ).T
    if np.linalg.matrix_rank(matrix) != 6:
        raise ValueError("source-supported actuator geometry lacks six-axis wrench span")
    mounts = []
    resolved_camera = {key: parameter(camera, key, "OBS_VERITAS_") for key, value in camera.items() if isinstance(value, dict) and "value" in value}
    if not camera["source_exposure_range_s"][0] <= resolved_camera["exposure_s"] <= camera["source_exposure_range_s"][1]:
        raise ValueError("exposure lies outside reference camera range")
    if not camera["source_f_number_range"][0] <= resolved_camera["f_number"] <= camera["source_f_number_range"][1]:
        raise ValueError("f-number lies outside reference lens range")
    if resolved_camera["near_clip_m"] >= resolved_camera["far_clip_m"]:
        raise ValueError("camera clipping interval is empty")
    pitch = float(camera["pixel_pitch_m"])
    focal = float(camera["focal_length_m"])
    pixels = np.array(camera["resolution_pixels"])
    if min(pitch, focal) <= 0 or np.any(pixels <= 0):
        raise ValueError("camera dimensions must be positive")
    aperture = pixels * pitch
    for path in camera["mounts"]:
        lens = bounds(stage, root + "/" + path + "/Lens")
        baffle = bounds(stage, root + "/" + path + "/BlackBaffle")
        position = lens.mean(axis=0)
        position[1] = baffle[1, 1] + parameter(camera, "entrance_pupil_clearance_m", "OBS_VERITAS_")
        mounts.append(
            {
                "name": path.rsplit("/", 1)[-1],
                "source_prim": root + "/" + path,
                "position_body_m": position.tolist(),
                "camera_to_body_rotation": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                "optical_axis_body": [0, 1, 0],
                "up_body": [0, 0, 1],
            }
        )
    return {
        "schema": DERIVED_SCHEMA,
        "qualification": spec["status"],
        "frame": spec["frame"],
        "dry": dry,
        "initial_wet": wet,
        "stores": {row["name"]: {"initial_kg": row["mass_kg"], "center_m": row["center_m"]} for row in stores},
        "transfer_propulsion": transfer,
        "propulsion": {
            **propulsion,
            "nominal_thrust_n": force,
            "specific_impulse_s": impulse,
            "initial_propellant_kg": propellant,
            "minimum_on_time_s": parameter(propulsion, "minimum_on_time_s", "OBS_VERITAS_"),
            "command_delay_s": parameter(propulsion, "command_delay_s", "OBS_VERITAS_"),
            "minimum_impulse_ns": force * parameter(propulsion, "minimum_on_time_s", "OBS_VERITAS_"),
            "thrusters": thrusters,
            "wrench_matrix_about_initial_com": matrix.tolist(),
            "rank": 6,
            "qualification": "rank establishes linear span only; nonnegative allocation, plume safety and encounter feasibility need separate checks",
        },
        "camera": {
            **camera,
            "resolved": resolved_camera,
            "aperture_m": aperture.tolist(),
            "intrinsics_pixels": [[focal / pitch, 0, pixels[0] / 2], [0, focal / pitch, pixels[1] / 2], [0, 0, 1]],
            "horizontal_fov_rad": float(2 * np.arctan(aperture[0] / (2 * focal))),
            "vertical_fov_rad": float(2 * np.arctan(aperture[1] / (2 * focal))),
            "mounts": mounts,
        },
        "safety": spec["safety"],
        "radiation_pressure": spec["radiation_pressure"],
        "body_bounds_m": body_bounds(stage, root, spec.get("declared_body_bounds_m")).tolist(),
        "resolved_mass_parameters": {"density_kg_m3": density, "shell_thickness_m": thickness},
    }


def build_adapter(source_usdz, output_directory, specification_path):
    source = Path(source_usdz).resolve()
    destination = Path(output_directory).resolve()
    spec_path = Path(specification_path).resolve()
    spec = json.loads(spec_path.read_text())
    if spec["schema"] != ENGINEERING_SCHEMA or sha256(source) != spec["source"]["sha256"]:
        raise ValueError("VERITAS source differs from its pinned engineering specification")
    if destination.exists():
        raise FileExistsError(f"use a fresh immutable candidate: {destination}")
    destination.mkdir(parents=True)
    shutil.copy2(source, destination / "source.usdz")
    shutil.copy2(spec_path, destination / "specification.json")
    retained = destination / "source.usdz"
    stage = Usd.Stage.Open(str(retained))
    if stage.GetCompositionErrors():
        raise ValueError(f"source composition errors: {stage.GetCompositionErrors()}")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("source is not metre/Z; refuse inferred conversion")
    vehicle = stage.GetPrimAtPath(spec["source"]["vehicle_root"])
    if vehicle.GetVariantSet("inspectionPose").GetVariantSelection() != spec["source"]["default_pose"]:
        raise ValueError("source reference pose differs from engineering specification")
    derived = engineering(stage, spec)
    flat = stage.Flatten()
    copied = Usd.Stage.Open(flat)
    for child in list(copied.GetDefaultPrim().GetChildren()):
        if child.GetName() not in ("VeritasH", "Looks"):
            copied.RemovePrim(child.GetPath())
    for key in ("startTimeCode", "endTimeCode", "timeCodesPerSecond", "renderSettingsPrimPath"):
        copied.ClearMetadata(key)
    for prim in copied.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTimeSamples():
                raise ValueError(f"unexpected vehicle animation at {attr.GetPath()}")
    assets = []
    with ZipFile(retained) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("unsafe package member path")
            if path.parts[0] != "textures":
                continue
            output = destination / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(name))
            assets.append({"path": name, "bytes": output.stat().st_size, "sha256": sha256(output)})

    def local_texture(asset):
        if "[" in asset and asset.endswith("]"):
            member = asset.split("[", 1)[1][:-1]
            if member not in {row["path"] for row in assets}:
                raise ValueError(f"unretained texture dependency: {asset}")
            return member
        if asset:
            raise ValueError(f"unexpected external asset dependency: {asset}")
        return asset

    UsdUtils.ModifyAssetPaths(flat, local_texture)
    output = destination / "veritas_h.usdc"
    flat.Export(str(destination / ".partial.usdc"))
    os.replace(destination / ".partial.usdc", output)
    check = Usd.Stage.Open(str(output))
    _, dependencies, unresolved = UsdUtils.ComputeAllDependencies(str(output))
    if unresolved or check.GetCompositionErrors():
        raise ValueError(f"adapter dependency failure: {unresolved}")
    atomic_json(destination / "engineering.json", derived)
    record = {
        "schema": "observatory-veritas-adapter-v1",
        "created_at_utc": utc(),
        "source": {"path": str(source), "sha256": sha256(source), "retained_path": "source.usdz"},
        "specification_sha256": sha256(spec_path),
        "implementation_sha256": sha256(Path(__file__)),
        "stage": "veritas_h.usdc",
        "stage_sha256": sha256(output),
        "engineering": "engineering.json",
        "engineering_sha256": sha256(destination / "engineering.json"),
        "textures": assets,
        "default_prim": "/World",
        "vehicle_path": "/World/VeritasH",
        "mesh_count": sum(p.IsA(UsdGeom.Mesh) for p in check.Traverse()),
        "material_count": sum(p.IsA(UsdShade.Material) for p in check.Traverse()),
        "bounds_m": derived["body_bounds_m"],
        "processing": "flatten static referenceH vehicle and every material; remove Studio/Cameras/RenderSettings and presentation timeline; texture bytes unchanged; no rigid-body solver added",
        "source_limitations": dict(stage.GetRootLayer().customLayerData),
        "native_acceptance": "pending",
        "distribution": "supplied reconstruction; source image/license provenance remains with asset owner, not established by adapter",
    }
    atomic_json(destination / "manifest.json", record)
    print(
        f"VERITAS adapter ready path={output} meshes={record['mesh_count']} textures={len(assets)} dry_mass_kg={derived['dry']['mass_kg']} engineering=assumed native=pending",
        flush=True,
    )
    return {
        "directory": str(destination),
        "stage": str(output),
        "manifest": str(destination / "manifest.json"),
        "engineering": str(destination / "engineering.json"),
    }


def _face_vertex_normals(mesh):
    """Expand static polygon normals without changing their magnitude, direction, or corner order."""
    path = str(mesh.GetPath())
    if mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none:
        raise ValueError(f"normal translation requires a polygonal mesh: {path}")
    if UsdGeom.PrimvarsAPI(mesh).GetPrimvar("normals"):
        raise ValueError(f"primvars:normals takes precedence; refuse ambiguous normal translation: {path}")
    attrs = (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr(), mesh.GetNormalsAttr())
    if any(attr.GetNumTimeSamples() for attr in attrs):
        raise ValueError(f"normal translation requires static topology, points, and normals: {path}")
    points, counts, indices, normals = (np.asarray(attr.Get()) for attr in attrs)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f"normal translation requires finite mesh points: {path}")
    if (
        counts.ndim != 1
        or indices.ndim != 1
        or counts.dtype.kind not in "iu"
        or indices.dtype.kind not in "iu"
        or not len(counts)
        or np.any(counts < 3)
        or counts.sum() != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(points))
    ):
        raise ValueError(f"normal translation requires valid polygon topology: {path}")
    interpolation = mesh.GetNormalsInterpolation()
    expected = {
        UsdGeom.Tokens.constant: 1,
        UsdGeom.Tokens.uniform: len(counts),
        UsdGeom.Tokens.vertex: len(points),
        UsdGeom.Tokens.varying: len(points),
        UsdGeom.Tokens.faceVarying: len(indices),
    }
    if interpolation not in expected or normals.shape != (expected[interpolation], 3) or not np.isfinite(normals).all():
        raise ValueError(f"normal translation requires valid {interpolation} normals: {path}")
    if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        corners = normals[indices]
    elif interpolation == UsdGeom.Tokens.uniform:
        corners = np.repeat(normals, counts, axis=0)
    elif interpolation == UsdGeom.Tokens.constant:
        corners = np.repeat(normals, len(indices), axis=0)
    else:
        corners = normals.copy()
    if np.any(np.all(corners == 0, axis=1)):
        raise ValueError(f"normal translation refuses zero corner normals: {path}")
    return corners


def author_face_varying_normals(stage, vehicle_path):
    """Author an equivalent uniform normal representation in the composition edit layer only."""
    root = stage.GetPrimAtPath(vehicle_path)
    if not root:
        raise ValueError(f"normal translation vehicle is absent: {vehicle_path}")
    target = stage.GetEditTarget()
    layer = target.GetLayer()
    if not layer.permissionToEdit:
        raise ValueError(f"normal translation edit layer is read-only: {layer.identifier}")
    plans = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        corners = _face_vertex_normals(mesh)
        attr = mesh.GetNormalsAttr()
        mapped = target.MapToSpecPath(attr.GetPath())
        if not mapped:
            raise ValueError(f"normal translation cannot map attribute into the edit layer: {attr.GetPath()}")
        row = {
            "path": str(prim.GetPath()),
            "source_interpolation": mesh.GetNormalsInterpolation(),
            "source_normal_count": len(attr.Get()),
            "corner_count": len(corners),
            "corner_normals_sha256": hashlib.sha256(corners.tobytes()).hexdigest(),
        }
        plans.append((mapped, Vt.Vec3fArray.FromNumpy(corners), attr.GetTypeName(), attr.GetVariability(), attr.IsCustom(), row))
    if not plans:
        raise ValueError(f"normal translation found no vehicle meshes: {vehicle_path}")
    with Sdf.ChangeBlock():
        for path, values, kind, variability, custom, _ in plans:
            owner = Sdf.CreatePrimInLayer(layer, path.GetPrimPath())
            spec = layer.GetAttributeAtPath(path) or Sdf.AttributeSpec(owner, path.name, kind, variability, custom)
            spec.default = values
            spec.SetInfo("interpolation", UsdGeom.Tokens.faceVarying)
    return {
        "schema": "observatory-veritas-normal-representation-v1",
        "vehicle_prim": str(root.GetPath()),
        "edit_layer": layer.identifier,
        "interpolation": "faceVarying",
        "mesh_count": len(plans),
        "meshes": [plan[-1] for plan in plans],
        "qualification": "exact corner-value expansion only; source assets, points, topology, transforms, materials and primvars unchanged; native shading and warning acceptance requires separate evidence",
    }


def compose_veritas(stage, parent_path, adapter_manifest):
    manifest_path = Path(adapter_manifest)
    directory = manifest_path.parent
    record = json.loads(manifest_path.read_text())
    if record["schema"] != "observatory-veritas-adapter-v1":
        raise ValueError("unsupported VERITAS adapter manifest")
    for name, digest in [
        (record["stage"], record["stage_sha256"]),
        (record["engineering"], record["engineering_sha256"]),
        (record["source"]["retained_path"], record["source"]["sha256"]),
        ("specification.json", record["specification_sha256"]),
    ] + [(row["path"], row["sha256"]) for row in record["textures"]]:
        if sha256(directory / name) != digest:
            raise ValueError(f"VERITAS adapter bytes changed: {name}")
    units = UsdGeom.GetStageMetersPerUnit(stage)
    if not np.isfinite(units) or units <= 0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("compose requires positive units and Z up")
    if stage.GetPrimAtPath(parent_path):
        raise ValueError("VERITAS parent already exists")
    target = stage.GetEditTarget()
    layer = target.GetLayer()
    mapped = target.MapToSpecPath(Sdf.Path(parent_path))
    if not layer.permissionToEdit or not mapped:
        raise ValueError("VERITAS composition requires a writable mapped edit target")
    # Flatten privately so render delegates never encounter a weaker vertex-normal opinion.
    assembly = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(assembly, parent_path).GetPrim()
    asset = UsdGeom.Xform.Define(assembly, parent_path + "/MetersToStage")
    asset.GetPrim().GetReferences().AddReference(str(directory / record["stage"]), record["default_prim"])
    asset.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1 / units))
    parent.CreateAttribute("observatory:engineeringSpecification", Sdf.ValueTypeNames.String).Set(str(directory / record["engineering"]))
    parent.CreateAttribute("observatory:sourceQualification", Sdf.ValueTypeNames.String).Set(record["source_limitations"]["geometryStatus"])
    if assembly.GetCompositionErrors():
        raise ValueError(f"VERITAS composition errors: {assembly.GetCompositionErrors()}")
    vehicle_path = Sdf.Path(record["vehicle_path"]).ReplacePrefix(Sdf.Path(record["default_prim"]), asset.GetPath())
    author_face_varying_normals(assembly, vehicle_path)
    correction = correct_photometric_power(assembly, vehicle_path, units)
    parent.CreateAttribute("observatory:photometricUnitCorrection", Sdf.ValueTypeNames.String).Set(json.dumps(correction, sort_keys=True))
    asset.GetPrim().CreateAttribute("observatory:compositionRepresentation", Sdf.ValueTypeNames.Token).Set("flattened-face-varying-v1")
    asset.GetPrim().CreateAttribute("observatory:sourceAdapter", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(directory / record["stage"])))
    prepared = assembly.Flatten()
    with Sdf.ChangeBlock():
        Sdf.CreatePrimInLayer(layer, mapped)
        Sdf.CopySpec(prepared, parent_path, layer, mapped)
    if stage.GetCompositionErrors():
        raise ValueError(f"VERITAS composition errors: {stage.GetCompositionErrors()}")
    return stage.GetPrimAtPath(parent_path)


def photometric_units():
    """The accepted composition of the inspector's metre-authored lights onto the kilometre world (config/observatory/photometric_units.json); OBS_PHOTOMETRIC_LIGHT_MODE and OBS_PHOTOMETRIC_POWER_SCALE override it."""
    from .layout import package_root

    record = json.loads((package_root() / "config/observatory/photometric_units.json").read_text())
    if record.get("schema") != "observatory-photometric-units-v1":
        raise ValueError("unknown photometric units schema")
    mode = str(knob("OBS_PHOTOMETRIC_LIGHT_MODE", record["mode"]))
    scale = float(knob("OBS_PHOTOMETRIC_POWER_SCALE", record["power_scale"]))
    if mode not in ("published", "scaled"):
        raise ValueError(f"unknown photometric light mode {mode}; published keeps the asset's authoring, scaled multiplies photometric:power by the measured scale")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("photometric power scale must be finite and positive")
    if mode == "scaled" and not record.get("evidence"):
        raise ValueError("the scaled light mode needs the probe evidence that measured its scale")
    return {**record, "mode": mode, "power_scale": scale}


def correct_photometric_power(stage, root_path, stage_units_m):
    """Compose every metre-authored light under the vehicle as the photometric unit record says for this stage unit, and record the basis on each light."""
    # measured, not derived (tools/observatory/probe_photometric_units.py): carried onto the 1000 m per unit world the floodlight lit a plate 1.01e5 times its metre-stage illuminance
    # at 25 m and whitened every face of the target in sweep eedc7c70; no authoring follows the inverse square there, so the power is scaled at the survey clearance
    units = photometric_units()
    scaled = units["mode"] == "scaled" and stage_units_m != 1.0
    lights = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)) if prim.HasAPI(UsdLux.LightAPI) or prim.GetTypeName().endswith("Light")]

    def is_point(prim):
        # a point sphere light falls off as the inverse square on every stage unit, so it composes as authored; a disk light keeps the measured scale
        return prim.IsA(UsdLux.SphereLight) and bool(UsdLux.SphereLight(prim).GetTreatAsPointAttr().Get())

    if scaled and any(not is_point(prim) for prim in lights) and float(stage_units_m) != float(units["stage_units_m"]):
        raise ValueError(f"lights composed onto a {stage_units_m} m per unit stage, but the power scale was measured on {units['stage_units_m']} m per unit; measure it for this stage first")
    rows = []
    for prim in lights:
        point = is_point(prim)
        light_scaled = scaled and not point
        row = {"path": str(prim.GetPath()), "mode": "scaled" if light_scaled else ("point" if point else "published")}
        power = prim.GetAttribute("photometric:power")
        if light_scaled and power and power.HasAuthoredValue():
            source = float(power.Get())
            power.Set(source * units["power_scale"])
            prim.CreateAttribute("observatory:photometricPowerSourceLm", Sdf.ValueTypeNames.Double).Set(source)
            prim.CreateAttribute("observatory:photometricPowerScale", Sdf.ValueTypeNames.Double).Set(units["power_scale"])
            prim.CreateAttribute("observatory:photometricCalibrationDistanceM", Sdf.ValueTypeNames.Double).Set(float(units["calibration_distance_m"]))
            row["power"] = {"source_lm": source, "composed": source * units["power_scale"]}
        prim.CreateAttribute("observatory:photometricLightMode", Sdf.ValueTypeNames.Token).Set(row["mode"])
        rows.append(row)
    any_scaled = any(row["mode"] == "scaled" for row in rows)
    return {
        "schema": "observatory-photometric-unit-correction-v5",
        "mode": "scaled" if any_scaled else ("point" if rows and all(row["mode"] == "point" for row in rows) else "published"),
        "stage_units_m": float(stage_units_m),
        "power_scale": units["power_scale"] if any_scaled else 1.0,
        "calibration_distance_m": float(units["calibration_distance_m"]),
        "evidence": [{key: row[key] for key in ("attempt_relative_path", "sha256", "job_id")} for row in units.get("evidence", [])],
        "lights": rows,
    }


class GeometryIntegrityError(ValueError):
    def __init__(self, report):
        self.report = report
        paths = sorted({row["path"] for row in report["differences"]})
        super().__init__(f"VERITAS geometry differs from its accepted adapter: {len(report['differences'])} differences at {paths}")


def geometry_integrity(stage, parent_path, adapter_manifest):
    """Compare the composed static vehicle with the verified adapter without changing either stage."""
    manifest = Path(adapter_manifest).resolve()
    record = json.loads(manifest.read_text())
    if record["schema"] != "observatory-veritas-adapter-v1":
        raise ValueError("unsupported VERITAS adapter manifest")
    source_path = (manifest.parent / record["stage"]).resolve()
    if not source_path.is_relative_to(manifest.parent) or sha256(source_path) != record["stage_sha256"]:
        raise ValueError("VERITAS adapter stage checksum changed before geometry validation")
    source = Usd.Stage.Open(str(source_path))
    if source.GetRootLayer().dirty or source.GetCompositionErrors():
        raise ValueError("VERITAS reference adapter has unsaved edits or composition errors")
    tolerances = {
        key: float(knob(name, 0.0))
        for key, name in (
            ("matrix_atol", "OBS_VERITAS_GEOMETRY_MATRIX_ATOL"),
            ("point_atol_m", "OBS_VERITAS_GEOMETRY_POINT_ATOL_M"),
            ("rtol", "OBS_VERITAS_GEOMETRY_RTOL"),
        )
    }
    if any(not np.isfinite(value) or value < 0 for value in tolerances.values()):
        raise ValueError("VERITAS geometry tolerances must be finite and nonnegative")
    source_root = Sdf.Path(record["vehicle_path"])
    default_root = Sdf.Path(record["default_prim"])
    if not source_root.HasPrefix(default_root) or source_root == default_root:
        raise ValueError("VERITAS vehicle must be below its adapter default prim")
    live_root = source_root.ReplacePrefix(default_root, Sdf.Path(parent_path).AppendChild("MetersToStage"))
    expected_root = source.GetPrimAtPath(source_root)
    actual_root = stage.GetPrimAtPath(live_root)
    if not expected_root or UsdGeom.GetStageMetersPerUnit(source) != 1:
        raise ValueError("VERITAS reference vehicle is absent or does not use metres")
    expected = {str(p.GetPath().MakeRelativePath(source_root)): p for p in Usd.PrimRange(expected_root, Usd.PrimAllPrimsPredicate)}
    actual = {str(p.GetPath().MakeRelativePath(live_root)): p for p in Usd.PrimRange(actual_root, Usd.PrimAllPrimsPredicate)} if actual_root else {}
    differences = []

    def difference(path, field, **details):
        differences.append({"path": str(path), "field": field, **details})

    def numeric(path, field, left, right, atol):
        a = np.asarray(left)
        b = np.asarray(right)
        if a.shape != b.shape or a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf":
            difference(path, field, expected_shape=list(a.shape), actual_shape=list(b.shape), reason="missing or incompatible numeric values")
            return
        if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, rtol=tolerances["rtol"], atol=atol):
            delta = np.abs(a.astype(float) - b.astype(float))
            maximum = float(np.max(delta)) if delta.size and np.isfinite(delta).all() else None
            difference(
                path,
                field,
                expected_shape=list(a.shape),
                actual_shape=list(b.shape),
                maximum_absolute_difference=maximum,
                reason="numeric values differ or are nonfinite",
            )

    articulations = []

    def articulated(path, source_prim, lx, rx, driven):
        """An articulated prim keeps its op stack and every static op; its driven op may take any value inside the travel the asset declares."""
        left_ops, right_ops = lx.GetOrderedXformOps(), rx.GetOrderedXformOps()
        names = [op.GetOpName() for op in left_ops]
        if names != [op.GetOpName() for op in right_ops]:
            difference(path, "xformOpOrder", expected=names, actual=[op.GetOpName() for op in right_ops], reason="articulated op stack changed")
            return
        for a, b in zip(left_ops, right_ops, strict=True):
            if a.GetOpName() != driven:
                numeric(path, a.GetOpName(), a.Get(), b.Get(), tolerances["matrix_atol"])
                continue
            lo, hi = (float(v) for v in source_prim.GetAttribute("inspector:driveLimitsRad").Get())
            sign = float(source_prim.GetAttribute("inspector:driveSign").Get())
            value = b.Get()
            angle = math.radians(float(value)) * sign if value is not None else float("nan")
            slack = float(knob("OBS_VERITAS_ARTICULATION_LIMIT_TOLERANCE_RAD", 1e-9))
            if not np.isfinite(angle) or not lo - slack <= angle <= hi + slack:
                difference(path, driven, limits_rad=[lo, hi], actual_rad=angle, reason="articulation outside its declared travel")
            articulations.append({"path": str(path), "op": driven, "angle_rad": angle, "limits_rad": [lo, hi]})

    for relative in sorted(set(expected) | set(actual)):
        path = live_root.AppendPath(relative)
        if relative not in actual:
            difference(path, "prim", reason="missing source prim")
            continue
        if relative not in expected:
            difference(path, "prim", reason="extra composed prim")
            continue
        left = expected[relative]
        right = actual[relative]
        for field, a, b in (
            ("type", left.GetTypeName(), right.GetTypeName()),
            ("active", left.IsActive(), right.IsActive()),
            ("defined", left.IsDefined(), right.IsDefined()),
        ):
            if a != b:
                difference(path, field, expected=a, actual=b)
        lx = UsdGeom.Xformable(left)
        rx = UsdGeom.Xformable(right)
        if bool(lx) != bool(rx):
            difference(path, "xformable", expected=bool(lx), actual=bool(rx))
        elif lx:
            try:
                if lx.GetResetXformStack() != rx.GetResetXformStack():
                    difference(path, "resetXformStack", expected=lx.GetResetXformStack(), actual=rx.GetResetXformStack())
                driven = left.GetAttribute("inspector:driveOp").Get() if left.HasAttribute("inspector:driveOp") else None
                if driven:
                    articulated(path, left, lx, rx, driven)
                else:
                    numeric(path, "local_transform", lx.GetLocalTransformation(), rx.GetLocalTransformation(), tolerances["matrix_atol"])
                for owner, xform in (("reference", lx), ("composed", rx)):
                    for op in xform.GetOrderedXformOps():
                        if op.GetAttr().GetNumTimeSamples():
                            difference(path, op.GetOpName(), reason=f"{owner} vehicle transform has time samples")
            except Exception as exc:
                difference(path, "local_transform", reason=f"{type(exc).__name__}: {exc}")
        if left.IsA(UsdGeom.Mesh) and right.IsA(UsdGeom.Mesh):
            for field, atol in (("points", tolerances["point_atol_m"]), ("faceVertexCounts", None), ("faceVertexIndices", None)):
                a = left.GetAttribute(field)
                b = right.GetAttribute(field)
                if a.GetNumTimeSamples() or b.GetNumTimeSamples():
                    difference(path, field, reason="static mesh attribute has time samples")
                if atol is None:
                    if not np.array_equal(np.asarray(a.Get()), np.asarray(b.Get())):
                        difference(path, field, reason="topology differs")
                else:
                    numeric(path, field, a.Get(), b.Get(), atol)
    return {
        "schema": "observatory-veritas-geometry-integrity-v1",
        "passed": not differences,
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "stage": str(source_path),
        "stage_sha256": record["stage_sha256"],
        "vehicle_prim": str(live_root),
        "source_vehicle_prim": str(source_root),
        "expected_prim_count": len(expected),
        "actual_prim_count": len(actual),
        "tolerances": tolerances,
        "differences": differences,
        "articulations": articulations,
        "qualification": "source vehicle prim inventory, local transforms, reset stacks and mesh points/topology; articulated prims by op stack, static ops and declared travel; excludes solver-owned parent pose, unit wrapper, sensors, materials, illumination and renderer outputs; no implicit repair",
    }


def require_geometry_integrity(stage, parent_path, adapter_manifest):
    """Refuse a divergent vehicle while retaining its complete read-only diagnostic report."""
    report = geometry_integrity(stage, parent_path, adapter_manifest)
    if not report["passed"]:
        raise GeometryIntegrityError(report)
    return report


def camera_engineering(engineering_record, camera_path):
    """The engineering record a mounted camera's calibration and mount read: the record itself for a navigation mount, or for a v3 payload telephoto the same shape carrying that camera's optics, its daylight exposure at its own f-number, and its mount alone."""
    name = str(camera_path).rsplit("/", 1)[-1]
    payload = next((c for c in (engineering_record.get("payload_v3") or {}).get("cameras", []) if c["name"] == name and c["role"] != "navigation"), None)
    if payload is None:
        return engineering_record
    nav = engineering_record["camera"]
    axis, up = np.asarray(payload["optical_axis_body"], dtype=float), np.asarray(payload["up_body"], dtype=float)
    rotation = np.column_stack([np.cross(axis, up), up, -axis])
    aperture = np.asarray(payload["resolution_pixels"], dtype=float) * float(payload["pixel_pitch_m"])
    resolved = {**nav["resolved"], "f_number": float(payload["f_number"]), "focus_distance_m": float(payload["focus_distance_m"]), "near_clip_m": float(payload["near_clip_m"]), "far_clip_m": float(payload["far_clip_m"]),
                "exposure_s": float(nav["resolved"]["exposure_s"]) * (float(payload["f_number"]) / float(nav["resolved"]["f_number"])) ** 2}
    camera = {**nav, "focal_length_m": float(payload["focal_length_m"]), "pixel_pitch_m": float(payload["pixel_pitch_m"]), "resolution_pixels": list(payload["resolution_pixels"]), "aperture_m": aperture.tolist(), "resolved": resolved,
              "reference_hardware": payload["reference_hardware"], "mounts": [{"name": name, "source_prim": payload["path"], "position_body_m": list(payload["position_body_m"]), "camera_to_body_rotation": rotation.tolist(), "optical_axis_body": axis.tolist(), "up_body": up.tolist()}]}
    return {**engineering_record, "camera": camera}


def payload_camera_names(engineering_record):
    """The v3 payload cameras the observatory mounts as visible-light sensors beside the navigation mounts."""
    # the LWIR cameras are mounted as thermal sensors by author_thermal_sensors, because the renderer draws no thermal band
    return [c["name"] for c in (engineering_record.get("payload_v3") or {}).get("cameras", []) if c["role"] != "navigation" and c["band"] == "visible"]


def author_payload_cameras(stage, parent_path, engineering_record, apply_schemas=None):
    """Mount every v3 visible-band telephoto as an observatory sensor beside the navigation mounts, each with its own optics."""
    from .capture_contract import prepare_camera_calibration

    units = UsdGeom.GetStageMetersPerUnit(stage)
    result = []
    mounted = payload_camera_names(engineering_record)
    for payload in (engineering_record.get("payload_v3") or {}).get("cameras", []):
        if payload["name"] not in mounted:
            continue
        path = parent_path + "/Sensors/" + payload["name"]
        if stage.GetPrimAtPath(path):
            raise ValueError(f"camera already exists: {path}")
        view = camera_engineering(engineering_record, path)
        mount = view["camera"]["mounts"][0]
        camera = UsdGeom.Camera.Define(stage, path)
        rotation = Gf.Matrix3d(*np.array(mount["camera_to_body_rotation"]).T.ravel().tolist())
        camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(rotation, Gf.Vec3d(*(np.array(mount["position_body_m"]) / units))))
        camera.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
        prepare_camera_calibration(stage, path, view, apply_schemas)
        camera.GetPrim().CreateAttribute("observatory:measurementStatus", Sdf.ValueTypeNames.String).Set("geometric reference instrument (v3 payload telephoto); noise, blur and calibration acceptance pending")
        result.append(str(camera.GetPath()))
    return result


def thermal_sensor_names(engineering_record):
    """The v3 payload LWIR cameras the observatory mounts as thermal sensors, imaged by the LWIR Sensor window rather than the renderer."""
    return [c["name"] for c in (engineering_record.get("payload_v3") or {}).get("cameras", []) if c["role"] != "navigation" and c["band"] == "lwir"]


def author_thermal_sensors(stage, parent_path, engineering_record):
    """Mount every v3 LWIR camera as an Xform at its engineering pose, looking along local -Z with +Y up as a camera does, carrying its optics as attributes; it is not a render camera, so the visible capture contract never sees it."""
    units = UsdGeom.GetStageMetersPerUnit(stage)
    result = []
    for payload in (engineering_record.get("payload_v3") or {}).get("cameras", []):
        if payload["name"] not in thermal_sensor_names(engineering_record):
            continue
        path = parent_path + "/Sensors/" + payload["name"]
        if stage.GetPrimAtPath(path):
            raise ValueError(f"sensor already exists: {path}")
        axis, up = np.asarray(payload["optical_axis_body"], dtype=float), np.asarray(payload["up_body"], dtype=float)
        rotation = Gf.Matrix3d(*np.column_stack([np.cross(axis, up), up, -axis]).T.ravel().tolist())
        sensor = UsdGeom.Xform.Define(stage, path)
        sensor.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(rotation, Gf.Vec3d(*(np.asarray(payload["position_body_m"], dtype=float) / units))))
        prim = sensor.GetPrim()
        for name, kind, value in (("observatory:sensorBand", Sdf.ValueTypeNames.String, "lwir"), ("observatory:sensorRole", Sdf.ValueTypeNames.String, payload["role"]),
                                  ("observatory:focalLengthM", Sdf.ValueTypeNames.Double, float(payload["focal_length_m"])), ("observatory:fNumber", Sdf.ValueTypeNames.Double, float(payload["f_number"])),
                                  ("observatory:pixelPitchM", Sdf.ValueTypeNames.Double, float(payload["pixel_pitch_m"])), ("observatory:focusDistanceM", Sdf.ValueTypeNames.Double, float(payload["focus_distance_m"])),
                                  ("observatory:resolutionPixels", Sdf.ValueTypeNames.Int2, Gf.Vec2i(*[int(v) for v in payload["resolution_pixels"]])),
                                  ("observatory:measurementStatus", Sdf.ValueTypeNames.String, "LWIR camera imaged by the LWIR Sensor window from the target's published surface thermal state")):
            prim.CreateAttribute(name, kind).Set(value)
        result.append(str(prim.GetPath()))
    return result


def author_cameras(stage, parent_path, engineering_record, apply_schemas=None):
    from .capture_contract import prepare_camera_calibration

    config = engineering_record["camera"]
    result = []
    units = UsdGeom.GetStageMetersPerUnit(stage)
    if not np.isfinite(units) or units <= 0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("camera mounts require positive units and Z up")
    for mount in config["mounts"]:
        path = parent_path + "/Sensors/" + mount["name"]
        if stage.GetPrimAtPath(path):
            raise ValueError(f"camera already exists: {path}")
        camera = UsdGeom.Camera.Define(stage, path)
        rotation = Gf.Matrix3d(*np.array(mount["camera_to_body_rotation"]).T.ravel().tolist())
        matrix = Gf.Matrix4d(rotation, Gf.Vec3d(*(np.array(mount["position_body_m"]) / units)))
        camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(matrix)
        camera.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
        prepare_camera_calibration(stage, path, engineering_record, apply_schemas)
        camera.GetPrim().CreateAttribute("observatory:measurementStatus", Sdf.ValueTypeNames.String).Set(
            "geometric reference instrument; noise, blur and calibration acceptance pending"
        )
        result.append(str(camera.GetPath()))
    return result
