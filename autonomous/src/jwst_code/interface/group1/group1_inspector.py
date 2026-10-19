"""Adapt the published Inspector to Group 3's body frame with default ideal wrench control.

The pinned initial-wet mass, COM, inertia and PortNavigation optics stay together. Source +Y maps to
Group 3 -X through Rz(90 degrees). PhysX owns dynamics. Published valves remain an explicit optional model;
the default independent world-axis force/torque limits are owned by the Group 3 profile.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.thruster_actuation import actuator_envelope
from interface.group1.asset_baseline import asset_path, baseline_metadata


PROFILE = json.loads((Path(__file__).with_name("group1_scene") / "inspector_profile.json").read_text())
PROFILE["asset_usd"] = str(asset_path("inspector"))
PROFILE["source_spec"] = str(asset_path("inspector_spec"))
SOURCE_TO_BODY = np.array(((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)))
MASS_KG = PROFILE["mass"]["initial_wet_kg"]
INERTIA_BODY = SOURCE_TO_BODY @ np.asarray(PROFILE["mass"]["inertia_wet_com_body_kg_m2"]) @ SOURCE_TO_BODY.T
INERTIA_KGM2 = float(np.linalg.eigvalsh(INERTIA_BODY).max())
COM_BODY = SOURCE_TO_BODY @ np.asarray(PROFILE["mass"]["center_of_mass_wet_body_m"])
BASELINE = FreeFlyerConfig()
DEFAULT_THRUST_N = PROFILE['control_defaults']['max_thrust_n']
DEFAULT_TORQUE_NM = PROFILE['control_defaults']['max_torque_nm']
# Mean |moment| / |force| over the 28 published valves (0.89 m). BC teacher scoring alone uses it to express torque
# impulse as equivalent valve force impulse; control, physics and braking never read it.
_VALVE_WRENCH = np.asarray(PROFILE['thruster_model']['wrench_body_per_valve'], dtype=float).T
VALVE_MOMENT_ARM_M = float(np.mean(np.linalg.norm(_VALVE_WRENCH[:, 3:], axis=1)
                                   / np.linalg.norm(_VALVE_WRENCH[:, :3], axis=1)))
ACTUATION_PROFILE = "g3-inspector-162kg-ideal-wrench-v1"
PHYSICS_PROFILE = f"{PROFILE['source_sha256']}:{ACTUATION_PROFILE}:{baseline_metadata()['lock_sha256']}"


def inspector_mission(base: FreeFlyerConfig, *, use_published_thrusters: bool | None = None) -> FreeFlyerConfig:
    """Apply the pinned body and Group 3 authority once, or explicitly opt into cold-gas valves.

    The default preserves requested speeds. User-selected force/torque values are applied afterwards by
    the shared run configuration. Nozzle limits, pulses and fuel apply only to explicit valve mode.
    Repeated engine adaptation retains an already configured mode; explicit mode changes require a fresh base.
    """
    if use_published_thrusters is None:
        use_published_thrusters = base.thruster_model is not None
    model = PROFILE["thruster_model"] if use_published_thrusters else None
    if base.inertia_tensor_body_kgm2 is not None:
        if (not np.allclose(base.inertia_tensor_body_kgm2, INERTIA_BODY)
                or not np.isclose(base.mass_kg, MASS_KG)
                or not np.allclose(base.center_of_mass_body_m, COM_BODY)
                or not np.isclose(base.inertia_kgm2, INERTIA_KGM2)
                or base.camera_up_axis_body != "z"
                or base.thruster_model != model):
            raise ValueError("Group 1 requires pinned wet mass properties and matching actuation mode")
        if base.asset_baseline is not None and base.asset_baseline != baseline_metadata():
            raise ValueError("Inspector asset baseline differs from the mission")
        return replace(base, asset_baseline=baseline_metadata()) if base.asset_baseline is None else base
    authority = {
        "max_thrust_n": DEFAULT_THRUST_N,
        "max_torque_nm": DEFAULT_TORQUE_NM,
    }
    if use_published_thrusters:
        force, torque = actuator_envelope(model)
        clearance = min(base.standoff_m - base.keepout_m, base.max_range_m - base.abort_orbit_radius_m)
        acceleration = 0.8 * force / MASS_KG
        delay = (base.latency_steps + 1) * base.dt_s + model["command_delay_s"]
        speed = -acceleration * delay + np.sqrt((acceleration * delay)**2 + 2 * acceleration * max(.01, clearance-.1))
        angular_speed = np.sqrt(2 * 0.8 * torque / INERTIA_KGM2 * np.deg2rad(10))
        authority.update(
            max_thrust_n=force, max_torque_nm=torque,
            velocity_limit_mps=min(base.velocity_limit_mps, float(speed)),
            angular_velocity_limit_radps=min(base.angular_velocity_limit_radps, float(angular_speed)),
            maneuver_cruise_speed_mps=min(base.maneuver_cruise_speed_mps, float(speed)*.8),
        )
    return replace(
        base, mass_kg=MASS_KG, inertia_kgm2=INERTIA_KGM2,
        **authority, thruster_model=model,
        inertia_tensor_body_kgm2=tuple(tuple(float(v) for v in row) for row in INERTIA_BODY),
        center_of_mass_body_m=tuple(float(v) for v in COM_BODY),
        camera_up_axis_body="z",
        asset_baseline=baseline_metadata(),
    )


def inspector_metadata(mission: FreeFlyerConfig | None = None) -> dict:
    """Describe the explicit physics override and coordinate conversion for receiving consumers."""
    mission = inspector_mission(BASELINE) if mission is None else mission
    physical = mission.thruster_model is not None
    return {
        "asset_baseline": baseline_metadata(),
        "profile": PROFILE["profile"] if physical else ACTUATION_PROFILE, "asset_usd": PROFILE["asset_usd"],
        "source_spec": PROFILE["source_spec"], "source_sha256": PROFILE["source_sha256"],
        "actuation": PROFILE["actuation"] if physical else "ideal independent world-axis force and torque",
        "mass_basis": "initial_wet_constant",
        "mass_kg": MASS_KG, "inertia_tensor_body_kgm2": INERTIA_BODY.tolist(),
        "center_of_mass_body_m": COM_BODY.tolist(), "source_to_body_rotation": SOURCE_TO_BODY.tolist(),
        "camera_mount": "PortNavigation", "propellant_depletion_modeled": physical,
        "mass_depletion_modeled": False, "pulse_model": "control-interval average" if physical else "inactive",
        "thruster_count": len(PROFILE["thruster_model"]["names"]) if physical else 0,
        "published_thruster_count": len(PROFILE["thruster_model"]["names"]),
        "wrench_limit_convention": "simultaneous norm budgets" if physical else "independent per-world-axis limits",
        "force_limit_n": mission.max_thrust_n, "torque_limit_nm": mission.max_torque_nm,
        "collision_box_body_m": PROFILE['collision_box_body_m'],
        "lamps": PROFILE['lamps'],
    }


def configure_inspector(stage, mount_prim: str, mission: FreeFlyerConfig) -> None:
    """Verify the source version, then author physical properties, collision bounds and the actual camera.

    Only the consumer's edit layer is written. The external asset and source specification remain read-only.
    The visual's Rz transform is authored in inspector.usda; mass and optics use that same conversion.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    asset = Path(PROFILE["asset_usd"])
    source = Path(PROFILE["source_spec"])
    if not asset.is_file() or not source.is_file():
        raise FileNotFoundError(f"Published Inspector asset/spec unavailable: {asset.parent}")
    if hashlib.sha256(source.read_bytes()).hexdigest() != PROFILE["source_sha256"]:
        raise RuntimeError("Published Inspector specification changed; review the local physics/camera profile")
    body = stage.GetPrimAtPath(f"{mount_prim}/Inspector")
    visual = stage.GetPrimAtPath(f"{mount_prim}/Inspector/Visual")
    if not body or not visual or not visual.GetChildren():
        raise ValueError("Published Inspector visual reference did not compose")

    # Keep a single active rigid body and use one consumer-owned conservative collision box.
    for prim in Usd.PrimRange(visual):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeRelativeBound(visual, body).ComputeAlignedRange()
    size, center = bounds.GetSize(), bounds.GetMidpoint()
    if not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError("Published Inspector has invalid collision bounds")
    collision_profile = PROFILE['collision_box_body_m']
    if (not np.allclose(size, collision_profile['size'], atol=1e-5)
            or not np.allclose(center, collision_profile['center'], atol=1e-5)):
        raise ValueError("Inspector visual bounds differ from the pinned collision box")
    size, center = collision_profile['size'], collision_profile['center']
    collision = UsdGeom.Xformable(stage.GetPrimAtPath(f"{mount_prim}/Inspector/Collision"))
    for op in collision.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*center))
        elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
            op.Set(Gf.Vec3d(*size))

    # USD stores principal moments plus their orientation relative to the body, about the COM.
    moments, axes = np.linalg.eigh(np.asarray(mission.inertia_tensor_body_kgm2))
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    axes_quaternion = Gf.Matrix3d(*axes.T.reshape(-1).tolist()).ExtractRotation().GetQuat()
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(mission.mass_kg)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*mission.center_of_mass_body_m))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(axes_quaternion.GetReal(), Gf.Vec3f(axes_quaternion.GetImaginary())))
    body.AddAppliedSchema("PhysxRigidBodyAPI")
    body.CreateAttribute("physxRigidBody:enableGyroscopicForces", Sdf.ValueTypeNames.Bool).Set(True)
    physical = mission.thruster_model is not None
    body.SetCustomDataByKey("group3_physics_profile", PROFILE["profile"] if physical else ACTUATION_PROFILE)
    body.SetCustomDataByKey("group3_actuation", "cold-gas-pulse-average-v1" if physical else "ideal-wrench-v1")

    optics = PROFILE["camera"]
    camera = UsdGeom.Camera(stage.GetPrimAtPath(f"{mount_prim}/Inspector/InspectionCamera"))
    mount = next(item for item in optics["mounts"] if item["name"] == "PortNavigation")
    rotation = SOURCE_TO_BODY @ np.asarray(mount["camera_to_body_rotation"])
    translation = SOURCE_TO_BODY @ np.asarray(mount["position_body_m"])
    transform = Gf.Matrix4d(1)
    transform.SetRotate(Gf.Matrix3d(*rotation.T.reshape(-1).tolist()))
    transform.SetTranslateOnly(Gf.Vec3d(*translation))
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    transform_attr = camera.GetPrim().GetAttribute("xformOp:transform")
    op = UsdGeom.XformOp(transform_attr) if transform_attr else xform.AddTransformOp()
    op.Set(transform)
    xform.SetXformOpOrder([op])
    # USD focal length/aperture are in tenths of a stage unit; this stage is in metres.
    camera.CreateFocalLengthAttr(optics["focal_length_m"] * 10)
    camera.CreateHorizontalApertureAttr(optics["resolution_pixels"][0] * optics["pixel_pitch_m"] * 10)
    camera.CreateVerticalApertureAttr(optics["resolution_pixels"][1] * optics["pixel_pitch_m"] * 10)
    camera.CreateFocusDistanceAttr(optics["resolved"]["focus_distance_m"])
    camera.CreateClippingRangeAttr(Gf.Vec2f(optics["resolved"]["near_clip_m"], optics["resolved"]["far_clip_m"]))
    for name, value in (("time", optics["resolved"]["exposure_s"]), ("iso", optics["resolved"]["iso"]),
                        ("fStop", optics["resolved"]["f_number"])):
        camera.GetPrim().GetAttribute(f"exposure:{name}").Set(value)

    # Pin lamp power, beam shape and colour in our edit layer. Session sliders scale this baseline;
    # no upstream demo controller or animation is needed to keep the inspection lights on.
    for lamp in PROFILE['lamps']:
        light = stage.GetPrimAtPath(f"{mount_prim}/Inspector/Visual/{lamp['path']}")
        if not light:
            raise ValueError(f"Pinned Inspector lamp is missing: {lamp['path']}")
        # RTX only interprets photometric:power as lumens with this schema. The source carries
        # the numeric attribute without the schema; enable it explicitly in our consumer layer.
        light.AddAppliedSchema('PhotometricAreaLightAPI')
        UsdGeom.Imageable(light).MakeVisible()
        for name, value in lamp['inputs'].items():
            attr = light.GetAttribute(name)
            if not attr:
                raise ValueError(f"Pinned Inspector lamp input is missing: {name}")
            attr.Clear()
            attr.Set(value)
