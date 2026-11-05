"""Bind scientific camera samples to accepted physical state and source calibration."""

import copy
import json
import uuid
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc


def prepare_camera_calibration(stage, camera_path, engineering, apply_schemas=None):
    from pxr import Gf, Sdf, Usd, UsdGeom

    camera = UsdGeom.Camera.Get(stage, str(camera_path))
    if not camera:
        raise ValueError("camera calibration repair requires an existing camera")
    units = UsdGeom.GetStageMetersPerUnit(stage)
    source = engineering["camera"]
    declared = source["resolved"]
    definition = Usd.SchemaRegistry().FindConcretePrimDefinition("Camera")
    if not np.isfinite(units) or units <= 0:
        raise ValueError("camera calibration repair requires positive stage units")
    fields = {
        "projection": ("CreateProjectionAttr", "perspective"),
        "focalLength": ("CreateFocalLengthAttr", source["focal_length_m"] / (0.1 * units)),
        "horizontalAperture": ("CreateHorizontalApertureAttr", source["aperture_m"][0] / (0.1 * units)),
        "verticalAperture": ("CreateVerticalApertureAttr", source["aperture_m"][1] / (0.1 * units)),
        "horizontalApertureOffset": ("CreateHorizontalApertureOffsetAttr", 0.0),
        "verticalApertureOffset": ("CreateVerticalApertureOffsetAttr", 0.0),
        "fStop": ("CreateFStopAttr", declared["f_number"]),
        "focusDistance": ("CreateFocusDistanceAttr", declared["focus_distance_m"] / units),
        "clippingRange": ("CreateClippingRangeAttr", Gf.Vec2f(declared["near_clip_m"] / units, declared["far_clip_m"] / units)),
        "exposure": ("CreateExposureAttr", definition.GetAttributeFallbackValue("exposure")),
        "exposure:fStop": ("CreateExposureFStopAttr", declared["f_number"]),
        "exposure:iso": ("CreateExposureIsoAttr", declared["iso"]),
        "exposure:time": ("CreateExposureTimeAttr", declared["exposure_s"]),
        "exposure:responsivity": ("CreateExposureResponsivityAttr", definition.GetAttributeFallbackValue("exposure:responsivity")),
    }
    prim = camera.GetPrim()
    layer = stage.GetEditTarget().GetLayer()
    path = prim.GetPath()
    backup = Sdf.Layer.CreateAnonymous("mounted-camera-calibration-rollback")
    existed = bool(layer.GetPrimAtPath(path))
    if existed:
        Sdf.CreatePrimInLayer(backup, path.GetParentPath())
        Sdf.CopySpec(layer, path, backup, path)
    names = [*fields, "cameraProjectionType", "omni:rtx:autoExposure:enabled", "observatory:resolution"]

    def values():
        result = {}
        for name in names:
            attr = prim.GetAttribute(name)
            value = attr.Get() if attr else None
            result[name] = {"value": list(value) if isinstance(value, (Gf.Vec2f, Gf.Vec2i)) else value, "authored": bool(attr and attr.HasAuthoredValue())}
        result["apiSchemas"] = list(prim.GetAppliedSchemas())
        return result

    before = values()
    try:
        if apply_schemas is not None:
            apply_schemas(prim, synch_carb_settings=False, stage=stage)
        for name, (method, value) in fields.items():
            getattr(camera, method)(value)
        prim.CreateAttribute("cameraProjectionType", Sdf.ValueTypeNames.Token).Set("pinhole")
        prim.CreateAttribute("omni:rtx:autoExposure:enabled", Sdf.ValueTypeNames.Bool).Set(False)
        prim.CreateAttribute("observatory:resolution", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(*source["resolution_pixels"]))
        after = values()
        rtol = knob("OBS_CAPTURE_CALIBRATION_RTOL", 1e-6)
        if not np.isfinite(rtol) or rtol <= 0:
            raise ValueError("OBS_CAPTURE_CALIBRATION_RTOL must be finite and positive")
        for name, (method, value) in fields.items():
            detected = after[name]["value"]
            expected = list(value) if isinstance(value, Gf.Vec2f) else value
            matches = detected == expected if isinstance(expected, str) else np.allclose(detected, expected, rtol=rtol, atol=0)
            if not matches or not after[name]["authored"]:
                raise ValueError(f"camera calibration repair readback mismatch: {name} expected={expected} detected={detected}")
        for name, expected in (("omni:rtx:autoExposure:enabled", False), ("observatory:resolution", source["resolution_pixels"])):
            if after[name]["value"] != expected or not after[name]["authored"]:
                raise ValueError(f"camera calibration repair readback mismatch: {name} expected={expected} detected={after[name]}")
        return {
            "schema": "observatory-mounted-camera-calibration-v1",
            "camera_path": str(path),
            "before": before,
            "after": after,
            "changed_fields": differences(before, after),
            "settings_sync": False,
            "rtx_schema_application": apply_schemas is not None,
            "radiometric_convention": {
                "exposure": definition.GetAttributeFallbackValue("exposure"),
                "responsivity": definition.GetAttributeFallbackValue("exposure:responsivity"),
                "source": "installed OpenUSD Camera schema fallback; renderer exposure convention, not measured detector response",
            },
            "qualification": "source geometry and reference-instrument parameters; native photometric and sensor acceptance pending",
        }
    except BaseException:
        if existed:
            Sdf.CopySpec(backup, path, layer, path)
        else:
            stage.RemovePrim(path)
        raise


def prepare_camera_mount(stage, camera_path, engineering):
    """Restore the declared rigid sensor mount only through an explicit repair."""
    from pxr import Gf, Sdf, UsdGeom

    camera = UsdGeom.Camera.Get(stage, str(camera_path))
    units = UsdGeom.GetStageMetersPerUnit(stage)
    mounts = [row for row in engineering["camera"]["mounts"] if row["name"] == str(camera_path).rsplit("/", 1)[-1]]
    if not camera or len(mounts) != 1 or not np.isfinite(units) or units <= 0:
        raise ValueError("mount repair requires an existing camera, a unique source mount and positive units")
    mount = mounts[0]
    rotation = np.asarray(mount["camera_to_body_rotation"], dtype=float)
    position = np.asarray(mount["position_body_m"], dtype=float)
    if (
        rotation.shape != (3, 3)
        or position.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(position).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=knob("OBS_CAPTURE_CALIBRATION_RTOL", 1e-6))
        or np.linalg.det(rotation) <= 0
    ):
        raise ValueError("source camera mount must be finite and rigid")
    before = {
        "matrix": np.asarray(camera.GetLocalTransformation()).tolist(),
        "order": list(camera.GetXformOpOrderAttr().Get() or []),
        "reset": camera.GetResetXformStack(),
    }
    op = camera.GetPrim().CreateAttribute("xformOp:transform", Sdf.ValueTypeNames.Matrix4d)
    op.Set(Gf.Matrix4d(Gf.Matrix3d(*rotation.T.ravel().tolist()), Gf.Vec3d(*(position / units))))
    camera.SetXformOpOrder([UsdGeom.XformOp(op)], resetXformStack=False)
    camera.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
    after = {
        "matrix": np.asarray(camera.GetLocalTransformation()).tolist(),
        "order": list(camera.GetXformOpOrderAttr().Get()),
        "reset": camera.GetResetXformStack(),
    }
    return {
        "before": before,
        "after": after,
        "mount": copy.deepcopy(mount),
        "policy": "rigid source mount; interactive navigation belongs to the operator camera",
    }


def repair_mounted_camera(runtime, camera_path, restore_mount=False):
    from pxr import Usd
    from usd.schema.render_settings.rtx import apply_rtx_schemas

    r = runtime
    encounter = getattr(r, "encounter", None)
    if (
        r.playing
        or getattr(r.recorder, "busy", False)
        or r.capture_hold
        or r.physics.future is not None
        or not encounter
        or not encounter.packet
        or encounter.busy
    ):
        raise RuntimeError("pause and settle the accepted inspector and recorder before explicit camera calibration repair")
    accepted_inspector(r)
    receipt = encounter.receipt
    if str(camera_path) not in receipt["cameras"]:
        raise ValueError("repair requires a published camera in the accepted inspector receipt")
    record = receipt["engineering"]
    path = Path(record["path"])
    if sha256(path) != record["sha256"]:
        raise ValueError("camera engineering checksum changed before explicit calibration repair")
    from pxr import Sdf

    layer = r.stage.GetSessionLayer()
    prim_path = Sdf.Path(camera_path)
    backup = Sdf.Layer.CreateAnonymous("mounted-camera-repair-rollback")
    existed = bool(layer.GetPrimAtPath(prim_path))
    if existed:
        Sdf.CreatePrimInLayer(backup, prim_path.GetParentPath())
        Sdf.CopySpec(layer, prim_path, backup, prim_path)
    try:
        with Usd.EditContext(r.stage, layer):
            from .veritas_asset import camera_engineering

            engineering = camera_engineering(json.loads(path.read_text()), camera_path)
            result = prepare_camera_calibration(r.stage, camera_path, engineering, apply_rtx_schemas)
            if restore_mount:
                result["mount_restoration"] = prepare_camera_mount(r.stage, camera_path, engineering)
            camera_sample(r, camera_path)
    except BaseException:
        if existed:
            Sdf.CopySpec(backup, prim_path, layer, prim_path)
        else:
            with Usd.EditContext(r.stage, layer):
                r.stage.RemovePrim(prim_path)
        raise
    result.update(
        session=r.session, utc=utc(), engineering=copy.deepcopy(record), edit_layer="session", status="repaired declared calibration; native acceptance pending"
    )
    output = r.root / "outputs/scientific" / r.session / "calibration" / (uuid.uuid4().hex + ".json")
    atomic_json(output, result)
    r.activity.emit(
        "capture.calibration.repaired",
        path=str(output),
        camera_path=str(camera_path),
        changed_fields=result["changed_fields"],
        qualification=result["qualification"],
    )
    return {**result, "path": str(output), "sha256": sha256(output)}


def pin_mounted_calibration(runtime, sample):
    """Protect validated optics and rigid mounts from interactive viewport writes."""
    from pxr import Sdf, Usd

    r = runtime
    path = sample["path"]
    require_same(sample, camera_sample(r, path))
    prim = r.stage.GetPrimAtPath(path)
    layer = r.stage.GetSessionLayer()
    names = (
        "projection",
        "focalLength",
        "horizontalAperture",
        "verticalAperture",
        "horizontalApertureOffset",
        "verticalApertureOffset",
        "fStop",
        "focusDistance",
        "clippingRange",
        "exposure",
        "exposure:fStop",
        "exposure:iso",
        "exposure:time",
        "exposure:responsivity",
        "cameraProjectionType",
        "omni:rtx:autoExposure:enabled",
        "observatory:resolution",
        "xformOpOrder",
    ) + tuple(str(name) for name in prim.GetAttribute("xformOpOrder").Get() if not str(name).startswith("!"))
    attributes = {name: prim.GetAttribute(name) for name in names}
    if any(not attr or not attr.HasAuthoredValue() for attr in attributes.values()):
        raise ValueError("mounted capture requires explicitly authored calibration before viewport activation")
    if attributes["omni:rtx:autoExposure:enabled"].Get():
        raise ValueError("mounted capture cannot pin automatic exposure as fixed source calibration")
    values = {name: attr.Get() for name, attr in attributes.items()}
    changed = [
        name
        for name, attr in attributes.items()
        if not layer.GetAttributeAtPath(attr.GetPath()) or layer.GetAttributeAtPath(attr.GetPath()).default != values[name]
    ]
    result = {
        "schema": "observatory-mounted-calibration-pin-v1",
        "camera_path": path,
        "engineering": copy.deepcopy(sample["engineering"]),
        "edit_layer": "session",
        "fields": list(names),
        "authored_fields": changed,
        "settings_sync": False,
        "policy": "preserve the source-validated composed values before viewport activation; never repair a mismatched incoming camera implicitly",
        "retention": "calibration opinions persist for this native session when the operator viewport is restored",
    }
    lock = layer.GetAttributeAtPath(prim.GetPath().AppendProperty("omni:kit:cameraLock"))
    if lock is None or lock.default is not True:
        changed.append("omni:kit:cameraLock")
    result.update(mount_protection="validated local transform and operation order pinned in the session layer", interactive_camera_lock=True)
    if not changed:
        return {**result, "status": "verified existing session calibration"}
    backup = Sdf.Layer.CreateAnonymous("mounted-capture-calibration-rollback")
    existed = bool(layer.GetPrimAtPath(path))
    if existed:
        Sdf.CreatePrimInLayer(backup, Sdf.Path(path).GetParentPath())
        Sdf.CopySpec(layer, path, backup, path)
    try:
        with Usd.EditContext(r.stage, layer):
            for name, attr in attributes.items():
                prim.CreateAttribute(name, attr.GetTypeName(), custom=attr.IsCustom(), variability=attr.GetVariability()).Set(values[name])
            prim.CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
        require_same(sample, camera_sample(r, path))
        result.update(status="pinned before viewport activation", session=r.session, utc=utc())
        output = r.root / "outputs/scientific" / r.session / "calibration" / (uuid.uuid4().hex + ".json")
        atomic_json(output, result)
        return {**result, "path": str(output), "sha256": sha256(output)}
    except BaseException:
        if existed:
            Sdf.CopySpec(backup, path, layer, path)
        else:
            with Usd.EditContext(r.stage, layer):
                r.stage.RemovePrim(path)
        raise


def accepted_inspector(runtime):
    encounter = getattr(runtime, "encounter", None)
    if not encounter or not encounter.packet:
        raise RuntimeError("mounted capture requires an accepted inspector packet")
    if encounter.busy or runtime.physics.future is not None:
        raise RuntimeError("wait for the pending composed world and inspector state before capture")
    packet = encounter.target_state()
    if packet["et"] != runtime.snapshot["et"] or packet["environment_branch"] != runtime.snapshot["branch"]:
        raise RuntimeError("inspector packet does not match the accepted world epoch and branch")
    return packet


def camera_sample(runtime, camera_path=None):
    from .capture_status import record_camera_check

    if camera_path is None:
        return _camera_sample(runtime, camera_path)
    try:
        accepted_inspector(runtime)
    except Exception as exc:
        try:
            record_camera_check(runtime, camera_path, "unavailable", exc)
        except Exception as reporting:
            exc.add_note(f"Camera status reporting failed: {type(reporting).__name__}: {reporting}")
        raise
    try:
        result = _camera_sample(runtime, camera_path)
    except Exception as exc:
        try:
            record_camera_check(runtime, camera_path, "failed", exc)
        except Exception as reporting:
            exc.add_note(f"Camera status reporting failed: {type(reporting).__name__}: {reporting}")
        raise
    record_camera_check(runtime, camera_path, "passed")
    return result


def _camera_sample(runtime, camera_path=None):
    from pxr import Usd, UsdGeom

    r = runtime
    packet = None
    mount = None
    engineering = None
    source = None
    if camera_path is None:
        camera = r.camera
        resolution = list(r.view.resolution)
        matrix = np.asarray(r.camera_op.Get(), dtype=float)
        eye = r.eye.copy()
        rotation = r.rotation.copy()
        target = r.target.copy()
        kind = "operator_navigation"
    else:
        packet = accepted_inspector(r)
        receipt = r.encounter.receipt
        path = str(camera_path)
        if path not in receipt["cameras"]:
            raise ValueError("camera_path must identify a published mounted camera in the active inspector receipt")
        source = copy.deepcopy(receipt["engineering"])
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("mounted camera engineering source checksum changed")
        from .veritas_asset import camera_engineering

        engineering = camera_engineering(json.loads(Path(source["path"]).read_text()), path)["camera"]
        mounts = [row for row in engineering["mounts"] if row["name"] == path.rsplit("/", 1)[-1]]
        if len(mounts) != 1:
            raise ValueError("mounted camera has no unique source engineering transform")
        mount = mounts[0]
        camera = UsdGeom.Camera(r.stage.GetPrimAtPath(path))
        if not camera:
            raise ValueError("selected mounted camera is absent from the current stage")
        resolution = list(camera.GetPrim().GetAttribute("observatory:resolution").Get())
        if resolution != engineering["resolution_pixels"]:
            raise ValueError("mounted camera resolution differs from its source calibration")
        matrix = np.asarray(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
        body = np.asarray(packet["body_to_inertial"], dtype=float)
        position = np.asarray(packet["body_state"][:3], dtype=float)
        offset = body @ np.asarray(mount["position_body_m"], dtype=float)
        rotation = body @ np.asarray(mount["camera_to_body_rotation"], dtype=float)
        expected = np.eye(4)
        expected[:3, :3] = (r.frame_r.T @ rotation).T
        expected[3, :3] = ((position - r.origin) + offset) @ r.frame_r / r.units
        rtol = knob("OBS_CAPTURE_CALIBRATION_RTOL", 1e-6)
        if not np.isfinite(rtol) or rtol <= 0:
            raise ValueError("OBS_CAPTURE_CALIBRATION_RTOL must be finite and positive")
        tolerance_m = knob("OBS_CAPTURE_MOUNT_POSITION_TOL_M", 1e-4)
        if not np.isfinite(tolerance_m) or tolerance_m <= 0:
            raise ValueError("OBS_CAPTURE_MOUNT_POSITION_TOL_M must be finite and positive")
        tolerance = max(tolerance_m, float(np.max(abs(np.spacing(position)))) * 4) / r.units
        if not np.allclose(matrix[:3, :3], expected[:3, :3], rtol=0, atol=rtol) or not np.allclose(matrix[3], expected[3], rtol=0, atol=tolerance):
            raise ValueError("mounted USD camera pose differs from the accepted inspector body and source mount")
        actual = np.array([camera.GetFocalLengthAttr().Get(), camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()]) * 0.1 * r.units
        if not np.allclose(actual, [engineering["focal_length_m"], *engineering["aperture_m"]], rtol=rtol, atol=0):
            raise ValueError("mounted camera optics differ from the source calibration")
        if (
            camera.GetProjectionAttr().Get() != "perspective"
            or camera.GetHorizontalApertureOffsetAttr().Get() != 0
            or camera.GetVerticalApertureOffsetAttr().Get() != 0
        ):
            raise ValueError("mounted camera requires the declared centered perspective projection")
        expected_exposure = [engineering["resolved"][key] for key in ("f_number", "iso", "exposure_s")]
        exposure_mode = "declared"
        # while an automatic light serves this camera, its declared light-matched exposure (the strobe-synchronised or floodlight shadow frame) is the reference
        if path in (getattr(r, "lamp_camera_modes", None) or {}):
            exposure_mode, values = r.camera_exposure(path)
            expected_exposure = [values["exposure:fStop"], values["exposure:iso"], values["exposure:time"]]
        detected_exposure = [camera.GetExposureFStopAttr().Get(), camera.GetExposureIsoAttr().Get(), camera.GetExposureTimeAttr().Get()]
        if not np.allclose(detected_exposure, expected_exposure, rtol=rtol, atol=0):
            raise ValueError(
                f"mounted camera exposure differs from its declared reference instrument in mode {exposure_mode}: detected={detected_exposure} expected={expected_exposure}"
            )
        definition = Usd.SchemaRegistry().FindConcretePrimDefinition("Camera")
        for attr, key in ((camera.GetExposureAttr(), "exposure"), (camera.GetExposureResponsivityAttr(), "exposure:responsivity")):
            if not np.isclose(attr.Get(), definition.GetAttributeFallbackValue(key), rtol=rtol, atol=0):
                raise ValueError(f"mounted camera {key} differs from the declared OpenUSD renderer convention; explicit calibration repair is required")
        declared = engineering["resolved"]
        if (
            not np.allclose(np.asarray(camera.GetClippingRangeAttr().Get()) * r.units, [declared["near_clip_m"], declared["far_clip_m"]], rtol=rtol, atol=0)
            or not np.isclose(camera.GetFocusDistanceAttr().Get() * r.units, declared["focus_distance_m"], rtol=rtol, atol=0)
            or not np.isclose(camera.GetFStopAttr().Get(), declared["f_number"], rtol=rtol, atol=0)
        ):
            raise ValueError("mounted clipping, focus or lens f-number differs from declared calibration")
        eye = position + offset
        target = eye - rotation[:, 2] * float(camera.GetFocusDistanceAttr().Get()) * r.units
        kind = "mounted_reference_instrument"
    if len(resolution) != 2 or any(int(value) != value or value <= 0 for value in resolution):
        raise ValueError("scientific camera resolution must be positive integer pixels")
    focal = float(camera.GetFocalLengthAttr().Get())
    horizontal = float(camera.GetHorizontalApertureAttr().Get())
    vertical = float(camera.GetVerticalApertureAttr().Get())
    width, height = resolution
    result = {
        "path": str(camera.GetPath()),
        "selection": kind,
        "eye_eclipj2000_m": eye.tolist(),
        "target_eclipj2000_m": target.tolist(),
        "camera_to_eclipj2000": rotation.tolist(),
        "render_origin_m": r.origin.tolist(),
        "matrix_stage_units": matrix.tolist(),
        "meters_per_unit": r.units,
        "resolution": resolution,
        "focal_length_usd": focal,
        "horizontal_aperture_usd": horizontal,
        "vertical_aperture_usd": vertical,
        "intrinsics_pixels": [[width * focal / horizontal, 0, width / 2], [0, height * focal / vertical, height / 2], [0, 0, 1]],
        "pixel_convention": "pixel centers at column+0.5,row+0.5; image origin top left; camera forward -Z and up +Y",
        "exposure_fstop": camera.GetExposureFStopAttr().Get(),
        "exposure_iso": camera.GetExposureIsoAttr().Get(),
        "exposure_seconds": camera.GetExposureTimeAttr().Get(),
        "linear_exposure_scale": camera.ComputeLinearExposureScale(),
        "focus_distance_m": float(camera.GetFocusDistanceAttr().Get()) * r.units,
        "clipping_range_m": (np.asarray(camera.GetClippingRangeAttr().Get()) * r.units).tolist(),
        "lens_fstop": camera.GetFStopAttr().Get(),
        "exposure_compensation": camera.GetExposureAttr().Get(),
        "exposure_responsivity": camera.GetExposureResponsivityAttr().Get(),
        "observer_convention": "geometric direction with catalog proper motion and supported parallax; apparent aberration/light-deflection sensor model pending",
    }
    if packet is not None:
        result.update(
            velocity_eclipj2000_m_s=(
                np.asarray(packet["body_state"][3:]) + body @ np.cross(packet["angular_velocity_body_rad_s"], mount["position_body_m"])
            ).tolist(),
            mount=mount,
            engineering=source,
            reference_instrument=engineering,
            inspector_packet=packet,
            composite_epoch={
                "et": packet["et"],
                "world_branch": packet["environment_branch"],
                "inspector_branch": packet["branch"],
                "inspector_step_id": packet["step_id"],
            },
            calibration_status="source geometry and authored optics checked; native projection/depth acceptance and detector calibration remain separate gates",
        )
    return result


def configuration(runtime, camera_path=None):
    import carb
    from pxr import UsdGeom

    r = runtime
    settings = carb.settings.get_settings()
    sample = camera_sample(r, camera_path) if camera_path is not None else None
    selected = UsdGeom.Camera(r.stage.GetPrimAtPath(camera_path)) if sample else r.camera
    excluded = (
        {"clippingRange", "focusDistance", "omni:kit:centerOfInterest", "omni:kit:cameraLock"}
        if sample is None
        else {"omni:kit:centerOfInterest", "omni:kit:cameraLock"}
    )
    camera = {
        attr.GetName(): {"type": str(attr.GetTypeName()), "value": str(attr.Get())}
        for attr in selected.GetPrim().GetAttributes()
        if not attr.GetName().startswith("xformOp") and attr.GetName() not in excluded
    }
    renderer = json.loads(json.dumps({key: settings.get(key) for key in ("/rtx/rendermode", "/rtx/pathtracing", "/rtx/rtpt", "/rtx/post/tonemap")}))
    # Replicator owns per-launch sampling while preserving the requested total sample count.
    for key in ("spp", "clampSpp"):
        (renderer.get("/rtx/pathtracing") or {}).pop(key, None)
    result = {
        "schema": "observatory-capture-configuration-v1",
        "camera": camera,
        "focus_policy": "physical camera-to-target distance, retained per frame"
        if sample is None
        else "declared mounted instrument focus; no truth-driven autofocus",
        "resolution": sample["resolution"] if sample else list(r.view.resolution),
        "meters_per_unit": r.units,
        "renderer": renderer,
        "sky": {"catalog_sha256": sha256(r.sky.manifest_path), "educational_enhancement": r.sky_enhanced, "suspended": r.sky.suspended},
        "configuration_sha256": sha256(r.root / "outputs/config.json"),
    }
    if sample:
        result["mounted_camera"] = {"path": sample["path"], "mount": sample["mount"], "engineering": sample["engineering"]}
    return result


def validate_payload_camera(payload, camera):
    entries = payload.get("annotators", {})
    for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation", "CameraParams"):
        if name not in entries or len(entries[name]) != 1:
            raise RuntimeError(f"expected one synchronized render product for {name}")
    width, height = camera["resolution"]
    for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation"):
        if np.asarray(next(iter(entries[name].values()))["data"]).shape[:2] != (height, width):
            raise ValueError(f"{name} payload resolution differs from selected camera")
    params = next(iter(entries["CameraParams"].values()))
    if not np.array_equal(params["renderProductResolution"], camera["resolution"]) or params["metersPerSceneUnit"] != camera["meters_per_unit"]:
        raise ValueError("CameraParams resolution or scene units differ from the selected camera")
    if camera.get("selection") == "mounted_reference_instrument":
        expected = [camera["horizontal_aperture_usd"], camera["vertical_aperture_usd"]]
        rtol = knob("OBS_CAPTURE_CALIBRATION_RTOL", 1e-6)
        if (
            params["cameraModel"] != "pinhole"
            or not np.allclose(params["cameraAperture"], expected, rtol=rtol, atol=0)
            or not np.allclose(params["cameraFocalLength"], camera["focal_length_usd"], rtol=rtol, atol=0)
            or np.any(params["cameraApertureOffset"])
        ):
            raise ValueError("CameraParams optics differ from the mounted calibration")
        projection = np.asarray(params["cameraProjection"]).reshape(4, 4)
        if not np.allclose([projection[0, 0], projection[1, 1]], [2 * camera["focal_length_usd"] / value for value in expected], rtol=rtol, atol=0):
            raise ValueError("renderer projection changed the mounted sensor field of view")
    if not np.allclose(
        np.asarray(params["cameraViewTransform"]).reshape(4, 4),
        np.linalg.inv(camera["matrix_stage_units"]),
        rtol=0,
        atol=knob("OBS_RECORDING_CAMERA_MATRIX_TOL", 1e-6),
    ):
        raise ValueError("CameraParams view transform differs from selected mounted pose")


def differences(expected, actual, prefix=""):
    if isinstance(expected, dict) and isinstance(actual, dict):
        return [item for key in sorted(set(expected) | set(actual)) for item in differences(expected.get(key), actual.get(key), f"{prefix}/{key}")]
    return [] if expected == actual else [{"field": prefix, "expected": expected, "detected": actual}]


def validate_payload_labels(payload, camera, target, *, backend="cuda"):
    """Reject a valid survey view whose rendered target labels disappeared."""
    from .coverage import semantic_counts

    packet = camera.get("inspector_packet") or {}
    if packet.get("phase") != "survey" or not packet.get("safety", {}).get("camera_valid"):
        return {"status": "not_required", "reason": "outside a valid mounted survey view"}
    if not target:
        raise ValueError("mounted survey label validation requires its inspection target")
    result = {"status": "passed", "target": target, "backend": backend, "target_pixels": {}}
    for name, mapping_name in (("semantic_segmentation", "idToLabels"), ("instance_segmentation", "idToSemantics")):
        entries = payload.get("annotators", {}).get(name, {})
        if len(entries) != 1:
            raise ValueError(f"survey label validation requires one {name} render product")
        entry = next(iter(entries.values()))
        labels = entry.get(mapping_name, {})
        identifiers = set()
        for identifier, values in labels.items():
            tokens = {token.strip().lower() for token in values.get("class", "").split(",")}
            if target.lower() in tokens and len(tokens - {target.lower(), ""}) > 0:
                identifiers.add(int(identifier))
        if not identifiers:
            raise ValueError(f"survey {name} has no component labels for {target}: {labels}")
        ids, counts = semantic_counts(entry["data"], backend=backend)
        pixels = sum(int(count) for identifier, count in zip(ids.tolist(), counts.tolist(), strict=True) if identifier in identifiers)
        if pixels == 0:
            raise ValueError(f"survey {name} has no rendered component pixels for {target}; labelled identifiers={sorted(identifiers)}")
        result["target_pixels"][name] = pixels
    return result


def require_same(expected, actual):
    changed = differences(expected, actual)
    if changed:
        raise ValueError(f"scientific capture configuration changed; restore the recorded settings or start a new sequence: {changed}")
