"""Frame reconstructed telescope geometry without changing physical state or lighting."""

from itertools import product

import numpy as np

from .common import knob
from .frames import look_rotation, unit

PRESETS = ("sunward_three_quarter", "optics_three_quarter", "shield_edge", "orbital_follow", "body_inspection")


def _vector(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite three-vector")
    return value


def _rotation(value):
    value = np.asarray(value, dtype=np.float64)
    tolerance = knob("OBS_TELESCOPE_ROTATION_TOL", 1e-8)
    if (
        value.shape != (3, 3)
        or not np.isfinite(value).all()
        or not np.allclose(value.T @ value, np.eye(3), rtol=0, atol=tolerance)
        or abs(np.linalg.det(value) - 1) > tolerance
    ):
        raise ValueError("telescope attitude must be a proper orthonormal basis")
    return value


def bounds_corners(description):
    low = _vector(description["minimum_m"], "target minimum")
    high = _vector(description["maximum_m"], "target maximum")
    if np.any(high <= low):
        raise ValueError("rendered telescope bounds must have positive extent on every axis")
    return np.asarray(list(product(*zip(low, high, strict=False))), dtype=np.float64)


def describe_target(stage, geometry_path, coordinate_meters_per_unit=1.0):
    """Read the registered adapter in its parent coordinates, excluding guide geometry and geometry the asset itself hides; visibility inherited from above the asset root (the runtime's apparent-size LOD) does not change the description."""
    from pxr import Usd, UsdGeom

    geometry = stage.GetPrimAtPath(geometry_path)
    if not geometry or not geometry.IsActive():
        raise ValueError("active reconstructed telescope root is required")
    scale = float(coordinate_meters_per_unit)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("target coordinate units must be finite and positive")
    xform = UsdGeom.Xformable(geometry)
    if not xform or xform.GetResetXformStack():
        raise ValueError("registered telescope requires inherited parent coordinates")
    matrix = xform.GetLocalTransformation()
    basis = _rotation(np.asarray(matrix)[:3, :3].T)
    axes = {}
    for label, attribute in (("boresight", "alignment:boresightAsset"), ("sunward", "alignment:sunwardAsset")):
        value = geometry.GetAttribute(attribute).Get()
        if value is None:
            raise ValueError(f"reconstructed telescope has no {attribute}")
        axes[label] = unit(basis @ _vector(value, attribute)).tolist()
    transforms = {geometry.GetParent().GetPath(): np.eye(4)}
    hidden = {geometry.GetParent().GetPath(): False}
    minima = []
    maxima = []
    count = 0
    for prim in Usd.PrimRange(geometry):
        transform = UsdGeom.Xformable(prim)
        parent = transforms[prim.GetParent().GetPath()]
        if transform and transform.GetResetXformStack():
            raise ValueError("target descendants must preserve the registered coordinate frame")
        local = np.asarray(transform.GetLocalTransformation()) if transform else np.eye(4)
        transforms[prim.GetPath()] = local @ parent
        imageable = UsdGeom.Imageable(prim)
        authored = imageable.GetVisibilityAttr().Get() if imageable else None
        hidden[prim.GetPath()] = hidden[prim.GetParent().GetPath()] or authored == UsdGeom.Tokens.invisible
        boundable = UsdGeom.Boundable(prim)
        if not boundable or boundable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render) or hidden[prim.GetPath()]:
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            if not points.size:
                continue
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError(f"nonfinite telescope geometry: {prim.GetPath()}")
            low, high = points.min(axis=0), points.max(axis=0)
        else:
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
            if extent is None or len(extent) != 2:
                raise ValueError(f"target bound cannot be computed: {prim.GetPath()}")
            low, high = np.asarray(extent, dtype=np.float64)
        if not np.isfinite([low, high]).all() or np.any(high < low):
            raise ValueError(f"invalid telescope bound: {prim.GetPath()}")
        corners = np.asarray(list(product(*zip(low, high, strict=False))), dtype=np.float64)
        matrix_local = transforms[prim.GetPath()]
        corners = (corners @ matrix_local[:3, :3] + matrix_local[3, :3]) * scale
        minima.append(corners.min(axis=0))
        maxima.append(corners.max(axis=0))
        count += 1
    if not count:
        raise ValueError("reconstructed telescope has no visible default/render bounds")
    result = {
        "schema": "observatory-telescope-view-geometry-v1",
        "geometry_path": str(geometry.GetPath()),
        "stage_identifier": stage.GetRootLayer().identifier,
        "coordinate_meters_per_unit": scale,
        "minimum_m": np.min(minima, axis=0).tolist(),
        "maximum_m": np.max(maxima, axis=0).tolist(),
        "axes": axes,
        "alignment_matrix": np.asarray(matrix).tolist(),
        "boundable_count": count,
        "bounds_method": "visible default/render local mesh-point bounds transported through descendant transforms; astronomical parent transforms excluded",
        "qualification": geometry.GetAttribute("alignment:method").Get(),
    }
    bounds_corners(result)
    return result


def tracking_basis(preset, orientation, relative_position, relative_velocity):
    """Return the frame whose change transports an owned telescope view between snapshots."""
    if preset not in PRESETS:
        raise ValueError(f"unsupported telescope view {preset}")
    orientation = _rotation(orientation)
    if preset != "orbital_follow":
        return orientation.copy()
    radial = unit(_vector(relative_position, "heliocentric position"))
    velocity = _vector(relative_velocity, "heliocentric velocity")
    if np.linalg.norm(velocity) == 0:
        raise ValueError("orbital follow requires nonzero heliocentric velocity")
    angular = np.cross(radial, unit(velocity))
    sine = float(np.linalg.norm(angular))
    if sine <= knob("OBS_TELESCOPE_ORBIT_MIN_SINE", 1e-10):
        raise ValueError("orbital follow has no resolved orbital plane for radial motion")
    normal = unit(angular)
    return np.column_stack((radial, np.cross(normal, radial), normal))


def telescope_sky_pose(description, center, orientation):
    """Align a navigation view with the registered boresight outside the target bounds."""
    center = _vector(center, "physical target center")
    orientation = _rotation(orientation)
    optics = unit(_vector(description["axes"]["boresight"], "registered boresight"))
    warm = unit(_vector(description["axes"]["sunward"], "registered sunward axis"))
    up = warm - optics * np.dot(warm, optics)
    if np.linalg.norm(up) <= knob("OBS_TELESCOPE_AXIS_MIN_SINE", 1e-8):
        raise ValueError("registered axes cannot resolve boresight-view roll")
    corners = bounds_corners(description)
    midpoint = (corners.min(axis=0) + corners.max(axis=0)) / 2
    radius = float(np.max(np.linalg.norm(corners - midpoint, axis=1)))
    clearance = knob("OBS_TELESCOPE_CAMERA_CLEARANCE_M", 1.0)
    distance = knob("OBS_TELESCOPE_SKY_LOOK_DISTANCE_M", 1000.0)
    if not np.isfinite([clearance, distance]).all() or clearance <= 0 or distance <= 0:
        raise ValueError("boresight view clearance and look distance must be finite and positive")
    offset = midpoint + optics * (radius + clearance)
    eye = center + orientation @ offset
    direction = orientation @ optics
    rotation = look_rotation(np.zeros(3), direction, orientation @ unit(up))
    return {
        "eye": eye,
        "target": eye + direction * distance,
        "up": rotation[:, 1],
        "rotation": rotation,
        "distance_m": distance,
        "metadata": {
            "geometry_path": description["geometry_path"],
            "registered_axes": description["axes"],
            "observer_offset_body_m": offset.tolist(),
            "body_bound_radius_m": radius,
            "surface_clearance_bound_m": clearance,
            "direction_inertial": direction.tolist(),
            "roll_reference": "registered sunward axis projected perpendicular to boresight",
            "physical_state_changed": False,
            "lighting_changed": False,
            "qualification": "aligned geometric navigation view outside the spacecraft bounds; viewport field of view and exposure are retained; no science-instrument aperture, detector, commanded pointing or actual mission-attitude claim",
        },
    }


def telescope_pose(preset, description, center, orientation, relative_position, relative_velocity, vertical_fov_rad, aspect):
    """Fit every registered bound corner with the actual frustum and return a physical-metre pose."""
    center = _vector(center, "physical target center")
    orientation = _rotation(orientation)
    frame = tracking_basis(preset, orientation, relative_position, relative_velocity)
    values = np.asarray([vertical_fov_rad, aspect], dtype=np.float64)
    if not np.isfinite(values).all() or not 0 < vertical_fov_rad < np.pi or aspect <= 0:
        raise ValueError("telescope view requires valid field of view and aspect")
    optics = unit(_vector(description["axes"]["boresight"], "registered boresight"))
    warm = unit(_vector(description["axes"]["sunward"], "registered sunward axis"))
    side = np.cross(optics, warm)
    if np.linalg.norm(side) <= knob("OBS_TELESCOPE_AXIS_MIN_SINE", 1e-8):
        raise ValueError("registered optics and sunward axes cannot define an inspection plane")
    side = unit(side)
    warm_perp = unit(np.cross(side, optics))
    angle = knob("OBS_TELESCOPE_THREE_QUARTER_DEG", 45.0)
    if not np.isfinite(angle) or not 0 < angle < 90:
        raise ValueError("three-quarter angle must lie strictly between front and side")
    cosine, sine = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    if preset == "sunward_three_quarter":
        direction = orientation @ unit(cosine * warm + sine * side)
        up = orientation @ optics
    elif preset == "optics_three_quarter":
        direction = orientation @ unit(cosine * optics - sine * warm_perp)
        up = orientation @ warm_perp
    elif preset == "shield_edge":
        direction = orientation @ side
        up = orientation @ optics
    elif preset == "body_inspection":
        direction = orientation @ unit(-warm_perp + optics + side)
        up = orientation @ optics
    else:
        elevation = knob("OBS_TELESCOPE_ORBIT_ELEVATION_DEG", 25.0)
        if not np.isfinite(elevation) or not -90 < elevation < 90:
            raise ValueError("orbital follow elevation must remain inside the orbital poles")
        direction = -frame[:, 1] * np.cos(np.radians(elevation)) + frame[:, 2] * np.sin(np.radians(elevation))
        up = frame[:, 2]
    corners = bounds_corners(description)
    local_target = (corners.min(axis=0) + corners.max(axis=0)) / 2
    offsets = (corners - local_target) @ orientation.T
    rotation = look_rotation(direction, np.zeros(3), up)
    camera_offsets = offsets @ rotation
    margin = knob("OBS_TELESCOPE_FRAME_MARGIN", 1.1)
    clearance = knob("OBS_TELESCOPE_CAMERA_CLEARANCE_M", 1.0)
    if not np.isfinite([margin, clearance]).all() or margin < 1 or clearance <= 0:
        raise ValueError("telescope framing margin and clearance must be positive without cropping")
    tangent = np.tan(vertical_fov_rad / 2)
    constraints = np.maximum(abs(camera_offsets[:, 0]) / (tangent * aspect), abs(camera_offsets[:, 1]) / tangent) * margin + camera_offsets[:, 2]
    distance = float(max(constraints.max(), camera_offsets[:, 2].max() + clearance))
    target = center + orientation @ local_target
    eye = target + direction * distance
    return {
        "eye": eye,
        "target": target,
        "up": rotation[:, 1],
        "rotation": rotation,
        "tracking_basis": frame,
        "distance_m": distance,
        "nearest_bound_depth_m": float(distance - camera_offsets[:, 2].max()),
        "metadata": {
            "preset": preset,
            "geometry_path": description["geometry_path"],
            "bound_minimum_m": description["minimum_m"],
            "bound_maximum_m": description["maximum_m"],
            "registered_axes": description["axes"],
            "aim_offset_body_m": local_target.tolist(),
            "view_side": {
                "sunward_three_quarter": "registered warm side",
                "optics_three_quarter": "boresight and cold side",
                "shield_edge": "normal to the boresight/sunward plane",
                "body_inspection": "cold-side oblique",
                "orbital_follow": "trailing heliocentric transverse direction",
            }[preset],
            "follow_frame": "heliocentric orbital basis" if preset == "orbital_follow" else "registered body attitude",
            "field_of_view_y_rad": float(vertical_fov_rad),
            "aspect": float(aspect),
            "frame_margin": margin,
            "physical_state_changed": False,
            "lighting_changed": False,
            "qualification": "source asset dimensions and registration retain their published limitations; an inspection camera does not establish optical visibility or mission attitude accuracy",
        },
    }


def encounter_pose(description, center, orientation, inspector, vertical_fov_rad, aspect):
    """Fit both real bounds in a target-attached view without using inspector attitude for pointing."""
    center = _vector(center, "physical target center")
    orientation = _rotation(orientation)
    vehicle_center = _vector(inspector["body_state"][:3], "inspector model origin")
    vehicle_basis = _rotation(inspector["body_to_inertial"])
    vehicle_bounds = np.asarray(inspector["body_bounds_m"], dtype=np.float64)
    if vehicle_bounds.shape != (2, 3):
        raise ValueError("inspector bounds must contain minimum and maximum physical metre coordinates")
    vehicle_corners = bounds_corners({"minimum_m": vehicle_bounds[0], "maximum_m": vehicle_bounds[1]})
    azimuth = knob("OBS_ENCOUNTER_VIEW_AZIMUTH_DEG", 45.0)
    elevation = knob("OBS_ENCOUNTER_VIEW_ELEVATION_DEG", 25.0)
    margin = knob("OBS_ENCOUNTER_VIEW_MARGIN", 1.15)
    clearance = knob("OBS_ENCOUNTER_VIEW_CLEARANCE_M", 1.0)
    if (
        not np.isfinite([vertical_fov_rad, aspect, azimuth, elevation, margin, clearance]).all()
        or not 0 < vertical_fov_rad < np.pi
        or aspect <= 0
        or not -90 < elevation < 90
        or margin < 1
        or clearance <= 0
    ):
        raise ValueError("encounter framing requires valid perspective geometry, uncropped margin and positive clearance")
    optics = unit(_vector(description["axes"]["boresight"], "registered boresight"))
    warm = unit(_vector(description["axes"]["sunward"], "registered sunward axis"))
    side = np.cross(optics, warm)
    if np.linalg.norm(side) <= knob("OBS_TELESCOPE_AXIS_MIN_SINE", 1e-8):
        raise ValueError("registered optics and sunward axes cannot define the encounter view")
    side = unit(side)
    warm = unit(np.cross(side, optics))
    azimuth, elevation = np.radians([azimuth, elevation])
    horizontal = np.cos(azimuth) * warm + np.sin(azimuth) * side
    direction = orientation @ unit(np.cos(elevation) * horizontal + np.sin(elevation) * optics)
    up = orientation @ unit(-np.sin(elevation) * horizontal + np.cos(elevation) * optics)
    rotation = look_rotation(direction, np.zeros(3), up)
    offsets = np.vstack((bounds_corners(description) @ orientation.T, (vehicle_center - center) + vehicle_corners @ vehicle_basis.T))
    projected = offsets @ rotation
    aim = (projected.min(axis=0) + projected.max(axis=0)) / 2
    camera_offsets = projected - aim
    tangent = np.tan(vertical_fov_rad / 2)
    constraints = np.maximum(abs(camera_offsets[:, 0]) / (tangent * aspect), abs(camera_offsets[:, 1]) / tangent) * margin + camera_offsets[:, 2]
    distance = float(max(constraints.max(), camera_offsets[:, 2].max() + clearance))
    target = center + rotation @ aim
    eye = target + direction * distance
    return {
        "eye": eye,
        "target": target,
        "up": rotation[:, 1],
        "rotation": rotation,
        "distance_m": distance,
        "nearest_bound_depth_m": float(distance - camera_offsets[:, 2].max()),
        "metadata": {
            "preset": "inspector_overview",
            "geometry_path": description["geometry_path"],
            "target_bound_minimum_m": description["minimum_m"],
            "target_bound_maximum_m": description["maximum_m"],
            "inspector_body_bounds_m": vehicle_bounds.tolist(),
            "origin_separation_m": float(np.linalg.norm(vehicle_center - center)),
            "follow_frame": "registered target body attitude; inspector attitude changes bounds only",
            "field_of_view_y_rad": float(vertical_fov_rad),
            "aspect": float(aspect),
            "frame_margin": margin,
            "azimuth_deg": float(np.degrees(azimuth)),
            "elevation_deg": float(np.degrees(elevation)),
            "physical_state_changed": False,
            "lighting_changed": False,
            "qualification": "external geometric overview of retained physical bounds; framing does not establish visibility, exact clearance or sensor validity",
        },
    }
