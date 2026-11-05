"""Inspector v3 payload overlay: the v2 VERITAS H body referenced unchanged, with the selected payload added beside it.

Every part is authored in the body frame of /World/VeritasH and placed under the prim that carries it, so an articulated
parent moves its payload. Cameras are UsdGeom cameras looking down their local -Z with +Y up, turned so the optical axis
and up direction match the mount record. Spot heads are fixed, toed in so their beam axes cross the telephoto boresight
at the inspection standoff, and emit through one shaped point light whose authored power is the target on-axis
intensity over the RTX candela per authored lumen measured for their cone. No new semantic class is introduced: spot
heads carry the floodlight class and the new sensors the optical_payload class, so every consumer's label map holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from programs import semantics

ROOT = "/World/VeritasH"
LOOKS = f"{ROOT}/Looks"


def _local_matrix(stage: Usd.Stage, parent: str, position_body: np.ndarray, rotation_body: np.ndarray) -> Gf.Matrix4d:
    """The local transform under a parent prim that places a frame at a body position with a body rotation (columns are the frame axes in body)."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    parent_to_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
    root_to_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ROOT))
    body = Gf.Matrix4d(Gf.Matrix3d(*[float(v) for v in np.asarray(rotation_body).T.reshape(-1)]), Gf.Vec3d(*[float(v) for v in position_body]))
    return body * root_to_world * parent_to_world.GetInverse()


def _place(stage: Usd.Stage, path: str, parent: str, position_body, rotation_body) -> UsdGeom.Xform:
    xform = UsdGeom.Xform.Define(stage, path)
    xform.ClearXformOpOrder()
    xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(_local_matrix(stage, parent, np.asarray(position_body, dtype=float), np.asarray(rotation_body, dtype=float)))
    return xform


def frame_from_axis(axis: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Columns (x, y, z) of a frame whose +Y is the axis and whose +Z leans toward the up hint."""
    y = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    up = np.asarray(up_hint, dtype=float)
    if abs(float(np.dot(up / np.linalg.norm(up), y))) > 0.999:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(y, up)
    x /= np.linalg.norm(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _bind(prim: Usd.Prim, material: str) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material.Get(prim.GetStage(), f"{LOOKS}/{material}"))


def author_camera(stage: Usd.Stage, parent: str, name: str, record: dict[str, Any]) -> str:
    """A camera prim at a mount: optical axis and up from the mount record, focal length and sensor apertures from the camera record, clipping and focus from its resolved settings."""
    rotation = frame_from_axis(np.asarray(record["optical_axis_body"]), np.asarray(record["up_body"]))
    # the camera's local -Z is the optical axis and +Y its up: map body (x, axis, up) onto camera (x, up, -view)
    camera_frame = np.stack([rotation[:, 0], rotation[:, 2], -rotation[:, 1]], axis=1)
    path = f"{parent}/{name}"
    camera = UsdGeom.Camera.Define(stage, path)
    UsdGeom.Xformable(camera).AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(_local_matrix(stage, parent, np.asarray(record["position_body_m"]), camera_frame))
    mm = 1e3
    camera.CreateFocalLengthAttr(float(record["focal_length_m"]) * mm)
    camera.CreateHorizontalApertureAttr(float(record["resolution_pixels"][0] * record["pixel_pitch_m"]) * mm)
    camera.CreateVerticalApertureAttr(float(record["resolution_pixels"][1] * record["pixel_pitch_m"]) * mm)
    camera.CreateFStopAttr(float(record["f_number"]))
    camera.CreateFocusDistanceAttr(float(record["focus_distance_m"]))
    camera.CreateClippingRangeAttr(Gf.Vec2f(float(record["near_clip_m"]), float(record["far_clip_m"])))
    prim = camera.GetPrim()
    for key in ("band", "reference_hardware", "role"):
        prim.CreateAttribute(f"inspector:{key}", Sdf.ValueTypeNames.String).Set(str(record[key]))
    prim.CreateAttribute("inspector:pixelPitchM", Sdf.ValueTypeNames.Double).Set(float(record["pixel_pitch_m"]))
    prim.CreateAttribute("inspector:resolutionPixels", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(*[int(v) for v in record["resolution_pixels"]]))
    return path


def author_camera_body(stage: Usd.Stage, parent: str, name: str, record: dict[str, Any], body: dict[str, Any]) -> str:
    """The visible lens of a camera: a barrel of the datasheet diameter and length behind the entrance pupil, a band near its front and the front element of the pupil diameter, all behind the camera prim so they never enter its view."""
    rotation = frame_from_axis(np.asarray(record["optical_axis_body"]), np.asarray(record["up_body"]))
    path = f"{parent}/{name}Body"
    _place(stage, path, parent, record["position_body_m"], rotation)
    radius, length, gap = float(body["diameter_m"]) / 2, float(body["length_m"]), float(body["pupil_gap_m"])
    pupil = float(record["focal_length_m"]) / float(record["f_number"]) / 2
    _cylinder(stage, f"{path}/Barrel", radius, length, -gap - body["element_m"] - length / 2, body["barrel_material"])
    _cylinder(stage, f"{path}/Band", radius * body["band_scale"], body["band_m"], -gap - body["element_m"] - body["band_offset_m"], body["band_material"])
    _cylinder(stage, f"{path}/FrontElement", min(pupil, radius), body["element_m"], -gap - body["element_m"] / 2, body["element_material"])
    return path


def _box(stage: Usd.Stage, path: str, size, material: str) -> Usd.Prim:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
    _bind(cube.GetPrim(), material)
    return cube.GetPrim()


def _cylinder(stage: Usd.Stage, path: str, radius: float, height: float, centre_y: float, material: str) -> Usd.Prim:
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateAxisAttr(UsdGeom.Tokens.y)
    cylinder.CreateRadiusAttr(float(radius))
    cylinder.CreateHeightAttr(float(height))
    cylinder.AddTranslateOp().Set(Gf.Vec3d(0.0, float(centre_y), 0.0))
    _bind(cylinder.GetPrim(), material)
    return cylinder.GetPrim()


def _paraboloid(stage: Usd.Stage, path: str, focal_m: float, rim_radius_m: float, vertex_y: float, segments: int, rings: int, material: str) -> Usd.Prim:
    """An open paraboloid reflector opening toward +Y, vertex at vertex_y, as an inward-facing mesh."""
    radii = np.linspace(0.0, rim_radius_m, rings + 1)
    angles = np.linspace(0.0, 2 * math.pi, segments, endpoint=False)
    points = [(r * math.cos(a), vertex_y + r * r / (4 * focal_m), r * math.sin(a)) for r in radii for a in angles]
    counts, indices = [], []
    for i in range(rings):
        for j in range(segments):
            a, b = i * segments + j, i * segments + (j + 1) % segments
            counts.append(4)
            indices += [a, a + segments, b + segments, b]
    # analytic surface normals oriented with the face winding, so a consumer that translates normals reads the same side a renderer derives
    normals = [Gf.Vec3f(*(np.array([x / (2 * focal_m), -1.0, z / (2 * focal_m)]) / math.sqrt(1.0 + (x * x + z * z) / (4 * focal_m * focal_m)))) for x, _, z in points]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    _bind(mesh.GetPrim(), material)
    return mesh.GetPrim()


def spot_geometry(spot: dict[str, Any], head: dict[str, Any]) -> dict[str, float]:
    """Head dimensions from the trade's aperture and reflector focal length and the declared wall, bezel and electronics depth."""
    aperture_r = float(spot["aperture_m"]) / 2
    focal = float(spot["reflector_focal_m"])
    depth = aperture_r**2 / (4 * focal)
    return {"aperture_radius_m": aperture_r, "reflector_focal_m": focal, "reflector_depth_m": depth, "housing_radius_m": aperture_r + float(head["wall_m"]), "housing_length_m": depth + float(head["electronics_depth_m"]), "bezel_depth_m": float(head["bezel_depth_m"])}


def author_spot_head(stage: Usd.Stage, parent: str, name: str, *, position_body, beam_body, dims: dict[str, float], photometric_power_lm: float, cone_deg: float, softness: float, colour_temperature_k: float, target_cd: float, segments: int) -> dict[str, Any]:
    """One fixed spot head: housing, bezel, paraboloid reflector, cover glass and a shaped point light at the aperture emitting along the beam axis."""
    rotation = frame_from_axis(np.asarray(beam_body), np.array([0.0, 0.0, 1.0]))
    head_path = f"{parent}/{name}"
    _place(stage, head_path, parent, position_body, rotation)
    front = 0.0
    back = -dims["housing_length_m"]
    _cylinder(stage, f"{head_path}/Housing", dims["housing_radius_m"], dims["housing_length_m"], (front + back) / 2, "DarkAnodised")
    _cylinder(stage, f"{head_path}/Bezel", dims["housing_radius_m"] * 1.04, dims["bezel_depth_m"], front - dims["bezel_depth_m"] / 2, "DarkAnodised")
    _paraboloid(stage, f"{head_path}/Reflector", dims["reflector_focal_m"], dims["aperture_radius_m"], front - dims["reflector_depth_m"] - 1e-3, segments, max(4, segments // 6), "FloodReflector")
    _cylinder(stage, f"{head_path}/CoverGlass", dims["aperture_radius_m"], 0.004, front + 0.002, "FloodGlass")
    light = UsdLux.SphereLight.Define(stage, f"{head_path}/Light")
    light.CreateRadiusAttr(dims["aperture_radius_m"])
    light.CreateTreatAsPointAttr(True)
    light.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI"]))
    light.GetPrim().CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int).Set(2505)
    light.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(float(photometric_power_lm))
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(float(colour_temperature_k))
    light.CreateNormalizeAttr(True)
    shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
    shaping.CreateShapingConeAngleAttr(float(cone_deg))
    shaping.CreateShapingConeSoftnessAttr(float(softness))
    # the head frame's +Y is the beam; the light's -Z must point along it
    UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(0.0, front + 0.005, 0.0))
    UsdGeom.Xformable(light).AddRotateXOp().Set(90.0)
    light.GetPrim().CreateAttribute("inspector:spot", Sdf.ValueTypeNames.Token).Set(name)
    light.GetPrim().CreateAttribute("inspector:targetOnAxisCd", Sdf.ValueTypeNames.Double).Set(float(target_cd))
    emitted = np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(light.GetPrim()).TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)))
    root_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(ROOT))
    beam_world = np.asarray(root_world.TransformDir(Gf.Vec3d(*[float(v) for v in beam_body])))
    error_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(emitted / np.linalg.norm(emitted), beam_world / np.linalg.norm(beam_world)))))))
    return {"name": name, "path": head_path, "light": str(light.GetPath()), "position_body_m": [float(v) for v in position_body], "beam_body": [float(v) for v in np.asarray(beam_body) / np.linalg.norm(beam_body)], "emission_error_deg": error_deg}


def author_lump(stage: Usd.Stage, parent: str, name: str, *, position_body, size_m, axis_body, material: str) -> str:
    """A visible equipment box at a body position, its long axis along a body direction."""
    rotation = frame_from_axis(np.asarray(axis_body), np.array([0.0, 0.0, 1.0]))
    path = f"{parent}/{name}"
    _place(stage, path, parent, position_body, rotation)
    _box(stage, f"{path}/Body", size_m, material)
    return path


def label(stage: Usd.Stage, path: str, cls: str) -> None:
    semantics.author_labels(stage.GetPrimAtPath(path), cls)


def toe_in(position_body: np.ndarray, boresight_origin_body: np.ndarray, boresight_body: np.ndarray, range_m: float) -> np.ndarray:
    """The beam axis from a head toward the point on the telephoto boresight at the convergence range."""
    target = np.asarray(boresight_origin_body) + float(range_m) * np.asarray(boresight_body) / np.linalg.norm(boresight_body)
    beam = target - np.asarray(position_body)
    return beam / np.linalg.norm(beam)


def frame_coverage(head_position: np.ndarray, beam: np.ndarray, camera_position: np.ndarray, camera_rotation: np.ndarray, half_fov: tuple[float, float], beam_half_deg: float, range_m: float, samples: int) -> float:
    """Share of the camera frame's footprint on a plane at the range that lies inside the spot's beam half-angle."""
    hx, hy = math.tan(half_fov[0]), math.tan(half_fov[1])
    u, v = np.meshgrid(np.linspace(-hx, hx, samples), np.linspace(-hy, hy, samples))
    rays = camera_rotation[:, 1][None, None, :] + u[..., None] * camera_rotation[:, 0][None, None, :] + v[..., None] * camera_rotation[:, 2][None, None, :]
    points = np.asarray(camera_position) + range_m * rays
    to_point = points - np.asarray(head_position)
    cos = (to_point @ (beam / np.linalg.norm(beam))) / np.linalg.norm(to_point, axis=-1)
    return float((np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) <= beam_half_deg).mean())


def zoom_records(design: dict[str, Any], zoom: dict[str, Any]) -> list[dict[str, Any]]:
    """The thermal zoom at its design mount, toed in to cross the named telephoto's boresight at the site range it is focused for."""
    block = design["cameras"]["thermal_zoom"]
    tele = {m["name"]: m for m in design["cameras"]["telephoto"]["mounts"]}[block["converge_on"]]
    records = []
    for mount in block["mounts"]:
        axis = toe_in(np.asarray(mount["position_body_m"]), np.asarray(tele["position_body_m"]), np.asarray(tele["optical_axis_body"]), float(zoom["focus_distance_m"]))
        up = np.asarray(block["up_hint_body"], dtype=float)
        up = up - (up @ axis) * axis
        records.append({**mount, "optical_axis_body": axis.tolist(), "up_body": (up / np.linalg.norm(up)).tolist(), "focal_length_m": zoom["focal_m"], "resolution_pixels": zoom["px"], "pixel_pitch_m": zoom["pitch_m"], "f_number": zoom["f_number"],
                        "focus_distance_m": zoom["focus_distance_m"], "near_clip_m": block["near_clip_m"], "far_clip_m": block["far_clip_m"], "band": block["band"], "role": block["role"], "reference_hardware": zoom["option"]})
    return records


def camera_records(design: dict[str, Any], engineering_v2: dict[str, Any], selection: dict[str, Any], zoom: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every camera the v3 vehicle carries: the v2 navigation pair from its record, the selected telephoto and LWIR pairs at their design mounts, and the thermal zoom when one is selected."""
    nav = engineering_v2["camera"]
    resolved = nav["resolved"]
    records = [{**m, "focal_length_m": nav["focal_length_m"], "resolution_pixels": nav["resolution_pixels"], "pixel_pitch_m": nav["pixel_pitch_m"], "f_number": resolved["f_number"], "focus_distance_m": resolved["focus_distance_m"], "near_clip_m": resolved["near_clip_m"], "far_clip_m": resolved["far_clip_m"], "band": "visible", "role": "navigation", "reference_hardware": nav["reference_hardware"]} for m in nav["mounts"]]
    for key, chosen in (("telephoto", selection["telephoto"]), ("lwir", selection["lwir"])):
        block = design["cameras"][key]
        for mount in block["mounts"]:
            records.append({**mount, "focal_length_m": chosen["focal_m"], "resolution_pixels": chosen["px"], "pixel_pitch_m": chosen["pitch_m"], "f_number": block["f_number"], "focus_distance_m": block["focus_distance_m"], "near_clip_m": block["near_clip_m"], "far_clip_m": block["far_clip_m"], "band": block["band"], "role": block["role"], "reference_hardware": chosen["option"]})
    if zoom is not None:
        if "thermal_zoom" not in design["cameras"]:
            raise ValueError("a thermal zoom is selected but the design carries no cameras.thermal_zoom mount")
        records.extend(zoom_records(design, zoom))
    return records


def build_overlay(out_usda, design: dict[str, Any], engineering_v2: dict[str, Any], selection: dict[str, Any], *, spot_power_lm: float, zoom: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the v3 asset: the v2 body referenced at its root, the camera prims, star trackers, temperature points and fixed spot heads under the bus payload group, each labelled with an existing class."""
    base = design["extends"]
    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, 1.0)
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, "Z")
    layer.documentation = f"{design['name']}: {base['basis']}; written by src/observatory/inspector_payload_v3.py"
    stage = Usd.Stage.Open(layer)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.Xform.Define(stage, ROOT).GetPrim().GetReferences().AddReference(base["asset"], base["root_prim"])
    group = f"{ROOT}/{design['parent_prim']}/{design['group']}"
    UsdGeom.Xform.Define(stage, group)
    record: dict[str, Any] = {"group": group, "cameras": [], "trackers": [], "spots": [], "temperature_points": [], "lumps": []}
    cameras = camera_records(design, engineering_v2, selection, zoom)
    UsdGeom.Xform.Define(stage, f"{group}/Cameras")
    for camera in cameras:
        entry = {**camera, "path": author_camera(stage, f"{group}/Cameras", camera["name"], camera)}
        body = next((block.get("body") for block in design["cameras"].values() if block.get("role") == camera["role"]), None)
        if body:
            entry["body_path"] = author_camera_body(stage, f"{group}/Cameras", camera["name"], camera, body)
        record["cameras"].append(entry)
    label(stage, f"{group}/Cameras", "optical_payload")
    UsdGeom.Xform.Define(stage, f"{group}/StarTrackers")
    for tracker in design["star_trackers"]["mounts"]:
        path = author_lump(stage, f"{group}/StarTrackers", tracker["name"], position_body=tracker["position_body_m"], size_m=[design["star_trackers"]["size_m"][0], design["star_trackers"]["size_m"][2], design["star_trackers"]["size_m"][1]], axis_body=tracker["boresight_body"], material="DarkAnodised")
        record["trackers"].append({**tracker, "path": path})
    label(stage, f"{group}/StarTrackers", "optical_payload")
    spots = design["spots"]
    spot = selection["spot"]
    dims = spot_geometry(spot, spots["head"])
    tele = design["cameras"]["telephoto"]["mounts"]
    boresight_origin = np.mean([np.asarray(m["position_body_m"]) for m in tele], axis=0)
    UsdGeom.Xform.Define(stage, f"{group}/Spots")
    for head in spots["heads"]:
        beam = toe_in(np.asarray(head["position_body_m"]), boresight_origin, np.asarray(tele[0]["optical_axis_body"]), float(spots["convergence_range_m"]))
        authored = author_spot_head(stage, f"{group}/Spots", head["name"], position_body=head["position_body_m"], beam_body=beam, dims=dims, photometric_power_lm=spot_power_lm, cone_deg=float(spot["beam_half_angle_deg"]), softness=float(spots["cone_softness"]), colour_temperature_k=float(spots["colour_temperature_k"]), target_cd=float(spot["on_axis_cd"]), segments=int(spots["head"]["reflector_segments"]))
        bracket_z = float(np.sign(head["position_body_m"][2])) * (abs(float(head["position_body_m"][2])) - dims["housing_radius_m"] - spots["bracket"]["size_m"][2] / 2)
        bracket_centre = [head["position_body_m"][0], head["position_body_m"][1] - dims["housing_length_m"] / 2, bracket_z]
        authored["bracket"] = author_lump(stage, f"{group}/Spots", f"{head['name']}Bracket", position_body=bracket_centre, size_m=spots["bracket"]["size_m"], axis_body=[0.0, 1.0, 0.0], material="BrushedAluminium")
        authored["bracket_centre_body_m"] = bracket_centre
        record["spots"].append(authored)
    label(stage, f"{group}/Spots", "floodlight")
    counts = design["temperature_sensors"]
    points = [(f"{s['name']}_{k}", s["position_body_m"]) for s in record["spots"] for k in range(int(counts["count_per_spot"]))]
    points += [(c["name"], c["position_body_m"]) for c in record["cameras"] if c["role"] != "navigation"] + [(t["name"], t["position_body_m"]) for t in record["trackers"]] + [(f"Processor_{k}", design["processor"]["center_body_m"]) for k in range(int(counts["count_processor"]))]
    UsdGeom.Xform.Define(stage, f"{group}/TemperatureSensors")
    for name, position in points:
        path = f"{group}/TemperatureSensors/{name}"
        _place(stage, path, f"{group}/TemperatureSensors", position, np.eye(3))
        stage.GetPrimAtPath(path).CreateAttribute("inspector:sensor", Sdf.ValueTypeNames.Token).Set("TMP117")
        record["temperature_points"].append({"name": name, "position_body_m": list(position), "path": path})
    record["spot_dims"] = dims
    record["boresight_origin_body_m"] = boresight_origin.tolist()
    stage.GetRootLayer().Save()
    return record


def author_showroom(out_usda, assets: dict[str, str], sun_source: dict[str, Any], sun_toward: tuple[float, float, float], *, panel_distance_m: float, panel_half_m: float, panel_albedo: float, label_class: str) -> dict[str, Any]:
    """A stage holding the inspector once, a variant per asset referenced at its body root, and a lighting variant: the mission Sun cloned along a direction, or darkness with a Lambert panel ahead so the inspector's own lights are the only light."""
    from dtlib import lampfixture

    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, 1.0)
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, "Z")
    stage = Usd.Stage.Open(layer)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    inspector = UsdGeom.Xform.Define(stage, "/World/Inspector").GetPrim()
    asset_set = inspector.GetVariantSets().AddVariantSet("asset")
    for name, path in assets.items():
        asset_set.AddVariant(name)
        asset_set.SetVariantSelection(name)
        with asset_set.GetVariantEditContext():
            inspector.GetReferences().AddReference(str(path), ROOT)
    asset_set.SetVariantSelection(next(iter(assets)))
    environment = UsdGeom.Xform.Define(stage, "/World/Environment").GetPrim()
    lighting = environment.GetVariantSets().AddVariantSet("lighting")
    lighting.AddVariant("sun")
    lighting.SetVariantSelection("sun")
    with lighting.GetVariantEditContext():
        lampfixture.clone_light(stage, sun_source, {}, (0.0, 0.0, 0.0), sun_toward, path="/World/Environment/Sun")
    lighting.AddVariant("dark")
    lighting.SetVariantSelection("dark")
    with lighting.GetVariantEditContext():
        material = lampfixture._lambert_material(stage, "/World/Environment/Looks/Lambert", panel_albedo)
        mesh = UsdGeom.Mesh.Define(stage, "/World/Environment/Panel")
        h, y = float(panel_half_m), float(panel_distance_m)
        mesh.CreatePointsAttr([Gf.Vec3f(-h, y, -h), Gf.Vec3f(h, y, -h), Gf.Vec3f(h, y, h), Gf.Vec3f(-h, y, h)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])
        mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        semantics.author_labels(mesh.GetPrim(), label_class)
    lighting.SetVariantSelection("sun")
    stage.GetRootLayer().Save()
    return {"path": str(out_usda), "assets": dict(assets), "lighting": ["sun", "dark"]}


def author_demo_stage(out_usda, asset: str, sun_source: dict[str, Any], studios: dict[str, tuple[float, float, float]], *, panel_ranges_m: list[float], panel_half_m: float, panel_albedo: float, label_class: str, flood_lights: list[str]) -> dict[str, Any]:
    """The v3 inspector alone, lit for close views by the mission Sun cloned along each named direction, or in darkness with a Lambert panel ahead at each declared range, with a floods variant that can leave the spot heads as the only light."""
    from dtlib import lampfixture

    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, 1.0)
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, "Z")
    stage = Usd.Stage.Open(layer)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    inspector = UsdGeom.Xform.Define(stage, "/World/Inspector").GetPrim()
    inspector.GetReferences().AddReference(str(asset), ROOT)
    environment = UsdGeom.Xform.Define(stage, "/World/Environment").GetPrim()
    lighting = environment.GetVariantSets().AddVariantSet("lighting")
    for name, toward in studios.items():
        lighting.AddVariant(name)
        lighting.SetVariantSelection(name)
        with lighting.GetVariantEditContext():
            lampfixture.clone_light(stage, sun_source, {}, (0.0, 0.0, 0.0), tuple(toward), path="/World/Environment/Sun")
    material = lampfixture._lambert_material(stage, "/World/Environment/Looks/Lambert", panel_albedo)
    variants = []
    for range_m in panel_ranges_m:
        name = f"dark_{range_m:g}m"
        variants.append(name)
        lighting.AddVariant(name)
        lighting.SetVariantSelection(name)
        with lighting.GetVariantEditContext():
            mesh = UsdGeom.Mesh.Define(stage, "/World/Environment/Panel")
            h, y = float(panel_half_m), float(range_m)
            mesh.CreatePointsAttr([Gf.Vec3f(-h, y, -h), Gf.Vec3f(h, y, -h), Gf.Vec3f(h, y, h), Gf.Vec3f(-h, y, h)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])
            mesh.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            semantics.author_labels(mesh.GetPrim(), label_class)
    lighting.SetVariantSelection(next(iter(studios)))
    # a floods variant on the inspector, so the darkness views can leave only the spot heads lighting the panel
    floods = inspector.GetVariantSets().AddVariantSet("floods")
    floods.AddVariant("on")
    floods.AddVariant("off")
    floods.SetVariantSelection("off")
    with floods.GetVariantEditContext():
        for path in flood_lights:
            stage.OverridePrim(path.replace(ROOT, "/World/Inspector")).CreateAttribute("visibility", Sdf.ValueTypeNames.Token, variability=Sdf.VariabilityVarying).Set(UsdGeom.Tokens.invisible)
    floods.SetVariantSelection("on")
    stage.GetRootLayer().Save()
    return {"path": str(out_usda), "asset": str(asset), "lighting": [*studios, *variants], "studios": {k: list(v) for k, v in studios.items()}, "floods": ["on", "off"]}


def author_vehicle_sheet(out_usda, assets: dict[str, str], sun_source: dict[str, Any], sun_emit_toward: tuple[float, float, float], *, dome_intensity: float) -> dict[str, Any]:
    """A presentation stage for one vehicle at a time: an asset variant per inspector, the mission Sun cloned to emit along a direction, a dome fill, and every light the vehicles carry switched off."""
    from dtlib import lampfixture

    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, 1.0)
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, "Z")
    stage = Usd.Stage.Open(layer)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    inspector = UsdGeom.Xform.Define(stage, "/World/Inspector").GetPrim()
    asset_set = inspector.GetVariantSets().AddVariantSet("asset")
    hidden: dict[str, list[str]] = {}
    for name, path in assets.items():
        asset_set.AddVariant(name)
        asset_set.SetVariantSelection(name)
        with asset_set.GetVariantEditContext():
            inspector.GetReferences().AddReference(str(path), ROOT)
        lights = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Inspector")) if p.HasAPI(UsdLux.LightAPI)]
        with asset_set.GetVariantEditContext():
            for light in lights:
                stage.OverridePrim(light).CreateAttribute("visibility", Sdf.ValueTypeNames.Token, variability=Sdf.VariabilityVarying).Set(UsdGeom.Tokens.invisible)
        hidden[name] = lights
    asset_set.SetVariantSelection(next(iter(assets)))
    UsdGeom.Xform.Define(stage, "/World/Environment")
    lampfixture.clone_light(stage, sun_source, {}, (0.0, 0.0, 0.0), tuple(sun_emit_toward), path="/World/Environment/Sun")
    dome = UsdLux.DomeLight.Define(stage, "/World/Environment/PresentationFill")
    dome.CreateIntensityAttr(float(dome_intensity))
    dome.GetPrim().SetCustomDataByKey("presentation", "fill light of the vehicle sheet only; never in a measurement")
    stage.GetRootLayer().Save()
    return {"path": str(out_usda), "assets": dict(assets), "hidden_vehicle_lights": hidden, "sun_emit_toward": list(sun_emit_toward), "dome_intensity": float(dome_intensity)}


def compose_mass(dry: dict[str, Any], lumps: list[dict[str, Any]]) -> dict[str, Any]:
    """Dry mass, centre of mass and inertia about it of the v2 components plus point-box lumps, by the parallel-axis theorem."""
    parts = [{"name": c["name"], "mass_kg": float(c["mass_kg"]), "center_m": np.asarray(c["center_m"], dtype=float), "inertia": np.asarray(c["inertia_com_kg_m2"], dtype=float)} for c in dry["components"]]
    for lump in lumps:
        a, b, c = (float(v) for v in lump["size_m"])
        m = float(lump["mass_kg"])
        parts.append({"name": lump["name"], "mass_kg": m, "center_m": np.asarray(lump["center_m"], dtype=float), "inertia": np.diag([m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12])})
    mass = sum(p["mass_kg"] for p in parts)
    com = sum(p["mass_kg"] * p["center_m"] for p in parts) / mass
    inertia = np.zeros((3, 3))
    for p in parts:
        d = p["center_m"] - com
        inertia += p["inertia"] + p["mass_kg"] * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return {"mass_kg": mass, "center_of_mass_body_m": com.tolist(), "inertia_com_kg_m2": inertia.tolist(), "components": len(parts), "eigenvalues": np.linalg.eigvalsh(inertia).tolist()}
