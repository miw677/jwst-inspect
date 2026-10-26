"""g3-raster-v1 light parsing, radiometry, family masks and shading terms, all on the CPU (no nvdiffrast)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from G2_benchmark.raster import nvdiffrast_capture as arm
from G2_benchmark.raster.families import class_family_lut, family_id
from interface.group2.component_gt import FAMILY_IDS, FINE_TO_FAMILY, IGNORE_ID


INSPECTOR = "/World/Inspector"
LAMP_POWER = 87951.39


# ========================================================================================================
# SYNTHETIC STAGE: TWO MESHES, THE L0 LIGHT TYPES AND AN INSPECTOR ROOT AT A STALE POSE
# ========================================================================================================
def _triangle(stage, path, label=None, points=((0, 0, 0), (1, 0, 0), (0, 1, 0))):
    from pxr import Gf, Sdf, UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    if label:
        mesh.GetPrim().CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([label])
    return mesh


def _distant(stage, path, intensity, angle, **inputs):
    from pxr import UsdLux

    light = UsdLux.DistantLight.Define(stage, path)
    api = UsdLux.LightAPI(light.GetPrim())
    api.CreateIntensityAttr(intensity)
    light.CreateAngleAttr(angle)
    for name, value in inputs.items():
        getattr(api, f"Create{name}Attr")(value)
    return light


def _write_stage(path, *, reset_inspector_mesh=False):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    _triangle(stage, "/World/Target/Bus", "spacecraft_bus")
    UsdGeom.Xform.Define(stage, INSPECTOR).AddTranslateOp().Set(Gf.Vec3d(37.5, 0, 0))
    body = _triangle(stage, f"{INSPECTOR}/Visual/Body")
    if reset_inspector_mesh:
        body.SetResetXformStack(True)

    _distant(stage, "/World/Sun", 66050.0, 0.53, Normalize=True, Color=Gf.Vec3f(1.1249, 0.9657, 0.9719))
    fill = _distant(stage, "/World/FillPositiveX", 52500.0, 10.0, Specular=0.15)
    UsdGeom.Xformable(fill).AddRotateYOp().Set(90.0)
    _distant(stage, "/World/Warm", 10.0, 0.53, Color=Gf.Vec3f(0.5, 1.0, 1.0), EnableColorTemperature=True,
             ColorTemperature=3000.0)
    _distant(stage, "/World/Dark", 5.0, 0.53, Diffuse=0.0, Specular=0.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/StarDome")
    for name, value in (("Intensity", 2000.0), ("Diffuse", 0.0), ("Specular", 0.0)):
        getattr(UsdLux.LightAPI(dome.GetPrim()), f"Create{name}Attr")(value)

    lamp = UsdLux.SphereLight.Define(stage, f"{INSPECTOR}/Visual/Lamp/Light")
    lamp.CreateRadiusAttr(0.1188)
    lamp.CreateTreatAsPointAttr(True)
    api = UsdLux.LightAPI(lamp.GetPrim())
    for name, value in (("Intensity", 1.0), ("Normalize", True), ("EnableColorTemperature", True),
                        ("ColorTemperature", 4000.0)):
        getattr(api, f"Create{name}Attr")(value)
    shaping = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
    shaping.CreateShapingConeAngleAttr(22.0)
    shaping.CreateShapingConeSoftnessAttr(0.3)
    # Kit's photometric schema is unregistered in plain pxr: author it the way the capture's flattened scene holds it
    listed = Sdf.TokenListOp()
    listed.prependedItems = ["PhotometricAreaLightAPI", "ShapingAPI"]
    lamp.GetPrim().SetMetadata("apiSchemas", listed)
    lamp.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(LAMP_POWER)
    lamp.SetResetXformStack(True)
    lamp.AddTranslateOp().Set(Gf.Vec3d(34.8, 3.7, 0.5))
    stage.Save()
    return path


@pytest.fixture
def scene(tmp_path):
    pytest.importorskip("pxr")
    return arm.extract(_write_stage(tmp_path / "lights.usda"), inspector_prim=INSPECTOR)


# ========================================================================================================
# LIGHT PARSING
# ========================================================================================================
def test_extract_parses_distant_and_sphere_lights_and_skips_dome_and_dark(scene):
    lights = {light["prim"]: light for light in scene["lights"]}
    assert sorted(lights) == ["/World/FillPositiveX", f"{INSPECTOR}/Visual/Lamp/Light", "/World/Sun", "/World/Warm"]
    assert scene["skipped_lights"] == {"/World/Dark": "diffuse and specular are both 0",
                                       "/World/StarDome": "dome light: lights only the background in RTX"}

    sun = lights["/World/Sun"]
    assert (sun["type"], sun["normalize"], sun["diffuse"], sun["specular"], sun["shadow_enable"]) == \
        ("distant", True, 1.0, 1.0, True)
    assert sun["angle_deg"] == pytest.approx(0.53)
    assert sun["color"] == pytest.approx([1.1249, 0.9657, 0.9719], rel=1e-6)

    fill = lights["/World/FillPositiveX"]
    assert fill["normalize"] is False and fill["specular"] == pytest.approx(0.15) and fill["angle_deg"] == 10.0
    assert fill["toward_light"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)


def test_sphere_lamp_reads_shaping_photometric_power_and_colour_temperature(scene):
    from pxr import UsdLux

    lamp = next(light for light in scene["lights"] if light["type"] == "sphere")
    assert lamp["cone_angle_deg"] == 22.0 and lamp["cone_softness"] == pytest.approx(0.3) and lamp["focus"] == 0.0
    assert lamp["photometric_power"] == pytest.approx(LAMP_POWER, rel=1e-6)
    assert lamp["treat_as_point"] is True and lamp["radius"] == pytest.approx(0.1188) and lamp["normalize"] is True
    assert lamp["color_temperature_k"] == 4000.0
    assert lamp["color"] == pytest.approx(list(UsdLux.BlackbodyTemperatureAsRgb(4000.0)), rel=1e-6)
    # a reset transform stack under the Inspector is fine for a light: lamps are posed from recorded matrices
    assert np.asarray(lamp["world_matrix"])[3, :3] == pytest.approx([34.8, 3.7, 0.5])


def test_colour_temperature_multiplies_a_luminance_normalised_blackbody(scene):
    from pxr import UsdLux

    warm = next(light for light in scene["lights"] if light["prim"] == "/World/Warm")
    blackbody = np.asarray(UsdLux.BlackbodyTemperatureAsRgb(3000.0), dtype=np.float64)
    assert warm["color"] == pytest.approx((np.array([0.5, 1.0, 1.0]) * blackbody).tolist(), rel=1e-6)
    for kelvin in (3000.0, 4000.0, 6500.0):
        rgb = np.asarray(UsdLux.BlackbodyTemperatureAsRgb(kelvin), dtype=np.float64)
        assert rgb @ [0.2126, 0.7152, 0.0722] == pytest.approx(1.0, abs=1e-6)
    lamp = next(light for light in scene["lights"] if light["type"] == "sphere")
    assert lamp["color"][0] > lamp["color"][1] > lamp["color"][2]


def test_extract_flags_inspector_triangles_and_returns_its_stage_pose(scene):
    assert scene["inspector_tri"].tolist() == [False, True]
    assert [entry["inspector"] for entry in scene["instances"]] == [False, True]
    assert scene["classes"] == {"spacecraft_bus": 1, "UNLABELLED": 2}
    assert np.asarray(scene["inspector_world"])[3, :3] == pytest.approx([37.5, 0.0, 0.0])
    assert scene["positions"][1, :, 0].min() == pytest.approx(37.5)


def test_inspector_mesh_that_resets_its_transform_stack_is_refused(tmp_path):
    pytest.importorskip("pxr")
    with pytest.raises(RuntimeError, match="would not follow the body pose"):
        arm.extract(_write_stage(tmp_path / "reset.usda", reset_inspector_mesh=True), inspector_prim=INSPECTOR)


# ========================================================================================================
# GEOMETRY AND MATERIALS: WORLD NORMALS UNDER A ROTATED, SCALED MESH AND PER-FACE GEOMSUBSET BINDINGS
# ========================================================================================================
def test_authored_normals_follow_the_world_transform_by_the_inverse_transpose(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(tmp_path / "rotated.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddRotateXYZOp().Set(Gf.Vec3f(30.0, 50.0, 70.0))
    # a non-uniform scale on a tilted face separates the inverse transpose from both M and inv(M)
    world.AddScaleOp().Set(Gf.Vec3f(1.0, 2.0, 0.5))
    mesh = _triangle(stage, "/World/Panel", "spacecraft_bus", points=((0, 0, 0), (1, 0, 1), (0, 1, 0)))
    mesh.CreateNormalsAttr([Gf.Vec3f(-1.0, 0.0, 1.0).GetNormalized()] * 3)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    stage.Save()

    scene = arm.extract(tmp_path / "rotated.usda")
    corners = scene["positions"][0].astype(np.float64)
    face = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    normals = scene["normals"][0].astype(np.float64)
    cosines = (normals / np.linalg.norm(normals, axis=1, keepdims=True)) @ (face / np.linalg.norm(face))
    assert np.abs(cosines).min() > 0.999


def _preview_material(stage, path, rgb):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def test_geomsubset_bindings_give_their_faces_their_own_material(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateNew(str(tmp_path / "subsets.usda"))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Blanket")
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in
                           ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0), (3, 0, 0))])
    # two quads (two triangles each) and a triangle in no subset
    mesh.CreateFaceVertexCountsAttr([4, 4, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2, 4, 6, 5])
    colours = {"Base": (0.5, 0.5, 0.5), "Silver": (0.9, 0.9, 0.9), "Black": (0.02, 0.02, 0.02)}
    looks = {name: _preview_material(stage, f"/World/Looks/{name}", rgb) for name, rgb in colours.items()}
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks["Base"])
    binding = UsdShade.MaterialBindingAPI(mesh.GetPrim())
    for name, faces in (("Silver", [0]), ("Black", [1])):
        subset = binding.CreateMaterialBindSubset(name.lower(), faces)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(looks[name])
    stage.Save()

    scene = arm.extract(tmp_path / "subsets.usda")
    diffuse = [scene["materials"][index]["diffuseColor"] for index in scene["material_ids"]]
    expected = [colours[name] for name in ("Silver", "Silver", "Black", "Black", "Base")]
    assert np.allclose(diffuse, expected, atol=1e-6)
    instance = scene["instances"][0]
    assert instance["material"] == "/World/Looks/Base"
    assert [(entry["material"], entry["triangles"]) for entry in instance["subset_materials"]] == \
        [("/World/Looks/Silver", 2), ("/World/Looks/Black", 2)]


# ========================================================================================================
# RADIOMETRY: DISTANT NORMALIZATION, LAMP INTENSITY AND CALIBRATED CONSTANTS
# ========================================================================================================
def test_distant_normalization_follows_usdlux_unless_calibrated():
    assert arm.distant_normalization(10.0, False) == pytest.approx(2 * math.pi * (1 - math.cos(math.radians(5.0))))
    assert arm.distant_normalization(10.0, False) == pytest.approx(0.023909, rel=1e-4)
    assert arm.distant_normalization(0.53, True) == 1.0
    assert arm.distant_normalization(10.0, False, 1.0) == 1.0
    assert arm.distant_normalization(10.0, False, 0.5) == 0.5
    fill = {"intensity": 52500.0, "exposure": 1.0, "angle_deg": 10.0, "normalize": False, "color": [1.0, 0.5, 0.0]}
    expected = 52500.0 * 2.0 * 0.0239086
    assert arm.distant_irradiance(fill) == pytest.approx([expected, expected / 2, 0.0], rel=1e-4)


def test_lamp_intensity_modes():
    lamp = {"photometric_power": LAMP_POWER, "cone_angle_deg": 22.0, "intensity": 1.0, "exposure": 0.0,
            "normalize": True, "radius": 0.1188}
    assert arm.lamp_intensity(lamp, "power_over_cone") == pytest.approx(192236.0, rel=1e-4)
    assert arm.lamp_intensity(lamp, "power_over_4pi") == pytest.approx(LAMP_POWER / (4 * math.pi))
    assert arm.lamp_intensity(lamp, {"candela": 1234.0}) == 1234.0
    unshaped = {**lamp, "cone_angle_deg": None}
    assert arm.lamp_intensity(unshaped, "power_over_cone") == pytest.approx(LAMP_POWER / (4 * math.pi))
    plain = {**lamp, "photometric_power": None, "intensity": 8.0, "exposure": 1.0}
    assert arm.lamp_intensity(plain) == pytest.approx(16.0 * 0.25)
    assert arm.lamp_intensity({**plain, "normalize": False}) == pytest.approx(16.0 * math.pi * 0.1188 ** 2)


def test_resolve_lighting_defaults_and_validation():
    assert arm.resolve_lighting() == {"distant_unnormalized_factor": "usdlux", "lamp_intensity_mode": "power_over_cone",
                                      "ambient_rgb": (0.0, 0.0, 0.0)}
    resolved = arm.resolve_lighting({"distant_unnormalized_factor": 1, "lamp_intensity_mode": {"candela": 7},
                                     "ambient_rgb": [0.1, 0.1, 0.1]})
    assert resolved == {"distant_unnormalized_factor": 1.0, "lamp_intensity_mode": {"candela": 7.0},
                        "ambient_rgb": (0.1, 0.1, 0.1)}
    for bad in ({"distant_unnormalized_factor": "rtx"}, {"distant_unnormalized_factor": -1.0},
                {"distant_unnormalized_factor": True}, {"lamp_intensity_mode": "lumens"},
                {"lamp_intensity_mode": {"candela": -1}}, {"ambient_rgb": [0.1, 0.1]}, {"ambient_rgb": 0.1},
                {"ambient_rgb": "0.1"}, {"gain": 1.0}):
        with pytest.raises(ValueError):
            arm.resolve_lighting(bad)


# ========================================================================================================
# FAMILY MASK LOOKUP
# ========================================================================================================
def test_family_lut_maps_fine_labels_and_unlabelled_to_ignore():
    classes = {"spacecraft_bus": 1, "UNLABELLED": 2, "primary_mirror_segment": 3, "inspector_body": 4,
               "thermal_blanket": 5}
    assert class_family_lut(classes).tolist() == [0, 4, 255, 1, 9, 8]
    assert class_family_lut(classes).dtype == np.uint8
    assert IGNORE_ID == 255 and family_id("UNLABELLED") == IGNORE_ID
    assert all(family_id(label) == FAMILY_IDS[family] for label, family in FINE_TO_FAMILY.items())


def test_family_lut_rejects_unknown_labels_and_bad_ids():
    with pytest.raises(ValueError, match="Unmapped Raster mesh label"):
        class_family_lut({"spacecraft_bus": 1, "harness": 2})
    with pytest.raises(ValueError):
        class_family_lut({"spacecraft_bus": 0})
    with pytest.raises(ValueError):
        class_family_lut({"spacecraft_bus": 1, "thermal_blanket": 1})


# ========================================================================================================
# SHADOW DECISIONS AND SHADING TERMS ON A CPU STAND-IN
# ========================================================================================================
def test_inspector_can_shadow_only_upstream_and_overlapping():
    toward = [1.0, 0.0, 0.0]
    assert arm.inspector_can_shadow(toward, [30.0, 0.0, 0.0], 3.0, [0.0, 0.0, 0.0], 10.0)
    assert not arm.inspector_can_shadow(toward, [-30.0, 0.0, 0.0], 3.0, [0.0, 0.0, 0.0], 10.0)
    assert not arm.inspector_can_shadow(toward, [30.0, 30.0, 0.0], 3.0, [0.0, 0.0, 0.0], 10.0)
    assert arm.inspector_can_shadow(toward, [-11.0, 0.0, 0.0], 3.0, [0.0, 0.0, 0.0], 10.0)


def _cpu_renderer(torch):
    renderer = arm.Renderer.__new__(arm.Renderer)
    renderer.torch, renderer.device, renderer.pcf_disk = torch, torch.device("cpu"), arm._vogel_disk(16)
    return renderer


def _ortho_shadow(torch, kernel_px):
    # light travels down -Z; a blocker over the half-plane x < 0 sits 0.5 above receivers at z = 0
    depth = torch.full((64, 64), float("inf"))
    depth[:, :32] = -0.5
    return {"kind": "ortho", "right": torch.tensor([1.0, 0, 0]), "up": torch.tensor([0, 1.0, 0]),
            "forward": torch.tensor([0, 0, -1.0]), "centre": torch.zeros(3), "radius": 1.0, "depth": depth,
            "px": 64, "texel_m": 2 / 64, "kernel_px": kernel_px}


def test_visibility_hard_and_soft_pcf_and_lit_outside_the_map():
    torch = pytest.importorskip("torch")
    renderer = _cpu_renderer(torch)
    points = torch.tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [-1.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    slope = torch.zeros(len(points))
    hard = renderer._visibility(_ortho_shadow(torch, 0.5), points, slope)
    assert hard[:4].tolist() == [0.0, 1.0, 1.0, 1.0]
    soft = renderer._visibility(_ortho_shadow(torch, 6.0), points, slope)
    assert soft[:4].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert 0.2 < float(soft[4]) < 0.8
    assert renderer._visibility(None, points, slope).tolist() == [1.0] * 5


def test_spot_incident_cone_and_inverse_square():
    torch = pytest.importorskip("torch")
    renderer = _cpu_renderer(torch)
    state = {"position": torch.zeros(3), "axis": torch.tensor([0.0, 0.0, -1.0]), "intensity": torch.full((3,), 100.0),
             "radius": 0.0, "cos_outer": math.cos(math.radians(22.0)), "cos_inner": math.cos(math.radians(22.0 * 0.7)),
             "focus": 0.0}

    def at(angle_deg, distance):
        angle = math.radians(angle_deg)
        return [distance * math.sin(angle), 0.0, -distance * math.cos(angle)]

    points = torch.tensor([at(0.0, 2.0), at(10.0, 4.0), at(18.0, 2.0), at(30.0, 2.0)])
    l_dir, irradiance, sin_half = renderer._incident({"type": "sphere"}, state, points)
    assert sin_half == 0.0
    assert torch.allclose(l_dir, -points / points.norm(dim=-1, keepdim=True))
    assert irradiance[:, 0].tolist() == pytest.approx([25.0, 6.25, irradiance[2, 0].item(), 0.0])
    assert 0.0 < irradiance[2, 0].item() < 25.0


def test_horizon_cosine_and_widened_specular_lobe():
    torch = pytest.importorskip("torch")
    renderer = _cpu_renderer(torch)
    n_dot_l = torch.tensor([0.5, 0.1, 0.0, -0.1, -0.2])
    assert renderer._horizon_cosine(n_dot_l, 0.1).tolist() == pytest.approx([0.5, 0.1, 0.025, 0.0, 0.0])
    assert renderer._horizon_cosine(n_dot_l, 0.0).tolist() == pytest.approx([0.5, 0.1, 0.0, 0.0, 0.0])

    n = torch.tensor([[0.0, 0.0, 1.0]])
    view = torch.nn.functional.normalize(torch.tensor([[0.3, 0.0, 1.0]]), dim=-1)
    light = torch.nn.functional.normalize(torch.tensor([-0.3, 0.0, 1.0]), dim=0)
    args = (n, view, light, (n * view).sum(-1), (n * light).sum(-1), torch.tensor([0.0025]), torch.full((1, 3), 0.9))
    sharp = renderer._specular(*args, 0.0)
    wide = renderer._specular(*args, math.sin(math.radians(5.0)))
    assert 0.0 < float(wide[0, 0]) < float(sharp[0, 0])
