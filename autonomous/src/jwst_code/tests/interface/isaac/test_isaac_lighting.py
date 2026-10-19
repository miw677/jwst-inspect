"""Check session lighting isolation and restoration against a small USD protocol double."""
import sys
from types import SimpleNamespace

import pytest

from interface.isaac.isaac_lighting import InspectionLighting
from interface.flight_control import FILL_LIGHT_PARAMETERS


DEFAULT_FILLS = {
    "positive_x": 1.75, "negative_x": 1.0, "positive_y": 2.0,
    "negative_y": 1.75, "positive_z": 1.75, "negative_z": 2.0,
}


class Attribute:
    def __init__(self, value): self.value = value
    def Get(self): return self.value
    def Set(self, value): self.value = value
    def HasAuthoredValueOpinion(self): return self.value is not None


class Prim:
    def __init__(self, path, intensity, parent=None, visible="inherited"):
        self.path, self.parent = path, parent
        self.intensity, self.visibility = Attribute(intensity), Attribute(visible)
    def GetPath(self): return self.path
    def GetName(self): return self.path.rsplit("/", 1)[-1]
    def GetParent(self): return self.parent
    def HasAPI(self, api): return self.intensity.Get() is not None
    def GetAttribute(self, name): return getattr(self, 'power', None) if name == 'photometric:power' else None


class Imageable:
    def __init__(self, prim): self.prim = prim
    def GetVisibilityAttr(self): return self.prim.visibility
    def ComputeVisibility(self):
        prim = self.prim
        while prim:
            if prim.visibility.Get() == "invisible": return "invisible"
            prim = prim.parent
        return "inherited"
    def MakeVisible(self):
        prim = self.prim
        while prim:
            prim.visibility.Set("inherited")
            prim = prim.parent


def test_mounted_lamps_and_six_fills_do_not_change_sun_or_stars(monkeypatch):
    api = lambda prim: SimpleNamespace(GetIntensityAttr=lambda: prim.intensity)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Imageable),
                                                          UsdLux=SimpleNamespace(LightAPI=api)))
    parent = Prim("/Inspector/Lights", None, visible="invisible")
    lamp = Prim("/Inspector/Lights/Headlight", 200, parent)
    fills = [Prim("/World/InspectionFill" + "".join(part.title() for part in direction.split("_")), 5000)
             for direction in FILL_LIGHT_PARAMETERS.values()]
    sun, stars = Prim("/World/Sun", 66050), Prim("/World/StarDome", 2000)
    lights = InspectionLighting(SimpleNamespace(Traverse=lambda: [parent, lamp, *fills, sun, stars]), "/Inspector")
    assert lights.status()["lamp"]["brightness"] == 0
    lights.apply("lighting", {"lamp_brightness": 2, "fill_brightness": 0})
    assert lamp.intensity.Get() == 400 and Imageable(lamp).ComputeVisibility() == "inherited"
    assert all(prim.intensity.Get() == 0 for prim in fills)
    assert sun.intensity.Get() == 66050 and stars.intensity.Get() == 2000
    with pytest.raises(ValueError):
        lights.apply("lighting", {"lamp_brightness": 1, "fill_brightness": float("nan")})
    assert lamp.intensity.Get() == 400  # Validate all fields before changing either group.
    lights.apply("reset_lighting", {})
    assert lamp.intensity.Get() == 200 and parent.visibility.Get() == "invisible"
    assert [prim.intensity.Get() for prim in fills] == [5000 * value for value in DEFAULT_FILLS.values()]
    assert lights.status()["fill"]["brightness"] == pytest.approx(sum(DEFAULT_FILLS.values()) / 6)


@pytest.mark.parametrize("parameter,direction", FILL_LIGHT_PARAMETERS.items())
def test_directional_fill_override_then_uniform_setting_and_reset(monkeypatch, parameter, direction):
    api = lambda prim: SimpleNamespace(GetIntensityAttr=lambda: prim.intensity)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Imageable),
                                                          UsdLux=SimpleNamespace(LightAPI=api)))
    fills = {name: Prim("/World/InspectionFill" + "".join(part.title() for part in name.split("_")), 30000)
             for name in FILL_LIGHT_PARAMETERS.values()}
    lamp, sun = Prim("/Inspector/Headlight", 200), Prim("/World/Sun", 66050)
    lights = InspectionLighting(SimpleNamespace(Traverse=lambda: [*fills.values(), lamp, sun]), "/Inspector")
    assert lights.status()["fill"]["individual_defaults"] == DEFAULT_FILLS
    lights.apply("lighting", {parameter: 0.25})
    assert {name: prim.intensity.Get() for name, prim in fills.items()} == {
        name: 7500 if name == direction else 30000 * DEFAULT_FILLS[name] for name in fills}
    state = lights.status()["fill"]
    assert state["mixed"] and state["individual"][direction] == .25
    assert state["brightness"] == pytest.approx((sum(DEFAULT_FILLS.values()) - DEFAULT_FILLS[direction] + .25) / 6)
    # Flag order cannot change precedence: a per-direction value overrides the common baseline.
    lights.apply("lighting", {parameter: .5, "fill_brightness": 1.5})
    assert all(prim.intensity.Get() == (15000 if name == direction else 45000) for name, prim in fills.items())
    lights.apply("lighting", {"fill_brightness": 0})
    assert all(prim.intensity.Get() == 0 for prim in fills.values())
    assert not lights.status()["fill"]["mixed"]
    lights.apply("reset_lighting", {})
    assert {name: prim.intensity.Get() for name, prim in fills.items()} == {
        name: 30000 * factor for name, factor in DEFAULT_FILLS.items()}
    assert lights.status()["fill"]["mixed"] and lights.status()["fill"]["individual"] == DEFAULT_FILLS
    assert lamp.intensity.Get() == 200 and sun.intensity.Get() == 66050


def test_missing_direction_rejects_the_whole_lighting_request(monkeypatch):
    api = lambda prim: SimpleNamespace(GetIntensityAttr=lambda: prim.intensity)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Imageable),
                                                          UsdLux=SimpleNamespace(LightAPI=api)))
    fill = Prim("/World/InspectionFillPositiveX", 30000)
    lights = InspectionLighting(SimpleNamespace(Traverse=lambda: [fill]), "/Inspector")
    with pytest.raises(ValueError, match="No adjustable"):
        lights.apply("lighting", {"fill_brightness": 0, "fill_negative_x_brightness": 1.5})
    assert fill.intensity.Get() == 52500


def test_fill_startup_reset_and_recreated_session_use_directional_reference(monkeypatch):
    api = lambda prim: SimpleNamespace(GetIntensityAttr=lambda: prim.intensity)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Imageable),
                                                          UsdLux=SimpleNamespace(LightAPI=api)))
    fill = Prim("/World/InspectionFillPositiveX", 30000)
    stage = SimpleNamespace(Traverse=lambda: [fill])
    for _ in range(2):
        lights = InspectionLighting(stage, "/Inspector")
        assert fill.intensity.Get() == 52500
        assert lights.status()["fill"]["default"] == 1.75
        assert lights.status()["fill"]["individual"] == {"positive_x": 1.75}
        lights.apply("lighting", {"fill_positive_x_brightness": .5})
        assert fill.intensity.Get() == 15000
        lights.apply("reset_lighting", {})
        assert fill.intensity.Get() == 52500
        lights.close()
        assert fill.intensity.Get() == 30000


def test_photometric_inspector_lamp_scales_lumens_once_and_resets(monkeypatch):
    api = lambda prim: SimpleNamespace(GetIntensityAttr=lambda: prim.intensity)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(UsdGeom=SimpleNamespace(Imageable=Imageable),
                                                          UsdLux=SimpleNamespace(LightAPI=api)))
    lamp = Prim('/Inspector/PhotometricLamp', 1)
    lamp.power = Attribute(21987.84765625)
    lights = InspectionLighting(SimpleNamespace(Traverse=lambda: [lamp]), '/Inspector')
    lights.apply('lighting', {'lamp_brightness': .5})
    assert lamp.power.Get() == pytest.approx(10993.923828125)
    assert lamp.intensity.Get() == 1
    lights.apply('lighting', {'lamp_brightness': 0})
    assert lamp.power.Get() == 0
    lights.apply('reset_lighting', {})
    assert lamp.power.Get() == 21987.84765625


def test_lamp_follows_true_pose_and_restores_its_mount_without_moving_the_body():
    """Fabric can leave authored body USD static; renderer lights must still follow the measured pose."""
    import math
    pxr = pytest.importorskip('pxr.Usd')
    from pxr import Gf, UsdGeom, UsdLux

    stage = pxr.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, '/Inspector')
    body.AddTranslateOp().Set(Gf.Vec3d(37.5, 0, 0))
    lamp = UsdLux.SphereLight.Define(stage, '/Inspector/Lamp')
    lamp.CreateIntensityAttr(10)
    lamp.AddTranslateOp().Set(Gf.Vec3d(-.1, 0, 0))
    lamp.AddRotateYOp().Set(90)
    lighting = InspectionLighting(stage, '/Inspector')
    for _ in range(2):
        lighting.bind_pose()
        lighting.bind_pose()  # Rebinding cannot double-compose world and local transforms.
        lighting.sync_pose([0, 12, 0, 0, 0, math.sqrt(.5), math.sqrt(.5)])
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(lamp.GetPrim())
        assert tuple(matrix.ExtractTranslation()) == pytest.approx((0, 11.9, 0))
        assert tuple(matrix.TransformDir(Gf.Vec3d(0, 0, -1))) == pytest.approx((0, -1, 0))
        assert tuple(body.GetLocalTransformation().ExtractTranslation()) == (37.5, 0, 0)
        lighting.close()
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(lamp.GetPrim())
        assert tuple(matrix.ExtractTranslation()) == pytest.approx((37.4, 0, 0))
