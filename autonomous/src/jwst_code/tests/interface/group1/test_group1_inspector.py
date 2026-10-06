"""Published-profile adaptation and native USD authoring, without the workstation's large visual asset."""
from dataclasses import replace
import hashlib
import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from interface.group1 import group1_inspector as inspector


def test_owned_profile_has_stable_authority_and_applies_once():
    old = FreeFlyerConfig()
    new = inspector.inspector_mission(old)
    assert new.mass_kg == pytest.approx(162.0984769557653)
    assert (new.max_thrust_n, new.max_torque_nm) == (8.0, 6.0)
    assert new.max_thrust_n / new.mass_kg == pytest.approx(.049352714172)
    assert new.max_torque_nm / new.inertia_kgm2 == pytest.approx(6. / 70.6948394922)
    assert new.thruster_model is None
    assert inspector.inspector_mission(new) is new
    assert new.velocity_limit_mps == old.velocity_limit_mps
    assert new.angular_velocity_limit_radps == old.angular_velocity_limit_radps
    assert new.center_of_mass_body_m == pytest.approx((.048559820991595025, 0., 0.))
    with pytest.raises(ValueError, match="pinned"):
        inspector.inspector_mission(replace(new, mass_kg=56.5067))
    metadata = inspector.inspector_metadata(new)
    assert metadata['profile'] == inspector.ACTUATION_PROFILE
    assert metadata['thruster_count'] == 0 and metadata['published_thruster_count'] == 28
    assert not metadata['propellant_depletion_modeled']
    assert metadata['force_limit_n'] == new.max_thrust_n


def test_published_thrusters_remain_an_explicit_idempotent_reference_mode():
    new = inspector.inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    assert new.max_thrust_n == pytest.approx(.0125)
    assert new.max_torque_nm == pytest.approx(.02884170135295086)
    assert len(new.thruster_model['names']) == 28
    assert new.velocity_limit_mps < .03
    assert inspector.inspector_mission(new) is new
    assert inspector.inspector_metadata(new)['propellant_depletion_modeled']
    with pytest.raises(ValueError, match='matching actuation'):
        inspector.inspector_mission(new, use_published_thrusters=False)


def test_ideal_force_is_symmetric_in_world_axes_and_independent_of_attitude():
    import torch
    from autonomous.environment.inspection_environment import InspectionEnvironment

    mission = inspector.inspector_mission(FreeFlyerConfig())
    task = InspectionEnvironment(mission, num_envs=3)
    command = torch.cat((torch.eye(3), torch.zeros(3, 3)), dim=1)
    identity = torch.tensor([[0., 0., 0., 1.]]).expand(3, -1)
    rotated = torch.tensor([[0., 0., np.sqrt(.5), np.sqrt(.5)]], dtype=torch.float32).expand(3, -1)
    first, _ = task.prepare_action(command, identity)
    assert not first.any()
    force, _ = task.prepare_action(command, identity)
    turned_force, _ = task.prepare_action(command, rotated)
    torch.testing.assert_close(force, torch.eye(3) * mission.max_thrust_n)
    torch.testing.assert_close(turned_force, force)
    assert task.thrusters is None


def test_ideal_search_can_increase_authority_and_braking_tracks_selected_force():
    from autonomous.environment.definitions import ScriptedControllerConfig
    from autonomous.environment.parameter_settings import build_scripted_config
    from autonomous.environment.parameter_settings import control_space
    from interface.learning_requests import learning_base_config

    config = learning_base_config('jwst')
    space = control_space(config)
    mission = inspector.inspector_mission(FreeFlyerConfig())
    for name, lower, upper in (('max_thrust_n', 3., 12.), ('max_torque_nm', 1.5, 8.)):
        assert space[name]['low'] == space[name]['minimum'] == pytest.approx(lower)
        assert space[name]['high'] == space[name]['maximum'] == pytest.approx(upper)
        assert space[name]['step'] == pytest.approx(.05)
    base = build_scripted_config(mission, ScriptedControllerConfig(), None)
    reduced = replace(mission, max_thrust_n=mission.max_thrust_n / 2)
    slow = build_scripted_config(reduced, ScriptedControllerConfig(), None)
    delay_distance = mission.velocity_limit_mps * mission.braking_delay_s + .1
    assert mission.braking_delay_s == pytest.approx(.2)
    assert slow.braking_distance_m - delay_distance == pytest.approx(2 * (base.braking_distance_m - delay_distance))
    assert base.abort_speed_mps == .8 and base.orbit_speed_mps == .5


def test_native_mass_camera_and_collision_authoring(tmp_path, monkeypatch):
    """Use a small fixture visual to check USD APIs, principal axes, optics and repeated configuration."""
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdLux
    from pathlib import Path

    visual_path = tmp_path / "visual.usda"
    visual = Usd.Stage.CreateNew(str(visual_path))
    root = UsdGeom.Xform.Define(visual, "/World/VeritasH").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    cube = UsdGeom.Cube.Define(visual, "/World/VeritasH/Body")
    cube.CreateSizeAttr(1.)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    for lamp in inspector.PROFILE['lamps']:
        light = UsdLux.SphereLight.Define(visual, '/World/VeritasH/' + lamp['path']).GetPrim()
        UsdLux.ShapingAPI.Apply(light)
        light.CreateAttribute('photometric:power', Sdf.ValueTypeNames.Float).Set(999)
        light.GetAttribute('inputs:radius').Set(.01)
    visual.GetRootLayer().Save()
    spec = tmp_path / "inspector_spec.yaml"
    spec.write_text("fixture version")
    monkeypatch.setattr(inspector, "PROFILE", {
        **inspector.PROFILE, "asset_usd": str(visual_path), "source_spec": str(spec),
        "source_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
        "collision_box_body_m": {'size': [1, 1, 1], 'center': [0, 0, 0]},
    })
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(Path(inspector.__file__).with_name("group1_scene") / "inspector.usda")))
    layer.GetPrimAtPath("/Inspector/Visual").referenceList.explicitItems = [
        Sdf.Reference(str(visual_path), "/World/VeritasH")]
    stage = Usd.Stage.Open(layer)
    mission = inspector.inspector_mission(FreeFlyerConfig())
    inspector.configure_inspector(stage, "", mission)
    inspector.configure_inspector(stage, "", mission)
    body = stage.GetPrimAtPath("/Inspector")
    mass = UsdPhysics.MassAPI(body)
    assert mass.GetMassAttr().Get() == pytest.approx(mission.mass_kg)
    assert tuple(mass.GetCenterOfMassAttr().Get()) == pytest.approx(mission.center_of_mass_body_m)
    axes = np.asarray(Gf.Matrix3d(mass.GetPrincipalAxesAttr().Get())).T
    reconstructed = axes @ np.diag(mass.GetDiagonalInertiaAttr().Get()) @ axes.T
    np.testing.assert_allclose(reconstructed, inspector.INERTIA_BODY, atol=2e-6)
    assert body.GetAttribute("physxRigidBody:enableGyroscopicForces").Get()
    assert body.GetCustomDataByKey('group3_actuation') == 'ideal-wrench-v1'
    for lamp in inspector.PROFILE['lamps']:
        light = stage.GetPrimAtPath('/Inspector/Visual/' + lamp['path'])
        assert 'PhotometricAreaLightAPI' in light.GetMetadata('apiSchemas').GetAddedOrExplicitItems()
        assert light.GetAttribute('photometric:power').Get() == pytest.approx(lamp['inputs']['photometric:power'])
        assert UsdGeom.Imageable(light).ComputeVisibility() == 'inherited'
    assert not UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/Inspector/Visual")).GetRigidBodyEnabledAttr().Get()
    assert not UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/Inspector/Visual/Body")).GetCollisionEnabledAttr().Get()
    collision = UsdGeom.Xformable(stage.GetPrimAtPath("/Inspector/Collision"))
    scale = next(op.Get() for op in collision.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale)
    assert tuple(scale) == pytest.approx((1, 1, 1))
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/Inspector/InspectionCamera"))
    transform, reset = UsdGeom.XformCache().ComputeRelativeTransform(camera.GetPrim(), body)
    assert not reset
    assert tuple(transform.TransformDir(Gf.Vec3d(0, 0, -1))) == pytest.approx((-1, 0, 0))
    assert tuple(transform.TransformDir(Gf.Vec3d(0, 1, 0))) == pytest.approx((0, 0, 1))
    assert tuple(transform.ExtractTranslation()) == pytest.approx((-.27449999547, -.311999991536, .024999999849))
    assert camera.GetFocalLengthAttr().Get() == pytest.approx(.16)
    assert 2464 * camera.GetFocalLengthAttr().Get() / camera.GetHorizontalApertureAttr().Get() == pytest.approx(4637.68116)
    assert 2056 * camera.GetFocalLengthAttr().Get() / camera.GetVerticalApertureAttr().Get() == pytest.approx(4637.68116)
    inspector.PROFILE['collision_box_body_m']['size'][0] = 2
    with pytest.raises(ValueError, match='collision box'):
        inspector.configure_inspector(stage, '', mission)
    spec.write_text("changed source")
    with pytest.raises(RuntimeError, match="specification changed"):
        inspector.configure_inspector(stage, "", mission)
