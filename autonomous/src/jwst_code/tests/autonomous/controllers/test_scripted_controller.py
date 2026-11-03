"""Tests corresponding to autonomous/controllers/test_scripted_controller.py."""

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.definitions import ScriptedControllerConfig
from autonomous.environment.definitions import build_observation
import math
import pytest


torch = pytest.importorskip("torch")


def test_published_tensor_uses_euler_equation_and_camera_roll(monkeypatch):
    """Recover commanded acceleration via Euler's equation at a rotated, spinning, unsaturated state."""
    from interface.group1.group1_inspector import inspector_mission
    from autonomous.environment.flight_math import rotate_vectors_xyzw

    simple = FreeFlyerConfig()
    published = inspector_mission(simple)
    new = ScriptedFlightController(published)
    quat = (.01, -.02, .015, math.sqrt(1 - .01**2 - .02**2 - .015**2))
    omega = (.00005, -.00006, .00004)
    desired = torch.tensor([[.0001, -.0001, .0001]], dtype=torch.float64)
    monkeypatch.setattr(new, '_compute_target_angular_velocity', lambda *args: desired)
    obs = _observation(quaternion=quat, angular_velocity=omega, cfg=published)
    torque = new._compute_torque_command(obs) * published.max_torque_nm
    q = torch.tensor([quat], dtype=torch.float64)
    inv = q.clone(); inv[:, :3] *= -1
    w = rotate_vectors_xyzw(inv, torch.tensor([omega], dtype=torch.float64))
    inertia = torch.tensor(published.inertia_tensor_body_kgm2, dtype=torch.float64)
    torque_body = rotate_vectors_xyzw(inv, torque)
    accel_body = torch.linalg.solve(inertia, (torque_body - torch.linalg.cross(w, w @ inertia.T)).T).T
    reference = new.policy_cfg.angular_velocity_gain_per_s * (desired - torch.tensor([omega]))
    torch.testing.assert_close(rotate_vectors_xyzw(q, accel_body), reference)
    assert torque.abs().max() <= published.max_torque_nm
    # Identity already points along -X with +Z up; the new mount must not introduce a 90-degree roll.
    identity = torch.tensor([[0., 0., 0., 1.]], dtype=torch.float64)
    target = new._compute_target_body_quaternion(_observation(), identity, torch.tensor([[-1., 0., 0.]]))
    torch.testing.assert_close(target.abs(), identity)


def _observation(
    *,
    position=(26.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    quaternion=(0.0, 0.0, 0.0, 1.0),
    abort_requested=False,
    angular_velocity=(0.0, 0.0, 0.0),
    cfg=None,
):
    return build_observation(
        position_m=torch.tensor((position,), dtype=torch.float64),
        quaternion_xyzw=torch.tensor((quaternion,), dtype=torch.float64),
        linear_velocity_mps=torch.tensor((velocity,), dtype=torch.float64),
        angular_velocity_radps=torch.tensor((angular_velocity,), dtype=torch.float64),
        coverage_fraction=torch.zeros(1, dtype=torch.float64),
        abort_requested=torch.tensor((abort_requested,), dtype=torch.bool),
        cfg=cfg or FreeFlyerConfig(),
    )

def test_scripted_controller_approaches_and_aborts_in_opposite_directions():
    controller = ScriptedFlightController()

    approach_action = controller.act(_observation())
    abort_action = controller.act(_observation(abort_requested=True))

    assert approach_action.shape == (1, 6)
    assert approach_action[0, 0] < 0.0
    assert abort_action[0, 0] > 0.0
    assert torch.max(torch.abs(abort_action)) <= 1.0

@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_scalar_speed_limits_preserve_state_precision(dtype):
    """Tensor support must not round Python speed limits to float32 for float64 callers."""
    cfg = FreeFlyerConfig(velocity_limit_mps=2.)
    controller = ScriptedFlightController(cfg)
    radial = torch.tensor([[1., 0., 0.], [1., 0., 0.]], dtype=dtype)
    ranges = torch.tensor([cfg.standoff_m + 10., cfg.keepout_m - 1.], dtype=dtype)
    inactive = torch.zeros(2, dtype=torch.bool)
    actual = controller._compute_target_velocity(radial, ranges, ranges - cfg.standoff_m, inactive, inactive)
    expected = torch.tensor([[-.6, 0., 0.], [.8, 0., 0.]], dtype=dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hover_requires_a_saved_target_and_preserves_keepout_escape():
    """A missing anchor is an error; even a valid anchor cannot override actual keep-out escape."""
    controller = ScriptedFlightController()
    phase = torch.tensor([int(MissionPhase.HOVER)])
    with pytest.raises(ValueError, match="hover_position_m"):
        controller.act(_observation(), flight_phase=phase)

    inside = _observation(position=(19., 0., 0.))
    action = controller.act(inside, flight_phase=phase, hover_position_m=torch.tensor([18., 0., 0.]))
    assert action[0, 0] > 0
    assert action.abs().max() <= 1


def test_scripted_controller_stabilizes_attitude():
    controller = ScriptedFlightController()
    observation = _observation(
        quaternion=(0.3, 0.0, 0.0, math.sqrt(0.91))
    )

    action = controller.act(observation)

    assert action[0, 3] < 0.0
    torch.testing.assert_close(action[0, 4:], torch.zeros(2, dtype=action.dtype))

def test_scripted_controller_brakes_smoothly_before_standoff():
    cfg = FreeFlyerConfig(max_thrust_n=6.0)
    controller = ScriptedFlightController(cfg)
    radial = torch.tensor(((1.0, 0.0, 0.0),), dtype=torch.float64)
    no_abort = torch.tensor((False,))
    no_inspect = torch.tensor((False,))

    far = controller._compute_target_velocity(
        radial,
        torch.tensor((cfg.standoff_m + 6.0,)),
        torch.tensor((6.0,)),
        no_abort,
        no_inspect,
    )
    braking = controller._compute_target_velocity(
        radial,
        torch.tensor((cfg.standoff_m + 2.5,)),
        torch.tensor((2.5,)),
        no_abort,
        no_inspect,
    )

    torch.testing.assert_close(
        far[0], torch.tensor((-0.6, 0.0, 0.0), dtype=far.dtype)
    )
    torch.testing.assert_close(
        braking[0], torch.tensor((-0.3, 0.0, 0.0), dtype=braking.dtype)
    )

def test_dashboard_braking_and_full_selected_velocity_cap_reach_controller():
    from interface.run_config import validate_config, mission_config
    from autonomous.environment.definitions import ScriptedControllerConfig
    config=validate_config({'scene':'simple','mission':{'max_thrust_n':1,'velocity_limit_mps':.5},
                            'scripted':{'approach_speed_mps':.5,'orbit_speed_mps':.5}})
    mission=mission_config(FreeFlyerConfig(),config)
    controller=ScriptedFlightController(mission,ScriptedControllerConfig(**config['scripted']))
    radial=torch.tensor(((1.,0.,0.),),dtype=torch.float64)
    error=torch.tensor((.4,),dtype=torch.float64)
    off=torch.tensor((False,))
    velocity=controller._compute_target_velocity(radial,mission.standoff_m+error,error,off,off)
    # 1.6 m configured ramp: 0.4 / 1.6 * 0.5 m/s = 0.125 m/s inward.
    torch.testing.assert_close(velocity,torch.tensor(((-.125,0.,0.),),dtype=torch.float64))
    inspect=controller._compute_target_velocity(radial,torch.tensor((mission.standoff_m,)),
        torch.zeros(1),off,~off,torch.tensor(((0.,0.,1.),),dtype=torch.float64))
    # Combined inspection request uses the full selected cap, not 0.9 * 0.5.
    assert torch.linalg.norm(inspect).item()==pytest.approx(.5)

def test_scripted_inspection_follows_a_3d_navigation_goal():
    cfg = FreeFlyerConfig()
    controller = ScriptedFlightController(cfg)
    radial = torch.tensor(((1.0, 0.0, 0.0),), dtype=torch.float64)

    desired = controller._compute_target_velocity(
        radial,
        torch.tensor((cfg.standoff_m,)),
        torch.tensor((0.0,)),
        torch.tensor((False,)),
        torch.tensor((True,)),
        torch.tensor(((0.0, 0.0, 1.0),)),
    )

    torch.testing.assert_close(
        desired[0], torch.tensor((0.0, 0.0, 0.5), dtype=desired.dtype)
    )

@pytest.mark.parametrize("error_m", (-4.0, -1.0, 0.0, 1.0, 4.0))
@pytest.mark.parametrize("speed_fraction", (0.9, 1.0))
def test_inspection_radial_recovery_shares_total_speed_limit(error_m, speed_fraction):
    mission = FreeFlyerConfig(keepout_m=10.0, velocity_limit_mps=0.8)
    controller = ScriptedFlightController(
        mission, ScriptedControllerConfig(safety_speed_fraction=speed_fraction)
    )
    radial = torch.tensor(((1.0, 0.0, 0.0),), dtype=torch.float64)
    error = torch.tensor((error_m,), dtype=torch.float64)
    off = torch.tensor((False,))

    desired = controller._compute_target_velocity(
        radial, mission.standoff_m + error, error, off, ~off,
        torch.tensor(((0.0, 0.0, 1.0),), dtype=torch.float64),
    )[0]

    # The return-to-orbit component can exceed 0.20 m/s in either direction.
    if abs(error_m) >= 1.0:
        assert abs(desired[0].item()) > 0.20
        assert desired[0].item() * error_m < 0.0
    else:
        assert desired[0].item() == 0.0
    # Clipping the complete vector preserves its radial/tangential balance.
    assert desired[0].item() / desired[2].item() == pytest.approx(
        -controller.policy_cfg.radial_gain_per_s * error_m / controller.policy_cfg.orbit_speed_mps
    )
    assert torch.linalg.norm(desired).item() <= mission.velocity_limit_mps + 1e-12
    if abs(error_m) == 4.0:
        assert torch.linalg.norm(desired).item() == pytest.approx(0.8 * speed_fraction)

def test_inspection_emergency_escape_still_overrides_tangential_motion():
    mission = FreeFlyerConfig()
    controller = ScriptedFlightController(mission)
    radial = torch.tensor(((1.0, 0.0, 0.0),), dtype=torch.float64)
    error = torch.tensor((-1.0,), dtype=torch.float64)
    off = torch.tensor((False,))
    desired = controller._compute_target_velocity(
        radial, mission.standoff_m + error, error, off, ~off,
        torch.tensor(((0.0, 0.0, 1.0),), dtype=torch.float64),
    )[0]
    assert desired[0] > 0.0
    torch.testing.assert_close(desired[1:], torch.zeros(2, dtype=desired.dtype))

def test_inspection_brakes_existing_inward_velocity_when_outside_standoff():
    mission = FreeFlyerConfig()
    controller = ScriptedFlightController(mission)
    action = controller.act(
        _observation(
            position=(mission.standoff_m + 1.0, 0.0, 0.0),
            velocity=(-0.6, 0.0, 0.0), cfg=mission,
        ),
        navigation_goal=torch.tensor(((0.0, 0.0, 1.0),), dtype=torch.float64),
        inspection_enabled=True,
    )
    assert action[0, 0] > 0.0
    assert torch.max(torch.abs(action)) <= 1.0

def test_public_controller_uses_environment_owned_inspection_state():
    controller = ScriptedFlightController()

    action = controller.act(
        _observation(position=(25.0, 0.0, 0.0)),
        navigation_goal=torch.tensor(((0.0, 0.0, 1.0),), dtype=torch.float64),
        inspection_enabled=True,
    )

    assert action[0, 2] > 0.0
    assert not hasattr(controller, "_hold_steps")

def test_total_law_accepts_and_ignores_viewpoint_guidance_keys():
    """The environment always emits the guidance keys; only the guided teacher and BC read them."""
    inputs = dict(navigation_goal=torch.tensor(((0.0, 0.0, 1.0),), dtype=torch.float64),
                  pointing_direction=torch.tensor(((-1.0, 0.2, 0.1),), dtype=torch.float64), inspection_enabled=True)
    guidance = dict(region_mode=torch.tensor((True,)), target_attitude_valid=torch.tensor((True,)),
                    target_attitude=torch.tensor(((0.0, 1.0, 0.0, 0.0),), dtype=torch.float64))
    observation = _observation(position=(25.0, 1.0, 0.0), quaternion=(0.1, 0.0, 0.0, math.sqrt(0.99)))
    expected = ScriptedFlightController().act(observation, **inputs)
    torch.testing.assert_close(ScriptedFlightController().act(observation, **inputs, **guidance), expected,
                               rtol=0, atol=0)

def test_inspection_state_shape_must_match_environment_batch():
    controller = ScriptedFlightController()

    with pytest.raises(ValueError, match="scalar or have shape"):
        controller.act(
            _observation(),
            inspection_enabled=torch.tensor((True, False)),
        )

def test_camera_pointing_keeps_aligned_body_stable_without_mutating_state():
    controller = ScriptedFlightController()
    observation = _observation()
    original = observation.clone()

    action = controller.act(
        observation,
        pointing_direction=torch.tensor(((-1.0, 0.0, 0.0),)),
    )

    torch.testing.assert_close(action[0, 3:], torch.zeros(3, dtype=action.dtype))
    torch.testing.assert_close(observation, original)

def test_camera_pointing_commands_torque_toward_visual_target():
    controller = ScriptedFlightController()
    diagonal = 1.0 / math.sqrt(2.0)

    action = controller.act(
        _observation(),
        pointing_direction=torch.tensor(((-diagonal, -diagonal, 0.0),)),
    )

    torch.testing.assert_close(action[0, 3:5], torch.zeros(2, dtype=action.dtype))
    assert action[0, 5] > 0.0

def test_minimum_roll_up_direction_stays_continuous_near_a_pole():
    controller = ScriptedFlightController()
    observation = _observation()
    directions = torch.tensor(
        ((-0.10, 0.995, 0.0), (0.10, 0.995, 0.0)),
        dtype=observation.dtype,
    )
    directions /= torch.linalg.norm(directions, dim=1, keepdim=True)

    controller.act(observation, pointing_direction=directions[0])
    first_up = controller._camera_up.clone()[0]
    controller.act(observation, pointing_direction=directions[1])
    second_up = controller._camera_up.clone()[0]

    torch.testing.assert_close(
        torch.dot(first_up, directions[0]), first_up.new_tensor(0.0)
    )
    torch.testing.assert_close(
        torch.dot(second_up, directions[1]), second_up.new_tensor(0.0)
    )
    assert torch.dot(first_up, second_up) > 0.9

def test_turn_request_caps_vector_norm_and_tapers_before_alignment():
    mission=FreeFlyerConfig()
    controller=ScriptedFlightController(mission)
    angles=torch.tensor(((math.pi,), (mission.angular_braking_angle_rad/4,), (0.,)),dtype=torch.float64)
    axis=torch.tensor(((1.,2.,3.),),dtype=torch.float64)/math.sqrt(14)
    error=2*torch.sin(angles/2)*axis
    # High alignment demand ensures the braking envelope, not the gain, binds.
    controller.policy_cfg.attitude_gain_per_s2=4
    request=controller._compute_target_angular_velocity(error,angles)
    torch.testing.assert_close(torch.linalg.norm(request,dim=1),
        torch.tensor((.25,.125,0.),dtype=torch.float64))
    assert torch.isfinite(request).all()
    torch.testing.assert_close(request[0]/torch.linalg.norm(request[0]),axis[0])

def test_unlimited_turn_matches_original_quaternion_pd_and_sign():
    mission=FreeFlyerConfig()
    gains=ScriptedControllerConfig(attitude_gain_per_s2=.3,angular_velocity_gain_per_s=2.4)
    theta=math.radians(8)
    q=(0.,0.,math.sin(theta/2),math.cos(theta/2))
    for quaternion in (q,tuple(-x for x in q)):
        obs=_observation(quaternion=quaternion,angular_velocity=(0.,0.,.02),cfg=mission)
        original=obs.clone()
        action=ScriptedFlightController(mission,gains).act(obs)
        expected=mission.inertia_kgm2*(-gains.attitude_gain_per_s2*2*math.sin(theta/2)-2.4*.02)/mission.max_torque_nm
        assert action[0,5].item()==pytest.approx(max(-1,expected))
        torch.testing.assert_close(obs,original)

@pytest.mark.parametrize('actual,sign',[(15,0),(18,-1)])
def test_large_turn_stops_accelerating_at_limit_and_brakes_above_it(actual,sign):
    mission=FreeFlyerConfig(angular_velocity_limit_radps=math.radians(15))
    q=(0.,0.,-math.sin(math.pi/4),math.cos(math.pi/4))
    action=ScriptedFlightController(mission).act(_observation(
        quaternion=q,angular_velocity=(0.,0.,math.radians(actual)),cfg=mission))
    if sign==0:assert action[0,5].item()==pytest.approx(0,abs=1e-12)
    else:assert action[0,5]<0

def test_selected_angular_limit_changes_real_controller_action():
    q=(0.,0.,-math.sin(math.pi/4),math.cos(math.pi/4))
    actions=[]
    for limit in (5,15):
        mission=FreeFlyerConfig(angular_velocity_limit_radps=math.radians(limit))
        actions.append(ScriptedFlightController(mission).act(_observation(
            quaternion=q,angular_velocity=(0.,0.,math.radians(10)),cfg=mission))[0,5].item())
    assert actions[0]<0<actions[1]

def test_near_target_brakes_even_below_selected_speed_limit():
    mission=FreeFlyerConfig()
    theta=math.radians(1)
    action=ScriptedFlightController(mission).act(_observation(
        quaternion=(0.,0.,-math.sin(theta/2),math.cos(theta/2)),
        angular_velocity=(0.,0.,math.radians(10)),cfg=mission))
    assert action[0,5]<0

def test_both_attitude_gains_still_change_unsaturated_actions():
    mission=FreeFlyerConfig()
    q=(0.,0.,math.sin(math.radians(1)/2),math.cos(math.radians(1)/2))
    turn=[]
    for kp in (.3,1.5):
        ctl=ScriptedFlightController(mission,ScriptedControllerConfig(attitude_gain_per_s2=kp))
        turn.append(abs(ctl.act(_observation(quaternion=q,cfg=mission))[0,5].item()))
    assert turn[1]>turn[0]>0
    brake=[]
    for kd in (.6,1.2):
        ctl=ScriptedFlightController(mission,ScriptedControllerConfig(angular_velocity_gain_per_s=kd))
        brake.append(abs(ctl.act(_observation(angular_velocity=(0.,0.,.01),cfg=mission))[0,5].item()))
    assert brake[1]>brake[0]>0

def test_cpu_camera_follows_slowly_moving_direction_with_small_error():
    """A 0.02 rad/s moving sightline must retain the original near-target response."""
    mission=FreeFlyerConfig()
    controller=ScriptedFlightController(mission)
    angle=omega=pending=0.
    for step in range(600):
        target=.02*step*mission.dt_s
        pointing=torch.tensor(((-math.cos(target),-math.sin(target),0.),),dtype=torch.float64)
        action=controller.act(_observation(
            quaternion=(0.,0.,math.sin(angle/2),math.cos(angle/2)),
            angular_velocity=(0.,0.,omega),cfg=mission),pointing_direction=pointing)
        acceleration=pending/mission.inertia_kgm2
        angle+=omega*mission.dt_s+.5*acceleration*mission.dt_s**2
        omega+=acceleration*mission.dt_s
        pending=action[0,5].item()*mission.max_torque_nm
    assert abs(math.degrees(angle-.02*600*mission.dt_s))<mission.camera_alignment_tolerance_deg
    assert omega==pytest.approx(.02,abs=1e-4)

@pytest.mark.parametrize('torque',[.05,.075,.1])
@pytest.mark.parametrize('limit',[5,15,20])
def test_cpu_single_axis_turn_with_one_step_delay_settles(torque,limit):
    """Actual Torch controller, analytical one-axis plant; not an Isaac gate."""
    mission=FreeFlyerConfig(max_torque_nm=torque,angular_velocity_limit_radps=math.radians(limit))
    controller=ScriptedFlightController(mission)
    angle,omega,pending,peak=math.pi/2,0.,0.,0.
    for _ in range(600):
        action=controller.act(_observation(
            quaternion=(0.,0.,math.sin(angle/2),math.cos(angle/2)),
            angular_velocity=(0.,0.,omega),cfg=mission))
        command=action[0,5].item()*torque
        assert abs(command)<=torque+1e-12
        acceleration=pending/mission.inertia_kgm2
        angle+=omega*mission.dt_s+.5*acceleration*mission.dt_s**2
        omega+=acceleration*mission.dt_s
        pending=command
        peak=max(peak,abs(omega))
    assert peak<=mission.angular_velocity_limit_radps*1.01
    assert abs(math.degrees(angle))<.5
    assert abs(math.degrees(omega))<.1
