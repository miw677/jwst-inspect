import numpy as np
import pytest

from autonomous.mission.definitions import FreeFlyerConfig, build_observation
from interface_group1.group1_adapter import (
    Group1SceneSpec,
    mission_config_from_group1,
)


def _published_scene() -> Group1SceneSpec:
    return Group1SceneSpec(
        source_usd="/data/shared/assets/jwst_inspect_scene_v1.usd",
        mounted_world_prim="/World/envs/env_0",
        mission_origin_m=(0.0, 0.0, 0.0),
        keepout_m=19.690356658139162,
        standoff_m=27.39527882871536,
        outer_range_m=41.092918243073036,
        mirror_survey_m=23.114766511728583,
        sunshield_survey_m=23.114766511728583,
    )


def test_group1_distances_update_mission_without_stealing_policy_rules():
    base = FreeFlyerConfig()
    scene = _published_scene()
    configured = mission_config_from_group1(base, scene)

    assert configured.keepout_m == pytest.approx(19.690356658139162)
    assert configured.standoff_m == pytest.approx(27.39527882871536)
    assert configured.max_range_m == pytest.approx(41.092918243073036)
    assert configured.corridor_half_angle_deg == base.corridor_half_angle_deg
    assert configured.velocity_limit_mps == base.velocity_limit_mps
    assert configured.abort_clearance_m == base.abort_clearance_m
    assert configured.approach_start_min_m == base.approach_start_min_m
    assert configured.approach_start_max_m == base.approach_start_max_m
    assert scene.visual_target_center_m != scene.mission_origin_m


def test_scripted_controller_uses_group1_standoff_and_normalization():
    torch = pytest.importorskip("torch")
    from autonomous.controllers.scripted_controller import ScriptedFlightController

    cfg = mission_config_from_group1(FreeFlyerConfig(), _published_scene())
    position = np.asarray(((cfg.standoff_m + 5.0, 0.0, 0.0),))
    observation = build_observation(
        position_m=position,
        quaternion_xyzw=np.asarray(((0.0, 0.0, 0.0, 1.0),)),
        linear_velocity_mps=np.zeros((1, 3)),
        angular_velocity_radps=np.zeros((1, 3)),
        coverage_fraction=np.zeros(1),
        abort_requested=np.zeros(1, dtype=bool),
        cfg=cfg,
    )

    action = ScriptedFlightController(cfg).act(torch.as_tensor(observation))

    assert action.shape == (1, 6)
    assert action[0, 0] < 0.0
    assert torch.max(torch.abs(action)) <= 1.0


def test_group1_scene_rejects_invalid_zone_order():
    with pytest.raises(ValueError, match="keepout < standoff < outer range"):
        Group1SceneSpec(
            source_usd="bad.usd",
            mounted_world_prim="/World",
            mission_origin_m=(0.0, 0.0, 0.0),
            keepout_m=30.0,
            standoff_m=20.0,
            outer_range_m=40.0,
            mirror_survey_m=35.0,
            sunshield_survey_m=35.0,
        )
