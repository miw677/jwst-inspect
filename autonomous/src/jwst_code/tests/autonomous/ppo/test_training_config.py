"""CPU validation of the PPO request/recipe; no claims about native training quality."""
from copy import deepcopy

import pytest

from autonomous.ppo.training_config import build_runner_config, normalize_request
from interface.run_config import defaults


def test_training_reuses_current_physics_without_mutating_flight_settings():
    flight = defaults()
    original = deepcopy(flight)
    request = normalize_request({"run_config": flight}, environ={})
    assert flight == original
    assert request["run_config"]["mission"] == flight["mission"]
    assert not request["run_config"]["stream"]
    assert not request["run_config"]["capture"]["enabled"]
    assert request["run_config"]["controller"] == "scripted"
    assert request["iterations"] == 400


def test_explicit_request_overrides_christian_environment_names():
    result = normalize_request({"iterations": 3}, environ={"PPO_ITERATIONS": "900", "PPO_EPOCHS": "7",
                                                          "PPO_HIDDEN_DIMS": "64,32", "SEED": "9"})
    assert result["iterations"] == 3 and result["epochs"] == 7
    assert result["hidden_dims"] == [64, 32] and result["run_config"]["seed"] == 9
    recipe = build_runner_config(result)
    assert recipe["algorithm"]["num_learning_epochs"] == 7
    assert recipe["actor"]["hidden_dims"] == [64, 32]
    recipe["actor"]["hidden_dims"][0] = 1
    assert recipe["critic"]["hidden_dims"] == [64, 32] and result["hidden_dims"] == [64, 32]


@pytest.mark.parametrize("settings", [
    {"iterations": 0}, {"num_envs": True}, {"steps_per_env": 2}, {"learning_rate": float("nan")},
    {"hidden_dims": []}, {"device": "cpu"}, {"gamma": 2}, {"clip": 1}, {"unknown": 1}, {"run_config": []},
])
def test_invalid_training_load_fails_before_kit(settings):
    with pytest.raises(ValueError):
        normalize_request(settings, environ={})


def test_solar_gravity_is_not_silently_discarded():
    config = defaults()
    config.update(group1_scene_mode="solar", solar_dynamics=True)
    with pytest.raises(ValueError, match="Solar orbital dynamics"):
        normalize_request({"run_config": config}, environ={})


def test_the_flight_only_stop_on_the_coverage_target_is_refused_before_submission():
    config = {**defaults(), "stop_on_coverage_target": True}
    with pytest.raises(ValueError, match="stop_on_coverage_target is a flight option; PPO training flies the full"):
        normalize_request({"run_config": config}, environ={})
    assert normalize_request({"run_config": defaults()}, environ={})["run_config"]["stop_on_coverage_target"] is False


def test_native_recipe_keeps_state_and_normalized_wrench_inputs():
    recipe = build_runner_config(normalize_request({}, environ={}))
    assert recipe["class_name"] == "OnPolicyRunner"
    assert recipe["obs_groups"] == {"actor": ["policy"], "critic": ["policy"]}
    assert recipe["clip_actions"] == 1.
    assert recipe["actor"]["obs_normalization"] is True
    assert recipe["critic"]["obs_normalization"] is True
    assert recipe["algorithm"]["rnd_cfg"] is None
