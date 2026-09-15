"""PPO engine wiring and model file-plan tests without native Isaac."""
import hashlib
from types import SimpleNamespace

from interface.isaac.isaac_policy import isaac_ppo
from tests.helpers import checkpoint_bundle, install_loader_doubles


def test_loader_preserves_saved_config_and_records_actual_artifact_hashes(tmp_path, monkeypatch):
    """Loader preserves saved config and records actual artifact hashes."""
    calls = install_loader_doubles(monkeypatch)
    path = checkpoint_bundle(tmp_path)
    from autonomous.environment.definitions import FreeFlyerConfig
    environment = SimpleNamespace(device="cpu", num_envs=1, mission_cfg=FreeFlyerConfig())
    controller, metadata = isaac_ppo.create_controller(environment, SimpleNamespace(controller="ppo", checkpoint=path))
    assert calls["wrapped"] is environment and calls["reset"]
    assert calls["wrapper_options"] == {"clip_actions": 1.0}
    assert calls["config"]["actor"]["obs_normalization"] is True
    assert calls["load"] == (str(path.resolve()), {"map_location": "cpu"})
    assert calls["runner_options"] == {"log_dir": None, "device": "cpu"}
    assert controller.policy == "loaded policy including normalization"
    assert controller.metadata["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert controller.metadata["uses_navigation_goal"] is False
    assert controller.metadata["uses_pointing_direction"] is False
    assert controller.metadata["policy_quality_verified"] is False

    assert metadata is controller.metadata


def test_file_plan_contains_only_the_model_and_matching_agent_config(tmp_path):
    """Do not stage unrelated checkpoints, logs or training datasets from the saved run directory."""
    path = checkpoint_bundle(tmp_path)
    (path.parent / "unrelated.pt").write_bytes(b"not needed")
    plan = isaac_ppo.required_artifacts({"checkpoint": str(path)})
    assert [entry.source for entry in plan] == [path.resolve(), (path.parent / "params/agent.yaml").resolve()]
    assert [entry.destination.as_posix() for entry in plan] == ["checkpoint/model_18.pt", "checkpoint/params/agent.yaml"]
    assert [entry.config_field for entry in plan] == ["checkpoint", None]
