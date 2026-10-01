"""Common policy descriptors expose compatible checkpoint playback without claiming model quality."""
from interface.dashboard.dashboard_config import describe_policies


def test_learned_policy_checkpoint_requirements_are_described_by_the_backend():
    """A common frontend exposes both learned policies and the limits owned by their checkpoints."""
    policies = {policy["name"]: policy for policy in describe_policies()}
    assert policies["ppo"]["checkpoint"] and policies["ppo"]["available"]
    assert policies["ppo"]["disabled_controls"] == ["ja-nbv-travel", "ja-nbv-tolerance"]
    assert "params/agent.yaml" in policies["ppo"]["model_note"]
    assert not policies["scripted"]["checkpoint"]
    assert policies["bc"]["available"] and policies["bc"]["checkpoint"]
    assert policies["bc"]["disabled_controls"] == ["ja-thrust"]
    assert "trained actuator limits" in policies["bc"]["model_note"]
    policies["ppo"]["disabled_controls"].clear()
    assert next(item for item in describe_policies() if item["name"] == "ppo")["disabled_controls"]
