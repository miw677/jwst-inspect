"""PPO form capabilities reflect inference without promising a delivered BC model."""
from interface.dashboard.dashboard_config import describe_policies


def test_ppo_checkpoint_ui_and_bc_unavailable_state_are_described_by_the_backend():
    """A common frontend can select PPO, show its model requirement and keep undelivered BC disabled."""
    policies = {policy["name"]: policy for policy in describe_policies()}
    assert policies["ppo"]["checkpoint"] and policies["ppo"]["available"]
    assert policies["ppo"]["disabled_controls"] == ["ja-nbv-travel", "ja-nbv-tolerance"]
    assert "params/agent.yaml" in policies["ppo"]["model_note"]
    assert not policies["scripted"]["checkpoint"]
    assert not policies["bc"]["available"]
    assert "BC" in policies["bc"]["unavailable_reason"]
    policies["ppo"]["disabled_controls"].clear()
    assert next(item for item in describe_policies() if item["name"] == "ppo")["disabled_controls"]
