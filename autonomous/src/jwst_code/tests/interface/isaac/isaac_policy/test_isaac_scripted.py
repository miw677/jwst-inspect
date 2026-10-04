"""Scripted integration keeps controller math and parameters in autonomous."""
import sys
from types import SimpleNamespace

from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from interface.isaac.isaac_policy import isaac_scripted


def test_default_controller_does_not_import_ppo_backend(monkeypatch):
    """Default controller does not import ppo backend."""
    mission = FreeFlyerConfig()
    sentinel = object()
    def create(config, parameters):
        """Verify the scripted configuration and return the controller fixture."""
        assert config is mission
        assert parameters == ScriptedControllerConfig()
        return sentinel
    monkeypatch.setitem(sys.modules, "autonomous.controllers.scripted_controller",
                        SimpleNamespace(ScriptedFlightController=create))
    monkeypatch.setitem(sys.modules, "autonomous.controllers.ppo_controller", None)
    assert isaac_scripted.create_controller(SimpleNamespace(mission_cfg=mission),
                                     SimpleNamespace(resolved_run_config=None))[0] is sentinel
