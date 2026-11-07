"""Registry selection, import boundaries and dispatch extensibility."""
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from interface import policy_registry as registry


def test_unknown_or_unimplemented_policy_never_falls_back_to_scripted():
    """Discover BC explicitly and reject arbitrary import-looking names without a baseline fallback."""
    assert registry.available_policy_names() == ("scripted", "ppo", "bc", "ppo_nbv", "vp_policy")
    for name in ("missing", "os", "../scripted", None):
        with pytest.raises(ValueError):
            registry.get_policy(name)
    with pytest.raises(ValueError, match="surface"):
        registry.load_policy_module("scripted", "invalid")


def test_registered_extension_uses_the_shared_lookup_without_policy_name_branches(monkeypatch):
    """A supplied integration is selected through its explicit registry path, without changing dispatch."""
    module = ModuleType("test_policy_integration")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    extension = registry.PolicyIntegration("test_policy", "Test policy", module.__name__, module.__name__)
    monkeypatch.setattr(registry, "POLICIES", (*registry.POLICIES, extension))
    assert registry.load_policy_module("test_policy", "dashboard") is module
    assert registry.load_policy_module("test_policy", "isaac") is module
    assert registry.available_policy_names()[-1] == "test_policy"


def test_api_policy_discovery_does_not_import_native_or_learning_runtimes():
    """Inspect defaults/forms in a fresh process so earlier test doubles cannot mask import side effects."""
    package = Path(__file__).resolve().parents[2]
    code = """
import sys
from interface.run_config import defaults, describe_policies, validate_config
assert defaults()['controller'] == 'scripted'
assert len(describe_policies()) == 5
validate_config({'controller': 'ppo', 'checkpoint': 'example/model.pt'}, check_files=False)
blocked = ('omni', 'isaaclab', 'isaaclab_rl', 'rsl_rl', 'tensordict')
assert not any(name.split('.')[0] in blocked for name in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=str(package))
    subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True, capture_output=True, timeout=45)
