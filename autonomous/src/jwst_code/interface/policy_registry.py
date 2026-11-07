"""Locate policy integrations without importing Isaac, loading models or running flight logic.

Each available policy supplies Dashboard presentation and Isaac construction modules. The registry
contains only explicit trusted import paths; names received from HTTP/CLI never become module paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType


# ---- Integration contract -------------------------------------------------------

@dataclass(frozen=True)
class PolicyIntegration:
    """Name, UI label and optional integration modules for one selectable policy."""

    name: str
    label: str
    dashboard_module: str = ""
    isaac_module: str = ""
    unavailable_reason: str = ""

    @property
    def available(self) -> bool:
        """Report implementation availability, independent of model quality or workstation capacity."""
        return bool(self.dashboard_module and self.isaac_module and not self.unavailable_reason)


POLICIES = (
    PolicyIntegration(
        "scripted", "Scripted",
        "interface.dashboard.dashboard_policy.dashboard_scripted",
        "interface.isaac.isaac_policy.isaac_scripted",
    ),
    PolicyIntegration(
        "ppo", "PPO",
        "interface.dashboard.dashboard_policy.dashboard_ppo",
        "interface.isaac.isaac_policy.isaac_ppo",
    ),
    PolicyIntegration(
        "bc", "BC",
        "interface.dashboard.dashboard_policy.dashboard_bc",
        "interface.isaac.isaac_policy.isaac_bc",
    ),
    PolicyIntegration(
        "ppo_nbv", "PPO viewpoint chooser",
        "interface.dashboard.dashboard_policy.dashboard_ppo_nbv",
        "interface.isaac.isaac_policy.isaac_ppo_nbv",
    ),
    PolicyIntegration(
        "vp_policy", "Viewpoint policy (camera images)",
        "interface.dashboard.dashboard_policy.dashboard_vp_policy",
        "interface.isaac.isaac_policy.isaac_vp_policy",
    ),
)
DEFAULT_POLICY = "scripted"


# ---- Lookup and lazy imports ------------------------------------------------------------------

def get_policy(name: str) -> PolicyIntegration:
    """Resolve an implemented policy or report its specific unavailable/unknown reason."""
    for policy in POLICIES:
        if policy.name == name:
            if not policy.available:
                raise ValueError(policy.unavailable_reason)
            return policy
    raise ValueError(f"Unknown controller: {name}")


def available_policy_names() -> tuple[str, ...]:
    """Return the implemented controller names shared by CLI choices and other integration callers."""
    return tuple(policy.name for policy in POLICIES if policy.available)


def load_policy_module(name: str, surface: str) -> ModuleType:
    """Load one trusted integration on demand; native Isaac imports remain inside its constructor."""
    policy = get_policy(name)
    if surface not in ("dashboard", "isaac"):
        raise ValueError(f"Unknown policy integration surface: {surface}")
    return import_module(getattr(policy, surface + "_module"))
