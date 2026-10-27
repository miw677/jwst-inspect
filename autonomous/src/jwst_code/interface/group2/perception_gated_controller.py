"""A thin wrapper that lets the perception gate's dwell decision clear the Scripted law's inspection flag.

The unchanged Scripted law still receives exactly the environment's ten controller inputs. The only change it can see
is inspection_enabled cleared on a row the environment inspects while an enforced dwell is in force; the law then
drops its tangential NBV motion and holds standoff by radial braking while attitude keeps tracking the target. Every
call is ledgered (inputs by name with their provenance, the decision in force, the flag in and out, the action) so
the R2P harness can replay every call; the ledger is this wrapper's own record, so the harness's gate report also
holds each gated flight to the same flight without the gate up to the first override.
"""
from __future__ import annotations

import json
from pathlib import Path

from interface.group2 import perception_gate_rule as rule

# every controller input comes from the environment's truth state; only the decision in force comes from an image
INPUT_PROVENANCE = "oracle"


class PerceptionGatedController:
    """Forward everything to the inner Scripted controller and gate its inspection flag with the decision in force."""

    def __init__(self, inner, gate, ledger_path, enforce: bool):
        """Open the policy-input ledger; with enforce false (shadow) the inner law always sees its inputs unchanged."""
        self.inner, self.gate, self.enforce = inner, gate, bool(enforce)
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger = self.ledger_path.open("x", encoding="utf-8")
        self.rows = 0

    def __getattr__(self, name):
        """Forward reset, policy_cfg, device, last_inference and every other attribute to the inner controller."""
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def act(self, **inputs):
        """Clear inspection_enabled only where an enforced dwell meets an inspecting row, call the law and ledger it."""
        flags = inputs.get("inspection_enabled")
        observation = inputs["observation"]
        batch = int(observation.shape[0]) if observation.ndim == 2 else 1
        flags_in = _row_flags(flags, batch)
        current = self.gate.current() or {}
        decision = current.get("decision")
        overrides = [rule.override(flag, decision, self.enforce) for flag in flags_in]
        call = dict(inputs)
        if any(overrides):
            if hasattr(flags, "new_tensor"):
                rows = flags.bool().reshape(-1)
                rows = rows.expand(batch) if rows.numel() == 1 and batch > 1 else rows
                call["inspection_enabled"] = rows & ~rows.new_tensor(overrides)
            else:
                call["inspection_enabled"] = False
        action = self.inner.act(**call)
        flags_out = [flag and not cleared for flag, cleared in zip(flags_in, overrides)]
        episode, step = self.gate.step_context()
        keys = sorted(inputs)
        row = {
            "episode_id": episode, "step": step, "input_keys": keys,
            "provenance": {key: INPUT_PROVENANCE for key in keys},
            "inspection_enabled_in": flags_in, "decision": decision, "evidence_step": current.get("evidence_step"),
            "evidence_image_sha256": current.get("image_sha256"), "enforce": self.enforce, "override": overrides,
            "inspection_enabled_out": flags_out, "action": action.detach().cpu().tolist(),
        }
        self._ledger.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self._ledger.flush()
        self.rows += 1
        return action

    def close(self) -> None:
        """Close the policy-input ledger."""
        if not self._ledger.closed:
            self._ledger.close()
            print(f"perception gated controller closed ledger={self.ledger_path} rows={self.rows}", flush=True)


def _row_flags(flags, batch: int) -> list[bool]:
    """The environment's inspection flag per batch row; None selects no row, as the Scripted law reads it."""
    if flags is None:
        return [False] * batch
    if hasattr(flags, "reshape"):
        values = [bool(value) for value in flags.reshape(-1).tolist()]
    else:
        values = [bool(flags)]
    if len(values) == 1 and batch > 1:
        values = values * batch
    if len(values) != batch:
        raise ValueError(f"inspection_enabled has {len(values)} rows for a batch of {batch}")
    return values
