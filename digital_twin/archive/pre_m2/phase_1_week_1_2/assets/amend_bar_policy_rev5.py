#!/usr/bin/env python3
"""Amend the ratified bar policy for plan revision 5.

Every bar this adds is one the phase 1 review found either absent or set where it could not fail. A ceiling of
1.0 on a fraction is not a ceiling; a single metric scalar applied to a mirror segment and a membrane alike is
not a limit; a convergence test with one tolerance over the whole image scores the highlights the phase reads
and the shadows it does not with the same number; a reference rendered once cannot say how much of its own
error is noise. Each knob already carries the corrected value. Putting it in the policy file is what stops it
from being moved back by an environment variable, since the notebook's floor check refuses any knob looser than
its ratified floor and refuses a floor with no knob behind it.

Test-mode exemptions are declared where the smoke profile deliberately runs a cheaper arm; the exemption is per
bar rather than a blanket mode skip, so the full scientific profile is held to every one of them.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

POLICY = Path("/data/groups/digital_twin/plans/bar_policy.json")

NEW_FLOORS = {
    "PHYSICS_OVERLAP_FRAC_MAX": {
        "direction": "max",
        "floor": 0.90,
        "note": "share of sampled colliders permitted to overlap another collider; the previous 1.0 admitted every possible measurement and so tested nothing",
    },
    "PHYSICS_LOD_FIDELITY_TOL_FRAC": {
        "direction": "max",
        "floor": 0.10,
        "note": "per-class collider fidelity limit as a share of that class's own bounding diagonal, replacing a single 2.5 m scalar that a mirror segment passed trivially and a membrane could not fail",
    },
    "PHYSICS_LOD_FIDELITY_TOL_FLOOR_M": {
        "direction": "max",
        "floor": 0.25,
        "note": "smallest absolute per-class limit the fractional derivation may produce, so a sub-metre class is held to a reachable bar rather than to ray-sampling resolution",
    },
    "PHYSICS_LOD_MEASURED_MIN": {
        "direction": "min",
        "floor": 2,
        "note": "distinct collider levels that must survive de-duplication; two levels whose distance arrays are bit-identical are one level, and a fidelity-versus-cost recommendation between them measures nothing",
    },
    "SWEEP_QUALITY_HIGHLIGHT_TOL": {
        "direction": "max",
        "floor": 0.02,
        "note": "convergence tolerance in the highlight band, which is the band this phase reads appearance from; a single whole-image tolerance let shadow noise set the verdict for both",
    },
    "SWEEP_QUALITY_SHADOW_TOL": {
        "direction": "max",
        "floor": 0.10,
        "note": "convergence tolerance in the shadow band, deliberately looser than the highlight band and still a bar rather than an absence of one",
    },
    "SWEEP_QUALITY_REFERENCE_REPEATS": {
        "direction": "min",
        "floor": 2,
        "note": "independent renders of the reference per block; a single-launch reference cannot separate a sample count's error from the reference's own noise, which is the defect that left the phase 1 sweep unable to resolve itself",
    },
    "SWEEP_DENOISER_OFF_REPEATS": {
        "direction": "min",
        "floor": 2,
        "note": "renders in the denoiser-off arm, so the denoiser is a declared and tested condition rather than an undocumented default running under every measurement",
        "exempt_modes": ["test"],
    },
    "SWEEP_LOD_PILOT": {
        "direction": "min",
        "floor": 1,
        "note": "the G1-17 entry pilot runs on every scientific run; it is what publishes the render instrument's noise floor, and week 3 may not commit sweep hours without one",
        "exempt_modes": ["test"],
    },
    "SWEEP_LOD_PILOT_REPEATS": {
        "direction": "min",
        "floor": 3,
        "note": "renders per arm per camera in the pilot; the within-arm spread is the noise floor itself, and two points estimate it poorly",
        "exempt_modes": ["test"],
    },
    "SWEEP_LOD_PILOT_DETECT_RATIO": {
        "direction": "min",
        "floor": 3.0,
        "note": "multiple of the measured repeat noise the between-arm difference must clear before an LOD difference counts as detected; below it the curve is a picture of the instrument",
    },
}


def main() -> None:
    policy = json.loads(POLICY.read_text())
    assert policy["plan_revision"] == 4, f"the bar policy is already at plan revision {policy['plan_revision']}"
    for name, rule in NEW_FLOORS.items():
        assert name not in policy["floors"], f"{name} already carries a ratified floor; tightening an existing floor is a separate amendment"
        policy["floors"][name] = rule

    policy["plan_revision"] = 5
    policy["amended_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    policy["amendments"].append(
        f"{dt.date.today():%Y-%m-%d}: plan revision 5; ratified the remediation floors the phase 1 review required, "
        "being the real collider overlap ceiling and per-class fidelity limits with an absolute floor and a "
        "de-duplicated level count, the per-band convergence tolerances, the multi-launch reference and the "
        "denoiser-off arm, and the LOD noise-floor pilot with its detection ratio"
    )

    # The published file is read-only by policy and is not owned by this process, so it is replaced rather than
    # rewritten in place: the new bytes land beside it and the rename is atomic, which also means no reader ever
    # sees a half-written policy.
    staged = POLICY.with_suffix(".json.new")
    staged.write_text(json.dumps(policy, indent=2) + "\n")
    staged.chmod(0o444)
    staged.replace(POLICY)
    print(f"bar policy amended to plan revision 5: {len(policy['floors'])} ratified floors, {len(NEW_FLOORS)} added")


if __name__ == "__main__":
    main()
