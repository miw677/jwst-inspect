#!/usr/bin/env python3
"""W26: the collider level-of-detail step was never registered on the pipeline bar.

`step_done` asserts the step it is given is one of `PIPELINE_STEPS`, and `collider_lods` was not: it was added
as a guarded step by the geometry work without being added to the list the bar and the state graph are built
from, so the step ended with `AssertionError: unknown pipeline step collider_lods` after all of its work was
done. Nothing caught it earlier because it sits behind two container steps, which is exactly the region a GPU
run reaches ten minutes in; the host dry gate reached it in ninety-nine seconds.

It is placed between `physics_authoring` and `physics_smoke`, which is where it executes: the level-of-detail
overlays are authored against the colliders and read by the smoke test.

The class is now barred: every `%%step_checkpoint` name must be a registered pipeline step. A guarded step that
is not on the bar cannot report, cannot be resumed coherently, and fails only once it has already run.
"""
STEPS_OLD = '''    "rebuild_plan", "component_instances", "physics_authoring", "physics_smoke", "semantics_layer", "check_stages", "contract_rules", "asset_validator", "doctor",'''

STEPS_NEW = '''    "rebuild_plan", "component_instances", "physics_authoring", "collider_lods", "physics_smoke", "semantics_layer", "check_stages", "contract_rules", "asset_validator", "doctor",'''


def apply(nbk):
    nbk.sub(STEPS_OLD, STEPS_NEW)
