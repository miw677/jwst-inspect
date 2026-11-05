"""The ray study's ground truth is gathered from the stage the colliders were cooked from.

The test-mode gate caught this at 6:42: `37 of 1502 reference-ray hit(s) (2.46%) land first on render geometry
with no collider ... the prim(s) are /root/Cube/Cube`. The deactivation from the previous workstream did land --
`physics_model_a.usda` carries `over "Cube" { over "Cube" (active = false) }` -- but the ray study never read
that stage. Its ground truth was gathered from `textured_stage`, the release stage the physics overlay
references, and the override that deactivates the cube lives in the overlay, not in what it references. So the
colliders were cooked from a stage without the cube and the reference triangles came from a stage with it, and
the difference was reported as render geometry that physics had failed to cover.

The comment above that gather already stated the correct rule -- "the triangles a ray meets here are the
triangles the colliders were cooked from" -- so this changes the code to match the sentence rather than the
other way round. The reference now comes from the composed physics stage, reopened from the layer this run
wrote, and an assertion holds the two in agreement: no prim this run deactivated may appear among the
reference meshes. `gather_stage_geometry` already skips inactive prims, so that assertion is a statement about
composition rather than about filtering.

What the metric means is unchanged, and this is the part worth being careful about, because filtering an
inconvenient prim out of a measurement is exactly the move the phase 1 review faulted elsewhere. The bar asks
whether the physics scene contains render geometry that carries no collider. The physics scene is the composed
overlay; a prim deactivated there is not in the physics scene at all, and it is not rendered either, because
the check-scene wrapper deactivates every non-assembly child of the asset root when it authors the scene the
cameras see. The cube is in neither the rendered scene nor the simulated one, and the zero ceiling now says
something true about both. What remains -- that the delivered source asset still contains it -- is a rebuild
item, and it stays on the week 3 queue where it was already recorded.
"""
from __future__ import annotations

from nbedit import Notebook

LOD_CELL = '_flat = gather_stage_geometry(textured_stage, "collider_lod_reference")'
KNOB_CELL = 'PHYSICS_UNCOLLIDED_RAY_FRAC_MAX = knob('


def _the_ceiling_says_which_stage_earned_it(nb: Notebook) -> None:
    nb.sub(
        "The render stage already deactivated it and the physics stage did not, which is the whole of the "
        "discrepancy; PHYSICS_DEACTIVATE_PRIMS now deactivates it on both, so the honest ceiling is zero.",
        "Two stages exclude it and neither used to be the one the study measured: the check-scene wrapper "
        "deactivates every non-assembly child of the asset root, so the cube is not in the scene any camera sees, "
        "and PHYSICS_DEACTIVATE_PRIMS deactivates it on the physics overlay, so it is not in the scene PhysX "
        "simulates. The reference-ray ground truth is gathered from that composed physics stage rather than from "
        "the release stage it references, so the triangles a ray meets are the triangles the colliders were cooked "
        "from, and the honest ceiling is zero.",
        cell=KNOB_CELL,
    )


def _the_reference_comes_from_the_composed_physics_stage(nb: Notebook) -> None:
    nb.sub(
        "# Ground truth: the same rays against the render triangles, on the device. The stage is fan-triangulated in world space\n"
        "# from the same gather the geometry audit uses, and it is the textured release stage rather than the delivered source\n"
        "# because that is the stage the physics overlay composes over: the triangles a ray meets here are the triangles the\n"
        "# colliders were cooked from and the ones a camera sees.\n"
        '_flat = gather_stage_geometry(textured_stage, "collider_lod_reference")',
        "# Ground truth: the same rays against the render triangles, on the device. The stage is fan-triangulated in world space\n"
        "# from the same gather the geometry audit uses, and it is the composed physics overlay rather than the release stage it\n"
        "# references, because that is the stage the colliders were cooked from: a prim this run deactivates is absent from the\n"
        "# collider set and must be absent from the reference too, or the study reports its own deactivation as a coverage gap.\n"
        "# Reopened from the layer on disk rather than carried across the step boundary, because a stage is not a checkpointable\n"
        "# value and a resumed run has to reach the same triangles as a fresh one.\n"
        "_physics_reference_stage = Usd.Stage.Open(str(physics_layer_path))\n"
        "assert _physics_reference_stage, f\"the physics overlay {physics_layer_path} did not open, so the ray study has no ground truth to measure against\"\n"
        '_flat = gather_stage_geometry(_physics_reference_stage, "collider_lod_reference")\n'
        '_reference_paths = {entry["path"] for entry in _flat["meshes"]}\n'
        "_reference_deactivated = sorted(_reference_paths & set(physics_deactivated))\n"
        "assert not _reference_deactivated, (\n"
        '    f"{_reference_deactivated} were deactivated on the physics stage and are still in the reference geometry gathered from "\n'
        '    f"{physics_layer_path}. The colliders were cooked without them, so every ray that meets one is counted as a coverage gap "\n'
        '    "this run created by its own deactivation")',
        cell=LOD_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_ceiling_says_which_stage_earned_it(nb)
    _the_reference_comes_from_the_composed_physics_stage(nb)
