"""The physics stage's deactivation list is executed against a real stage, not read.

Run 2704 spent 13 minutes reaching an assertion that said `deactivated [] of the requested
['/root/Cube/Cube']`. The path was resolved by appending the knob's value to the physics root prim, and that
prim is itself named `root`, so the code asked for `/root/root/Cube/Cube`. Nothing in the static gate could
see it, because the defect was arithmetic on strings that only becomes wrong in the presence of a stage.

These tests build the stage: a root prim named the way the notebook names it, a cube where the delivered
asset puts one, and then the notebook's own resolution block executed over it. A resolver that finds nothing
fails here in a tenth of a second instead of thirteen minutes into an allocation.
"""
from __future__ import annotations

import pytest

import nbsource

pytest.importorskip("pxr", reason="usd-core is not importable in this interpreter")

from pxr import Sdf, Usd, UsdGeom, UsdShade

MARKER = "physics_deactivated = []"
BLOCK_START = "physics_deactivated = []"
BLOCK_END = "print(f\"physics stage deactivations:"


def resolution_block():
    """The notebook's own deactivation loop and its assertion, as source."""
    return nbsource.block(MARKER, BLOCK_START, BLOCK_END)


def gather_environment():
    """The module-level names `gather_stage_geometry` reads, supplied explicitly rather than from a run."""
    import numpy as np

    return {"np": np, "Usd": Usd, "UsdGeom": UsdGeom, "UsdShade": UsdShade,
            "UV_PRIMVAR_NAMES": [p.strip() for p in str(nbsource.knob_default("UV_PRIMVAR_NAMES")).split(",")]}


def stage_like_the_delivered_asset(root_name="root", children=("Cube", "Camera", "Light")):
    """A stage shaped like the composed physics overlay: a root prim named as the asset names it, holding the
    stray prims the delivered asset carries. The prims are defined rather than overridden because that is what
    the reference composes to, and because an `over` is invisible to the child listing the failure message prints.
    """
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim(Sdf.Path.absoluteRootPath.AppendChild(root_name), "Xform")
    stage.SetDefaultPrim(root)
    for child in children:
        stage.DefinePrim(root.GetPath().AppendChild(child), "Xform")
        stage.DefinePrim(root.GetPath().AppendChild(child).AppendChild(child), "Mesh")
    return stage, root


def run_block(paths, stage=None, root=None):
    if stage is None:
        stage, root = stage_like_the_delivered_asset()
    namespace = {"PHYSICS_DEACTIVATE_PRIMS": list(paths), "phys_stage": stage, "phys_root": root, "Sdf": Sdf}
    exec(compile(resolution_block(), "<physics deactivation>", "exec"), namespace)
    return namespace["physics_deactivated"], stage


def test_the_default_knob_value_finds_the_cube_on_a_stage_shaped_like_the_asset():
    default = nbsource.knob_default("PHYSICS_DEACTIVATE_PRIMS")
    paths = [p.strip() for p in str(default).split(",") if p.strip()]
    deactivated, stage = run_block(paths)
    assert deactivated == ["/root/Cube/Cube"], \
        f"the shipped default resolved to {deactivated}; this is the failure that stopped run 2704 at 13 minutes"
    assert stage.GetPrimAtPath("/root/Cube/Cube").IsActive() is False


def test_a_root_prim_named_root_does_not_become_two():
    # The specific defect: the value is absolute and the root prim shares its first component's name.
    deactivated, _ = run_block(["/root/Cube/Cube"])
    assert "/root/root" not in " ".join(deactivated), \
        "the resolver appended an absolute path to a root prim of the same name"


def test_a_missing_prim_fails_loudly_rather_than_deactivating_nothing():
    stage, root = stage_like_the_delivered_asset(children=("Camera",))
    with pytest.raises(AssertionError) as excinfo:
        run_block(["/root/Cube/Cube"], stage, root)
    message = str(excinfo.value)
    assert "/root/Cube/Cube" in message, "the failure must name the path it wanted"
    assert "Camera" in message, "the failure must show what the stage actually holds, or the next reader has to go and look"


def test_a_relative_path_is_refused_rather_than_guessed_at():
    with pytest.raises(AssertionError, match="absolute"):
        run_block(["Cube/Cube"])


def test_a_path_outside_the_physics_root_is_refused():
    with pytest.raises(AssertionError, match="not under the physics root"):
        run_block(["/somewhere/else/Cube"])


def test_the_ray_reference_is_gathered_from_the_stage_the_colliders_were_cooked_from():
    _, source = nbsource.cell_containing("collider_lod_reference")
    assert 'gather_stage_geometry(_physics_reference_stage, "collider_lod_reference")' in source, \
        ("the ray ground truth must come from the composed physics stage; gathered from the release stage it references, "
         "the deactivation this run authors is invisible and the study reports its own deactivation as a coverage gap")
    assert "_reference_deactivated" in source, \
        "nothing holds the reference geometry and the deactivation list in agreement, so they can drift apart again silently"


def test_the_gather_drops_an_inactive_mesh_and_keeps_the_rest():
    # The behaviour the fix rests on, exercised rather than assumed: deactivating one mesh removes exactly it.
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/root", "Xform")
    stage.SetDefaultPrim(root)
    for name in ("Keep", "Drop"):
        mesh = stage.DefinePrim(f"/root/{name}", "Mesh")
        mesh.GetAttribute("points").Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.GetAttribute("faceVertexCounts").Set([3])
        mesh.GetAttribute("faceVertexIndices").Set([0, 1, 2])

    gather = nbsource.load_function("gather_stage_geometry", gather_environment())
    before = {entry["path"] for entry in gather(stage, "before")["meshes"]}
    assert before == {"/root/Keep", "/root/Drop"}

    stage.GetPrimAtPath("/root/Drop").SetActive(False)
    after = {entry["path"] for entry in gather(stage, "after")["meshes"]}
    assert after == {"/root/Keep"}, f"deactivating one mesh left {after}; the ray reference depends on this being exact"


def test_the_ceiling_note_no_longer_claims_the_deactivation_covers_both_stages():
    _, source = nbsource.cell_containing("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX = knob(")
    note = source.split("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX = knob(", 1)[1].split("\n", 1)[0]
    assert "deactivates it on both" not in note, \
        "the note claimed one knob deactivated the cube on both stages, which is what the test gate disproved"
    assert "check-scene wrapper" in note and "physics overlay" in note, \
        "the note must name the two separate mechanisms that exclude the cube, since they are not the same one"


def test_the_uncollided_ceiling_stays_at_zero_only_while_the_deactivation_is_asserted():
    ceiling = float(nbsource.knob_default("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX"))
    assert ceiling == 0.0, "the ceiling was lowered to zero on the strength of the deactivation; if it moved, the reason changed"
    _, source = nbsource.cell_containing(MARKER)
    assert "assert len(physics_deactivated) == len(PHYSICS_DEACTIVATE_PRIMS)" in source, \
        "a zero ceiling with an unasserted deactivation is a bar that rests on something nobody checked"
