#!/usr/bin/env python3
"""W21: a traversal has to hold the stage it traverses.

`Usd.Stage.Open(path).TraverseAll()` reads as one expression but is two objects with different lifetimes. The
range borrows the stage; the stage is a temporary with no remaining reference once the range exists, so it can be
collected while the loop is still running and every prim the range then yields is expired. The failure is
`RuntimeError: Invalid range starting with expired 'Xform' prim </root>`, it depends on when the collector runs,
and it landed on the collider level-of-detail step twenty-six steps into a run. Naming the stage fixes it and
also stops the layer being opened and composed twice for two reads of the same file.
"""
OPEN_OLD = '''collider_prim_paths = [str(p.GetPath()) for p in Usd.Stage.Open(str(physics_layer_path)).TraverseAll() if p.HasAPI(UsdPhysics.CollisionAPI)]'''

OPEN_NEW = '''# The overlay is opened once and held for as long as anything reads through it. A stage opened inside the expression
# that traverses it has no reference left once the range is built, so the collector is free to take it mid-loop and
# every prim the range yields afterwards is expired; the range borrows the stage rather than owning it.
physics_overlay_stage = Usd.Stage.Open(str(physics_layer_path))
collider_prim_paths = [str(p.GetPath()) for p in physics_overlay_stage.TraverseAll() if p.HasAPI(UsdPhysics.CollisionAPI)]'''

DEFAULT_OLD = '''_physics_default_prim = str(Usd.Stage.Open(str(physics_layer_path)).GetDefaultPrim().GetPath())'''

DEFAULT_NEW = '''_physics_default_prim = str(physics_overlay_stage.GetDefaultPrim().GetPath())'''


def apply(nbk):
    nbk.sub(OPEN_OLD, OPEN_NEW)
    nbk.sub(DEFAULT_OLD, DEFAULT_NEW)
