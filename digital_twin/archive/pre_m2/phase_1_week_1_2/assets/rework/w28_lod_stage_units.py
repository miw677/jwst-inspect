#!/usr/bin/env python3
"""W28: the collider level-of-detail overlays declared no units, so every one of them was a centimetre stage.

`Usd.Stage.CreateNew` gives a stage the USD fallbacks, which are 0.01 metres per unit and a Y up axis, and stage
metadata does not compose up from a sublayer: the physics overlay declaring metres is invisible to a root layer
that sublayers it. Each level-of-detail overlay is a root layer, so all of them opened as centimetre stages over
metre geometry. The physics runtime refuses that on sight -- `the opened stage measures 0.01 metres per unit
against the 1.0 every force, torque and displacement below is expressed in` -- and the sweep lost every level,
which then failed the floor of two levels a fidelity-versus-cost comparison needs.

The refusal is the bar working. Had the runtime not checked, the sweep would have run: PhysX would have read the
same numbers as centimetres and kilograms per centimetre-unit, and reported hit distances a hundred times off
against ray origins placed in metres, which reads as a collider fidelity result rather than as a units fault.

The overlays now carry the same three declarations the physics overlay carries, from the same source, because a
level of detail differs from the overlay it modifies in the approximation and nothing else. Kilograms per unit
is included: it is stage metadata too, and a mass unit silently reinterpreted is the same defect one derivative
further on.
"""
LOD_UNITS_OLD = '''    lod_stage = Usd.Stage.CreateNew(str(lod_path)) if not lod_path.exists() else Usd.Stage.Open(str(lod_path))
    lod_stage.GetRootLayer().subLayerPaths = [os.path.relpath(physics_layer_path, lod_path.parent)]
    lod_stage.SetDefaultPrim(lod_stage.OverridePrim(Sdf.Path(_physics_default_prim)))'''

LOD_UNITS_NEW = '''    lod_stage = Usd.Stage.CreateNew(str(lod_path)) if not lod_path.exists() else Usd.Stage.Open(str(lod_path))
    lod_stage.GetRootLayer().subLayerPaths = [os.path.relpath(physics_layer_path, lod_path.parent)]
    # Stage metadata does not compose up from a sublayer, so an overlay that declares nothing is a centimetre
    # stage over metre geometry no matter what it sublayers. These are the three declarations the physics
    # overlay makes, taken from the overlay itself so a level of detail can never drift from what it modifies.
    lod_stage.SetMetadata("metersPerUnit", physics_overlay_stage.GetMetadata("metersPerUnit"))
    lod_stage.SetMetadata("upAxis", physics_overlay_stage.GetMetadata("upAxis"))
    UsdPhysics.SetStageKilogramsPerUnit(lod_stage, UsdPhysics.GetStageKilogramsPerUnit(physics_overlay_stage))
    lod_stage.SetDefaultPrim(lod_stage.OverridePrim(Sdf.Path(_physics_default_prim)))'''

# The levels are authored, then the sweep opens each one. Between those two the overlays are worth checking once,
# because the runtime's refusal arrives one container launch and several minutes later, and arrives as a lost row
# rather than as a units fault.
LOD_ASSERT_OLD = '''print(f"collider levels of detail authored: {len(lod_specs)} overlay(s) over {len(collider_prim_paths)} collider(s) ({', '.join(s['lod'] for s in lod_specs)})")'''

LOD_ASSERT_NEW = '''_physics_units = (float(physics_overlay_stage.GetMetadata("metersPerUnit")), str(physics_overlay_stage.GetMetadata("upAxis")),
                  float(UsdPhysics.GetStageKilogramsPerUnit(physics_overlay_stage)))
for _lod, _lod_path in lod_layer_paths.items():
    _lod_check = Usd.Stage.Open(str(_lod_path))
    _lod_units = (float(_lod_check.GetMetadata("metersPerUnit")), str(_lod_check.GetMetadata("upAxis")),
                  float(UsdPhysics.GetStageKilogramsPerUnit(_lod_check)))
    assert _lod_units == _physics_units, \\
        (f"the {_lod} overlay opens as {_lod_units[0]} metres per unit, {_lod_units[1]} up, {_lod_units[2]} kg per unit "
         f"against the physics overlay's {_physics_units[0]}, {_physics_units[1]}, {_physics_units[2]}. Stage metadata "
         "does not compose up from a sublayer, so an overlay declares its own units or takes the USD centimetre "
         "fallback, and the level would be measured in different units from the geometry it approximates")
print(f"collider levels of detail authored: {len(lod_specs)} overlay(s) over {len(collider_prim_paths)} collider(s) ({', '.join(s['lod'] for s in lod_specs)}), each declaring the physics overlay's {_physics_units[0]} metres per unit, {_physics_units[1]} up and {_physics_units[2]} kg per unit")'''


def apply(nbk):
    nbk.sub(LOD_UNITS_OLD, LOD_UNITS_NEW)
    nbk.sub(LOD_ASSERT_OLD, LOD_ASSERT_NEW)
