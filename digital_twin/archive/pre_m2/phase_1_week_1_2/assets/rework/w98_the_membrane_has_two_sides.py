"""The doubled sunshield membranes are given the thickness the real membranes have, so a ray has an order to find.

The deployment-path check failed on agreement by 0.126 decades of log radiance, and the two frames it compared
came from one specification, one container, one cache, one stage and one camera. Every candidate that could
differ between them was recorded and every recorded field matched. What differed was the scene: over sequential
launches the sunshield membrane shaded silicon three times and a neutral aluminium twice, and the pixels that
changed took the bound materials' own chromaticities exactly, (0.399, 0.280, 0.320) against a perfectly neutral
(0.334, 0.332, 0.333), at a uniform ratio of 0.681 that is the two materials' luminance ratio of 0.676. The
state was fixed at process start, never moved during a process, and appeared in no log line: the silicon and
aluminium launches produced byte-identical Kit output apart from image digests.

The cause is in the delivered asset rather than in Kit. Layers 1 and 2 of the sunshield are each authored twice,
as two meshes with the same 9,568 points, the same face indices, the same transform and the same normals, one
bound to the silicon-doped Sun side and one to the aluminium back. A camera ray reaches both at the same
distance, so which one shades the pixel is a tie, and a tie is broken on whatever order the acceleration
structure was built in, which varies between processes and is not an input any run holds. A stage scan finds
exactly two such pairs and no others; they are layers 1 and 2, which are the two layers the real observatory
coats differently on their two sides.

This notebook already measured the pairs. `SUNSHIELD_DUPLICATE_TOL_M` has called them "coincident coplanar
geometry and a real shading defect" since the scale study first counted them. What was missing was the
connection to the renders: a defect reported in a geometry table was also deciding, launch by launch, which of
two scenes every governed frame measured. Runs already in the record are mixed, not merely suspect. In
20260810T172037Z the cold baseline launch of one stage rendered aluminium and the warm launch of the same stage
rendered silicon, and three capture frames are aluminium among otherwise silicon ones.

The repair is to give the membrane the two sides it has. Layers 1 and 2 are 0.002 in of Kapton E, metallized
silicon on the Sun side and vapour-deposited aluminium on the back (Menzel et al. 2023). Displacing the
aluminium copy behind the silicon one by that thickness leaves every ray an ordering to find, and the ordering
is the physical one: a camera on the Sun side reaches silicon first and a camera behind the shield reaches
aluminium first. Four launches of the separated stage returned linear means agreeing to six digits where five
launches of the delivered stage returned two values a factor of 0.68 apart. The direction is taken from the
shield's own fitted plane normal signed by which side the optics sit on, which this notebook already measures as
`frame_sun_side`, and not from the authored normals: their sign is a modelling accident, and an experiment that
read the direction off them put the aluminium on the lit side and hid the coating that belongs there,
deterministically and wrongly. Normals and winding are left alone, because both copies already carry normals
pointing away from the Sun, which is outward for the face that moves.

The rule that would have caught this is that no two surfaces may occupy one place under different materials,
and it is a property of a stage rather than of a launch, so it is a contract rule that costs one traversal
before any GPU is asked for anything. It runs at the release gate on the stage this notebook renders, where the
count must be zero, and informationally on the delivered and textured stages, where the count is two and is a
finding about the delivered asset that the Week 3 rebuild owns rather than something this run can repair in
geometry it does not author.
"""

from __future__ import annotations

from nbedit import Notebook

KNOB_CELL = 'SUNSHIELD_DUPLICATE_TOL_M = knob("SUNSHIELD_DUPLICATE_TOL_M"'
WRAPPER_CELL = "def author_wrapper(path, reference_file, reference_prim, deactivate_children=(), sublayers=()):"
CONTRACT_CELL = "CONTRACT_RULES_SCRIPT = r'''"


def _the_membrane_thickness_is_a_declared_measurement(nb: Notebook) -> None:
    nb.sub(
        'SUNSHIELD_DUPLICATE_TOL_M = knob("SUNSHIELD_DUPLICATE_TOL_M", 1e-6, float, units="m", source_note="vertex agreement at which two membrane meshes are one surface authored twice. Two of the seven membrane meshes are bit-identical copies of their partners carrying a different material, which is coincident coplanar geometry and a real shading defect; the tolerance sits at float noise because the measured agreement is exactly zero")\n',
        'SUNSHIELD_DUPLICATE_TOL_M = knob("SUNSHIELD_DUPLICATE_TOL_M", 1e-6, float, units="m", source_note="vertex agreement at which two membrane meshes are one surface authored twice. Two of the seven membrane meshes are bit-identical copies of their partners carrying a different material, which is coincident coplanar geometry and a real shading defect; the tolerance sits at float noise because the measured agreement is exactly zero")\n'
        'MEMBRANE_THICKNESS_M = knob("MEMBRANE_THICKNESS_M", 50.8e-6, float, units="m", source_note="thickness of a sunshield membrane, used to separate the two surfaces the delivered asset authors in one place. Layer 1 is 0.002 in of Kapton E carrying metallized silicon on the Sun side and vapour deposited aluminium on the back, and layer 2 is identical to it (Menzel et al. 2023, PASP 135 058002, Sunshield Membranes); the two doubled layers here are exactly those two. NASA\'s outreach pages give 0.05 mm for layer 1 and 0.025 mm for the rest, which disagrees with the design paper about layer 2 and would halve this for one of the two pairs; the design paper is the source followed. The measured separation in the delivered asset is 0 m")\n'
        'MEMBRANE_BACK_MATERIAL = knob("MEMBRANE_BACK_MATERIAL", "James_Webb_Space_Telescope_shld_silv1", source_note="the material the delivered asset binds to the aluminium back of a doubled membrane, which is the copy the separation moves. The design paper puts the silicon on the Sun side and the aluminium behind it, and the two bound materials measure a coloured 0.150/0.105/0.120 and a neutral 0.0782/0.0782/0.0782, so the neutral one is the aluminium. Naming it is what lets the repair say which of two surfaces in one place is the one behind")\n'
        'COINCIDENT_MATERIAL_PAIRS_ALLOWED = knob("COINCIDENT_MATERIAL_PAIRS_ALLOWED", 0, int, units="pairs", source_note="meshes sharing a world-space surface under different bound materials that a governed stage may hold. Zero, because a ray reaching two surfaces at one distance is shaded by whichever the acceleration structure ordered first, and that order is not an input a run controls: the delivered shield rendered silicon in three launches of five and aluminium in the other two, 0.126 decades of log radiance apart, with no log line or record field telling them apart. The delivered and textured stages carry two such pairs and are scored on this informationally, because the geometry is inherited and the rebuild owns it")\n',
        cell=KNOB_CELL,
    )


def _the_doubled_membranes_are_given_their_thickness(nb: Notebook) -> None:
    nb.sub(
        'model_a_root_children = [c.GetName() for c in model_a_stage.GetPrimAtPath("/root").GetChildren()]\n'
        'model_a_deactivate = [n for n in model_a_root_children if n not in (assembly_prim_name, "_materials")]\n'
        'scene_check_model_a = author_wrapper(DIR_USD / "scene_check_model_a.usda", MODEL_A_USDC, "/root", model_a_deactivate, sublayers=("semantics_model_a.usda",))\n'
        'scene_check_model_a_annotated = author_wrapper(DIR_USD / "scene_check_model_a_annotated.usda", MODEL_A_USDC, "/root", model_a_deactivate, sublayers=("semantics_model_a.usda", "overlays_annotations.usda"))\n',

        '# The delivered sunshield authors layers 1 and 2 twice: two meshes with the same points, the same face\n'
        '# indices, the same transform and the same normals, one bound to the silicon-doped Sun side and one to the\n'
        '# aluminium back. A camera ray reaches both at one distance, so which of them shades the pixel is a tie, and\n'
        '# the tie is broken on whatever order the acceleration structure was built in. That order is not an input\n'
        '# this run holds: one specification, container, cache, stage and camera rendered the membrane silicon in\n'
        '# three launches of five and aluminium in the other two, 0.126 decades of log radiance apart, with the two\n'
        "# halves producing byte-identical Kit output apart from image digests. A scene the renderer does not draw\n"
        '# the same way twice cannot be measured; what gets measured is the draw.\n'
        '#\n'
        '# The membrane has two sides in the observatory too, so the repair is the model becoming more faithful\n'
        '# rather than a nudge that happens to break a tie. Moving the aluminium copy behind the silicon one by the\n'
        '# membrane thickness leaves every ray an ordering to find, and the ordering is the physical one: a camera on\n'
        '# the Sun side reaches silicon first and a camera behind the shield reaches aluminium first.\n'
        'def coincident_mesh_groups(stage, tolerance_m):\n'
        '    """Meshes of this stage that occupy one world-space surface, grouped, each with the material bound to it.\n'
        '\n'
        '    World space rather than local, because two prims that share their authored points are one surface only if\n'
        '    they also sit in one place: the mid-boom tubes repeat a mesh at a dozen positions and are in nobody\'s way,\n'
        '    while the membranes repeat a mesh at one position and are in each other\'s. Candidates are bucketed by\n'
        '    vertex and face count first, so the comparison that reads whole point arrays is only ever made between\n'
        '    meshes that could be copies.\n'
        '    """\n'
        '    cache = UsdGeom.XformCache()\n'
        '    world, buckets = {}, collections.defaultdict(list)\n'
        '    for prim in stage.Traverse():\n'
        '        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():\n'
        '            continue\n'
        '        points, faces = UsdGeom.Mesh(prim).GetPointsAttr().Get(), UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get()\n'
        '        if points is None or faces is None:\n'
        '            continue\n'
        '        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)\n'
        '        world[prim] = np.asarray(points, dtype=np.float64) @ matrix[:3, :3] + matrix[3, :3]\n'
        '        buckets[(len(points), len(faces))].append(prim)\n'
        '    tolerance_units = tolerance_m / UsdGeom.GetStageMetersPerUnit(stage)\n'
        '    groups = []\n'
        '    for members in buckets.values():\n'
        '        pending = list(members)\n'
        '        while pending:\n'
        '            head, pending = pending[0], pending[1:]\n'
        '            same = [p for p in pending if np.abs(world[p] - world[head]).max() <= tolerance_units]\n'
        '            pending = [p for p in pending if p not in same]\n'
        '            if same:\n'
        '                groups.append([(p, (UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPrim().GetName()\n'
        '                                    if UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0] else "(unbound)"))\n'
        '                               for p in [head] + same])\n'
        '    return groups\n'
        '\n'
        'def separate_membrane_backs(path, source_stage, source_root, wrapper_root, sun_side, thickness_m, tolerance_m, back_material):\n'
        '    """Author the layer that gives every doubled membrane its thickness, and return where it was written.\n'
        '\n'
        '    Only the copy bound to the aluminium back moves, and only its points are overridden, so the surface the\n'
        '    Sun sees stays exactly where the asset put it and this run\'s radiometry changes in nothing except ceasing\n'
        '    to be decided by a coin toss. The layer is authored against the wrapper\'s paths because that is where the\n'
        '    stages that render it compose the asset, and it is a sublayer rather than an edit so the delivered file\n'
        '    stays the delivered file.\n'
        '    """\n'
        '    cache = UsdGeom.XformCache()\n'
        '    layer_stage = Usd.Stage.CreateNew(str(path))\n'
        '    rows = []\n'
        '    for group in coincident_mesh_groups(source_stage, tolerance_m):\n'
        '        materials = sorted({material for _, material in group})\n'
        '        if len(materials) == 1:\n'
        '            continue\n'
        '        assert len(group) == 2 and back_material in materials, (\n'
        '            f"the coincident group {[str(p.GetPath()) for p, _ in group]} binds {materials}, which is not the "\n'
        '            f"two-sided membrane this knows how to give a thickness to. A stage holding another kind of "\n'
        '            f"surface in two places at once needs a decision about that kind, not this one applied to it")\n'
        '        for prim, material in group:\n'
        '            if material != back_material:\n'
        '                continue\n'
        '            mesh = UsdGeom.Mesh(prim)\n'
        '            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)\n'
        '            normals = np.asarray(mesh.GetNormalsAttr().Get(), dtype=np.float64)\n'
        '            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)\n'
        '            # One direction per point, whatever interpolation the asset authored its normals at. This membrane\n'
        '            # carries one per face-vertex, and displacing each of those separately would part the surface\n'
        '            # along every crease it has.\n'
        '            if len(normals) == len(points):\n'
        '                per_point = normals.copy()\n'
        '            else:\n'
        '                assert len(normals) == len(faces), (\n'
        '                    f"{prim.GetPath()} carries {len(normals)} normal(s) against {len(points)} point(s) and "\n'
        '                    f"{len(faces)} face-vertices, so their interpolation is neither of the two this averages")\n'
        '                per_point = np.zeros_like(points)\n'
        '                np.add.at(per_point, faces, normals)\n'
        '            per_point /= np.clip(np.linalg.norm(per_point, axis=1, keepdims=True), 1e-12, None)\n'
        '            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)\n'
        '            # A thickness in metres is one length in the space the points are authored in only if the\n'
        '            # transform down to them scales every axis alike. The tolerance is float32 rather than float64\n'
        '            # because the delivered transforms are float32: this asset\'s membranes measure 1.0, 0.99999988\n'
        '            # and 0.99999988, which is a rotation that has been through single precision, not a scale.\n'
        '            scales = np.linalg.norm(matrix[:3, :3], axis=1)\n'
        '            assert np.allclose(scales, scales[0], rtol=1e-5), (\n'
        '                f"{prim.GetPath()} sits under the non-uniform transform {scales}, so a thickness in metres has "\n'
        '                f"no single length in the space its points are authored in")\n'
        '            # Away from the Sun, so the aluminium ends up behind the silicon rather than in front of it. The\n'
        '            # direction is the shield\'s own fitted plane normal signed by which side the optics are on, and\n'
        '            # not the authored normals: their sign is an accident of how the asset was modelled, and reading\n'
        '            # the direction off them moved the aluminium onto the lit side, where it deterministically hid the\n'
        '            # coating that belongs there.\n'
        '            outward = -1.0 if float((per_point.mean(axis=0) @ matrix[:3, :3]) @ sun_side) > 0 else 1.0\n'
        '            step = outward * thickness_m / (UsdGeom.GetStageMetersPerUnit(source_stage) * float(scales[0]))\n'
        '            moved = points + step * per_point\n'
        '            over = layer_stage.OverridePrim(wrapper_root + str(prim.GetPath())[len(source_root):])\n'
        '            over.CreateAttribute("points", Sdf.ValueTypeNames.Point3fArray).Set([Gf.Vec3f(*p) for p in moved])\n'
        '            over.CreateAttribute("extent", Sdf.ValueTypeNames.Float3Array).Set(\n'
        '                [Gf.Vec3f(*moved.min(axis=0)), Gf.Vec3f(*moved.max(axis=0))])\n'
        '            rows.append({"prim": str(over.GetPath()), "material": material, "points": len(points),\n'
        '                         "moved_m": round(abs(step) * float(scales[0]) * UsdGeom.GetStageMetersPerUnit(source_stage), 9),\n'
        '                         "partner": next(str(q.GetPath()) for q, m in group if m != material)})\n'
        '    assert rows, ("no membrane authored twice was found, so the separation moved nothing. The two pairs this "\n'
        '                  "repairs are a property of the delivered asset; if they are gone the asset changed, and the "\n'
        '                  "contract rule below is the thing that should be saying so")\n'
        '    layer_stage.GetRootLayer().Save()\n'
        '    return path, rows\n'
        '\n'
        'model_a_root_children = [c.GetName() for c in model_a_stage.GetPrimAtPath("/root").GetChildren()]\n'
        'model_a_deactivate = [n for n in model_a_root_children if n not in (assembly_prim_name, "_materials")]\n'
        '# The shield\'s own fitted plane normal, signed toward the Sun by which side the optics sit on, measured in\n'
        '# 8.1 without reference to any ephemeris. The epoch Sun is an independent statement of the same thing and is\n'
        '# checked against it here, because a separation made in the wrong direction is not a failure that shows up\n'
        '# as an error: it shows up as a clean, repeatable render of the wrong surface.\n'
        'assert float(np.asarray(hero_sun_dir_stage) @ frame_sun_side) > 0, (\n'
        '    f"the shield\'s measured Sun side and the epoch direction to the Sun disagree by more than a right angle "\n'
        '    f"(dot {float(np.asarray(hero_sun_dir_stage) @ frame_sun_side):+.4f}), so one of the two is not what it "\n'
        '    f"claims and the membrane separation has no direction it can trust")\n'
        'membrane_separation_path, membrane_separation_rows = separate_membrane_backs(\n'
        '    DIR_USD / "membrane_separation_model_a.usdc", model_a_stage, "/root", "/World/Target",\n'
        '    frame_sun_side, MEMBRANE_THICKNESS_M, SUNSHIELD_DUPLICATE_TOL_M, MEMBRANE_BACK_MATERIAL)\n'
        'record_artifact(membrane_separation_path, sources=[MODEL_A_USDC],\n'
        '                note="membrane separation overlay: the aluminium back of each doubled sunshield layer moved behind its silicon face by the membrane thickness, so a ray has an ordering to find where the delivered asset gave it a tie")\n'
        'scene_check_model_a = author_wrapper(DIR_USD / "scene_check_model_a.usda", MODEL_A_USDC, "/root", model_a_deactivate, sublayers=("semantics_model_a.usda", membrane_separation_path.name))\n'
        'scene_check_model_a_annotated = author_wrapper(DIR_USD / "scene_check_model_a_annotated.usda", MODEL_A_USDC, "/root", model_a_deactivate, sublayers=("semantics_model_a.usda", "overlays_annotations.usda", membrane_separation_path.name))\n'
        'print(f"membrane separation: {len(membrane_separation_rows)} doubled sunshield layer(s) given their "\n'
        '      f"{MEMBRANE_THICKNESS_M * 1e6:.1f} um of thickness, the aluminium back of each moved behind its silicon "\n'
        '      f"face along the shield\'s measured anti-Sun direction; the two check stages sublayer "\n'
        '      f"{membrane_separation_path.name} and every ray into a membrane now has one nearest surface rather "\n'
        '      f"than two at the same distance")\n',
        cell=WRAPPER_CELL,
    )


def _a_surface_in_two_places_at_once_is_a_contract_failure(nb: Notebook) -> None:
    nb.sub(
        'import usd_validation_nvidia as uvn\n'
        'from pxr import Usd, UsdGeom, UsdPhysics, UsdShade\n',
        'import numpy as np\n'
        'import usd_validation_nvidia as uvn\n'
        'from pxr import Usd, UsdGeom, UsdPhysics, UsdShade\n',
        cell=CONTRACT_CELL,
    )
    nb.sub(
        '@uvn.register_rule(CATEGORY)\n'
        'class ContractPhysicsChecker(uvn.BaseRuleChecker):\n',

        '@uvn.register_rule(CATEGORY)\n'
        'class ContractCoincidentGeometryChecker(uvn.BaseRuleChecker):\n'
        '    """No two active meshes may occupy one world-space surface under different bound materials."""\n'
        '\n'
        '    def CheckStage(self, usdStage):\n'
        '        cache = UsdGeom.XformCache(Usd.TimeCode.Default())\n'
        '        tolerance = CFG["coincident_tolerance_m"] / UsdGeom.GetStageMetersPerUnit(usdStage)\n'
        '        world, buckets = {}, {}\n'
        '        for prim in usdStage.Traverse():\n'
        '            if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():\n'
        '                continue\n'
        '            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()\n'
        '            faces = UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get()\n'
        '            if points is None or faces is None:\n'
        '                continue\n'
        '            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)\n'
        '            world[prim] = np.asarray(points, dtype=np.float64) @ matrix[:3, :3] + matrix[3, :3]\n'
        '            buckets.setdefault((len(points), len(faces)), []).append(prim)\n'
        '        pairs = []\n'
        '        for members in buckets.values():\n'
        '            for index, first in enumerate(members):\n'
        '                for second in members[index + 1:]:\n'
        '                    if np.abs(world[first] - world[second]).max() > tolerance:\n'
        '                        continue\n'
        '                    bound = [UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0] for p in (first, second)]\n'
        '                    names = [b.GetPrim().GetName() if b else "(unbound)" for b in bound]\n'
        '                    if names[0] != names[1]:\n'
        '                        pairs.append((first, second, names))\n'
        '        MEASUREMENTS["coincident_material_pairs"] = len(pairs)\n'
        '        if len(pairs) > CFG["coincident_material_pairs_allowed"]:\n'
        '            first, second, names = pairs[0]\n'
        '            self._AddFailedCheck(\n'
        '                f"{len(pairs)} mesh pair(s) occupy one surface under different materials, first "\n'
        '                f"{first.GetPath()} as {names[0]} against {second.GetPath()} as {names[1]}; allowed "\n'
        '                f"{CFG[\'coincident_material_pairs_allowed\']}. A ray reaches both at one distance, so which "\n'
        '                f"one shades the pixel is decided by the order the acceleration structure was built in and "\n'
        '                f"changes between processes")\n'
        '\n'
        '\n'
        '@uvn.register_rule(CATEGORY)\n'
        'class ContractPhysicsChecker(uvn.BaseRuleChecker):\n',
        cell=CONTRACT_CELL,
    )
    nb.sub(
        'ALL_RULES = [ContractStageMetadataChecker, ContractComponentCountChecker, ContractCanonicalClassChecker,\n'
        '             ContractLabelCoverageChecker, ContractInstanceIdChecker, ContractZoneOrderChecker,\n'
        '             ContractUvPresenceChecker, ContractTextureColorSpaceChecker, ContractHandednessChecker,\n'
        '             ContractPhysicsChecker]\n',
        'ALL_RULES = [ContractStageMetadataChecker, ContractComponentCountChecker, ContractCanonicalClassChecker,\n'
        '             ContractLabelCoverageChecker, ContractInstanceIdChecker, ContractZoneOrderChecker,\n'
        '             ContractUvPresenceChecker, ContractTextureColorSpaceChecker, ContractHandednessChecker,\n'
        '             ContractCoincidentGeometryChecker, ContractPhysicsChecker]\n',
        cell=CONTRACT_CELL,
    )


def _the_configuration_carries_the_coincidence_bars(nb: Notebook) -> None:
    nb.sub(
        '    "handedness_flips_allowed": int(HANDEDNESS_FLIPS_ALLOWED),\n',
        '    "handedness_flips_allowed": int(HANDEDNESS_FLIPS_ALLOWED),\n'
        '    "coincident_tolerance_m": float(SUNSHIELD_DUPLICATE_TOL_M),\n'
        '    "coincident_material_pairs_allowed": int(COINCIDENT_MATERIAL_PAIRS_ALLOWED),\n',
    )


def _the_delivered_geometry_is_scored_on_the_rule_it_fails(nb: Notebook) -> None:
    nb.sub(
        '    {"name": "physics_model_a", "path": physics_layer_path, "profile": "release", "gates": "release", "rules": ["ContractStageMetadataChecker", "ContractPhysicsChecker"]},\n'
        ']\n',
        '    {"name": "physics_model_a", "path": physics_layer_path, "profile": "release", "gates": "release", "rules": ["ContractStageMetadataChecker", "ContractPhysicsChecker"]},\n'
        '    # The delivered and textured stages carry the two doubled membranes and are scored on them\n'
        '    # informationally. The geometry is inherited, this notebook authors none of it, and the separation the\n'
        '    # rendered stages get is a sublayer over the wrapper rather than an edit to a delivered file. Reporting\n'
        '    # the count is how the finding reaches the rebuild queue instead of being repaired out of sight.\n'
        '    {"name": "model_a_delivered_geometry", "path": MODEL_A_USDC, "profile": "release", "gates": "informational", "rules": ["ContractCoincidentGeometryChecker"]},\n'
        '    {"name": "textured_stage_geometry", "path": textured_stage_path, "profile": "release", "gates": "informational", "rules": ["ContractCoincidentGeometryChecker"]},\n'
        ']\n',
    )


def apply(nb: Notebook) -> None:
    _the_membrane_thickness_is_a_declared_measurement(nb)
    _the_doubled_membranes_are_given_their_thickness(nb)
    _a_surface_in_two_places_at_once_is_a_contract_failure(nb)
    _the_configuration_carries_the_coincidence_bars(nb)
    _the_delivered_geometry_is_scored_on_the_rule_it_fails(nb)
