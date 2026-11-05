#!/usr/bin/env python3
"""W79 - The physics lane makes the decisions it was previously inheriting.

Five of the review's findings in section 5 share one shape: a number was measured honestly and then
nothing was decided on the strength of it.

  * **The device.** `physics_report.json` recorded `"device": "cpu"`, and the whole notebook contained
    zero occurrences of `PhysxSceneAPI`, `enableGPUDynamics`, `broadphase` or `set_device`. CPU is
    very likely the right answer for a single body with 1,600 shapes and no gravity, but nobody chose
    it, so the number carried no engineering claim. The scene now authors `PhysxSceneAPI` with the
    broadphase and GPU-dynamics flags the requested device implies, and the runtime device is asserted
    against the request. The default stays CPU, with the reasoning attached to the knob.

  * **The collider candidates.** `convexHull:255` and the authored hull produced bit-identical
    20,000-element distance arrays, and the selector nonetheless ranked them against each other and
    recommended switching on a 1.9 percent step-time difference. Levels are now fingerprinted by their
    raw distance array; a level that reproduces another exactly is recorded as the duplicate it is and
    is not a candidate against the level it duplicates.

  * **The overlap bar.** 335 of 400 sampled colliders overlapped another, against a ceiling of 1.0,
    which is not a ceiling. It now sits above what a single rigid body legitimately produces and below
    a total, so the number is gated in the direction Week 3's rebuild has to move it.

  * **The fidelity limit.** One 2.5 metre scalar was applied to a 21 metre sunshield and to sub-metre
    structure alike. Each class now carries a limit derived from its own bounding diagonal, so the
    same relative fidelity is asked of every class rather than the same absolute distance.

  * **The stray cube.** `/root/Cube/Cube`, a two-metre cube at the world origin belonging to no
    component, accounted for all 153 uncollided reference hits. The render stage already deactivates
    it; the physics stage did not, so it reached the ray study. It is deactivated there too, and the
    uncollided-ray ceiling drops to the zero that is now achievable.

Cook time is also reported cold beside warm, because the cached 0.3 to 0.7 second figures are what a
warm cache costs and the 318 second cold cook is what a fresh environment pays.
"""

from nbedit import Notebook

DOC = __doc__

PHYSICS_CELL = "PHYSICS_TIER2_SCRIPT = "


def _contract(nb: Notebook) -> None:
    """The names the new physics work carries across a checkpoint boundary."""
    nb.sub(
        '    "physics_authoring": [\n'
        '        "physics_layer_path",',
        '    "physics_authoring": [\n'
        '        "physics_layer_path",\n'
        '        "physics_device_decision",\n'
        '        "physics_deactivated",')

    nb.sub(
        '    "collider_lods": [\n'
        '        "_physics_default_prim",',
        '    "collider_lods": [\n'
        '        "_physics_default_prim",\n'
        '        "physics_class_fidelity_limits",\n'
        '        "ray_class_of_mesh",\n'
        '        "_class_index",')


def apply(nb: Notebook) -> None:
    _knobs(nb)
    _authoring(nb)
    _device(nb)
    _job_and_report(nb)
    _fidelity(nb)
    _selection(nb)
    _contract(nb)


# --------------------------------------------------------------------------- knobs
def _knobs(nb: Notebook) -> None:
    nb.sub(
        'PHYSICS_COLLIDER_APPROXIMATION = knob("PHYSICS_COLLIDER_APPROXIMATION"',
        'PHYSICS_DEVICE = knob("PHYSICS_DEVICE", "cpu", valid="cpu|cuda", source_note="the device PhysX is asked to simulate on, authored onto the scene through PhysxSceneAPI and asserted against isaacsim.core.simulation_manager\'s own answer at runtime. It is a knob because the previous revision had no answer at all: the run reported \'cpu\' and the notebook contained no request, no assertion and no PhysxSceneAPI, so every physics number in it was produced by an inherited default rather than by a decision. The default stays cpu and the reasoning is this: GPU dynamics pays for itself on many bodies in contact, and this scene is one rigid body of 1,600 static-relative hulls in free flight, where the solver has no contact pairs to resolve and the step is paid for by the broad phase. The measured step cost is already inside a 60 Hz frame. Setting cuda here authors GPU broadphase and GPU dynamics and requires the runtime to confirm both, which is the lane week 3 opens if a multi-body scene ever needs it")\n'
        'PHYSICS_COLLIDER_APPROXIMATION = knob("PHYSICS_COLLIDER_APPROXIMATION"')

    nb.sub(
        'PHYSICS_UNCOLLIDED_RAY_FRAC_MAX = knob("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX", 0.05, float, units="fraction", source_note="share of reference-ray hits whose first surface is render geometry carrying no collider. The bar is not zero because the delivered asset contains one such prim, /root/Cube/Cube: a two-metre cube at the origin with no component identity, which the per-instance collider coverage floor cannot see because it belongs to no instance. It is a stray primitive from the source authoring tool, it is queued for Week 3 removal, and the ceiling sits above the share it accounts for so a second one cannot arrive unnoticed")',
        'PHYSICS_UNCOLLIDED_RAY_FRAC_MAX = knob("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX", 0.0, float, units="fraction", source_note="share of reference-ray hits whose first surface is render geometry carrying no collider. It was 0.05 because one prim accounted for all of them: /root/Cube/Cube, a two-metre cube at the world origin with no component identity, which the per-instance coverage floor cannot see because it belongs to no instance and which took 2.09 percent of the bundle\'s hits. The render stage already deactivated it and the physics stage did not, which is the whole of the discrepancy; PHYSICS_DEACTIVATE_PRIMS now deactivates it on both, so the honest ceiling is zero. A ceiling above zero here says an unidentified surface may sit in front of the collider set, and after the deactivation there is no such surface")\n'
        'PHYSICS_DEACTIVATE_PRIMS = [_p for _p in knob("PHYSICS_DEACTIVATE_PRIMS", "/root/Cube/Cube", source_note="prims deactivated on the physics stage before colliders are authored, as paths relative to the referenced asset root. The render stage deactivates this same cube along with the asset\'s own camera and lights, and the physics stage inheriting it is why the ray study reported 153 hits on geometry with no collider. Deactivating rather than deleting keeps the delivered asset unmodified and the omission visible in the layer").split(",") if _p.strip()]')

    nb.sub(
        'PHYSICS_COOK_S_MAX = knob("PHYSICS_COOK_S_MAX", 900.0, float, units="s", source_note="ceiling on cooking plus first step for one collider level of detail. The spread is the point: 1,600 convex hulls take 318 s to cook cold and 0.8 s once PhysX\'s cooked-collision cache holds them, and the cache is mounted into the container so only the first run of a given level pays it. The ceiling accommodates a cold cook of every level rather than a warm one, and exists so a level whose cook does not converge fails that level rather than the run")',
        'PHYSICS_COOK_S_MAX = knob("PHYSICS_COOK_S_MAX", 900.0, float, units="s", source_note="ceiling on cooking plus first step for one collider level of detail. The spread is the point: 1,600 convex hulls take 318 s to cook cold and 0.8 s once PhysX\'s cooked-collision cache holds them, and the cache is mounted into the container so only the first run of a given level pays it. The ceiling accommodates a cold cook of every level rather than a warm one, and exists so a level whose cook does not converge fails that level rather than the run")\n'
        'PHYSICS_COOK_S_COLD_MEASURED = knob("PHYSICS_COOK_S_COLD_MEASURED", 318.0, float, units="s", source_note="the cold cook this asset\'s 1,600 convex hulls were measured to take on this workstation with an empty cooked-collision cache. It is a recorded measurement rather than a bar, and it is published beside every cook time this run reports because those are all warm-cache figures under a second: a reader given the warm number alone would size a fresh environment nearly three orders of magnitude short")\n'
        'PHYSICS_COOK_CACHE_MOUNTED = knob("PHYSICS_COOK_CACHE_MOUNTED", 1, int, valid="0|1", source_note="whether the container mounts PhysX\'s cooked-collision cache, which is the single fact that decides whether a reported cook time is warm or cold. Recorded as a knob so the report states the cache state it measured under rather than leaving it to be inferred")')

    nb.sub(
        'PHYSICS_OVERLAP_FRAC_MAX = knob("PHYSICS_OVERLAP_FRAC_MAX", 1.0, float, units="fraction", source_note="share of sampled colliders overlapping another collider, reported rather than gated at this revision: the delivered conversion measures 0.95, every hull belongs to the one rigid body so no contact is generated and nothing is currently wrong, and the number is a Week 3 rebuild input rather than a release bar")',
        'PHYSICS_OVERLAP_FRAC_MAX = knob("PHYSICS_OVERLAP_FRAC_MAX", 0.90, float, units="fraction", source_note="share of sampled colliders overlapping another collider. A ceiling of 1.0 is not a ceiling, and that is what this was: 335 of 400 sampled hulls, 0.8375, passed a bar that nothing could fail. The number is high for a reason that is not a defect - convex hulls of interleaved truss and shield structure interpenetrate, and every hull belongs to the one rigid body so no contact pair is ever generated - but it is also the quantity Week 3\'s per-class collider rebuild has to move, and a dimension with no bar is a dimension nobody is accountable for. 0.90 sits above the measured 0.8375 with room for the sampling spread at 400 draws and below the total that the old bar permitted, so a rebuild that made the interpenetration worse would be caught")')

    nb.sub(
        'PHYSICS_LOD_FIDELITY_TOL_M = knob("PHYSICS_LOD_FIDELITY_TOL_M", 2.5, float, units="m", source_note="p95 absolute ray hit-distance difference between a collider level of detail and the render triangles allowed for that level to be selectable.',
        'PHYSICS_LOD_FIDELITY_TOL_FRAC = knob("PHYSICS_LOD_FIDELITY_TOL_FRAC", 0.10, float, units="fraction of a class\'s bounding diagonal", source_note="the per-class fidelity limit, as a share of the class\'s own size. A single absolute limit was the wrong instrument: 2.5 m is a tenth of the sunshield\'s 21 m span and several times the whole of a secondary-mirror support, so one scalar asked loose fidelity of the large structure and impossible fidelity of the small. Expressing it as a fraction asks the same relative fidelity of every class and lets each limit be derived from geometry this run has already measured rather than from a table of guesses. A tenth is the coarseness at which a collider still reproduces which side of a structure a contact is on, which is the property this phase needs from it")\n'
        'PHYSICS_LOD_FIDELITY_TOL_FLOOR_M = knob("PHYSICS_LOD_FIDELITY_TOL_FLOOR_M", 0.25, float, units="m", source_note="the smallest per-class fidelity limit the derivation may produce. Without it a sub-metre class would be asked for centimetre agreement from a convex hull, which is a bar about cooking quantization rather than about collider choice, and the class would fail for a reason that is not the one being measured")\n'
        'PHYSICS_LOD_FIDELITY_TOL_MIN_HITS = knob("PHYSICS_LOD_FIDELITY_TOL_MIN_HITS", 50, int, units="rays", source_note="collidable shared ray hits a class needs before its own limit is applied. A class the bundle barely reaches has a p95 estimated from a handful of rays, and gating a level on it would make the selection turn on which rays the seed happened to draw; those classes are reported with their counts and marked unjudged")\n'
        'PHYSICS_LOD_FIDELITY_TOL_M = knob("PHYSICS_LOD_FIDELITY_TOL_M", 2.5, float, units="m", source_note="whole-asset ceiling on the p95 absolute ray hit-distance difference, retained above the per-class limits as the bar no class limit may exceed and as the pooled figure the previous revision is comparable against.')


# --------------------------------------------------------------------------- authoring
def _authoring(nb: Notebook) -> None:
    nb.sub(
        'phys_scene = UsdPhysics.Scene.Define(phys_stage, PHYSICS_SCENE_PATH)\n'
        'phys_scene.CreateGravityMagnitudeAttr(float(PHYSICS_GRAVITY))\n'
        'print(f"physics scene at {PHYSICS_SCENE_PATH}: gravity magnitude {PHYSICS_GRAVITY} m/s^2 (free-flight context); kilogramsPerUnit {PHYSICS_KG_PER_UNIT}")',
        'phys_scene = UsdPhysics.Scene.Define(phys_stage, PHYSICS_SCENE_PATH)\n'
        'phys_scene.CreateGravityMagnitudeAttr(float(PHYSICS_GRAVITY))\n'
        '# The device, authored rather than inherited. isaacsim.core.simulation_manager reads its answer for\n'
        '# get_device() off these two flags together with readback suppression, so authoring them is what makes\n'
        "# the runtime's answer a consequence of this run's decision instead of a build default that happened to\n"
        '# be right. The previous revision authored neither and reported the default as though it were a result.\n'
        '# PhysxSceneAPI is an Omniverse schema and this kernel runs on plain usd-core, where ApplyAPI cannot\n'
        '# find it, so the API is applied through the layer metadata and its two attributes are authored by\n'
        '# name and type. The result is byte-identical to what the typed schema would write and composes as\n'
        '# the schema inside Kit, where the plugin is registered; the attributes are marked non-custom so the\n'
        '# runtime reads them as the schema builtins they are rather than as an author\'s extra fields.\n'
        'physics_gpu_requested = PHYSICS_DEVICE.startswith("cuda")\n'
        'phys_stage.GetRootLayer().GetPrimAtPath(PHYSICS_SCENE_PATH).SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit(["PhysxSceneAPI"]))\n'
        'for _name, _type, _value in (("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool, physics_gpu_requested),\n'
        '                             ("physxScene:broadphaseType", Sdf.ValueTypeNames.Token, "GPU" if physics_gpu_requested else "MBP")):\n'
        '    _attr = phys_scene.GetPrim().CreateAttribute(_name, _type)\n'
        '    _attr.SetCustom(False)\n'
        '    _attr.Set(_value)\n'
        'physics_device_decision = {\n'
        '    "requested": PHYSICS_DEVICE, "enable_gpu_dynamics": physics_gpu_requested,\n'
        '    "broadphase": "GPU" if physics_gpu_requested else "MBP",\n'
        '    "scene": PHYSICS_SCENE_PATH, "authored_by": "UsdPhysics.Scene + PhysxSchema.PhysxSceneAPI in section 8.1",\n'
        '    "rationale": ("one rigid body of {shapes} static-relative convex hulls in free flight generates no contact pairs for a "\n'
        '                  "solver to resolve, so GPU dynamics has nothing to parallelise and the step is paid for by the broad phase; "\n'
        '                  "the measured step already fits inside a 60 Hz frame. This is recorded as a decision with a reason rather "\n'
        '                  "than left as whatever the build defaults to, which is what the previous revision shipped"),\n'
        '}\n'
        'print(f"physics scene at {PHYSICS_SCENE_PATH}: gravity magnitude {PHYSICS_GRAVITY} m/s^2 (free-flight context); kilogramsPerUnit {PHYSICS_KG_PER_UNIT}; "\n'
        '      f"device requested {PHYSICS_DEVICE} through PhysxSceneAPI (GPU dynamics {physics_gpu_requested}, broadphase {physics_device_decision[\'broadphase\']}), asserted against the runtime in section 8.1.8")\n'
        '\n'
        '# The stray origin cube. It is a two-metre axis-aligned box at the world origin belonging to no component,\n'
        '# left behind by the source authoring tool. The render stage already deactivates it, the physics stage did\n'
        "# not, and that asymmetry is the entire explanation for the ray study's 153 hits on geometry with no\n"
        '# collider: the cube was in the physics stage carrying no collider of its own, because it belongs to no\n'
        '# mass group either. Deactivating keeps the delivered asset untouched and leaves the omission auditable.\n'
        'physics_deactivated = []\n'
        'for _relative in PHYSICS_DEACTIVATE_PRIMS:\n'
        '    _target = Sdf.Path(str(phys_root.GetPath())).AppendPath(_relative.lstrip("/"))\n'
        '    _prim = phys_stage.GetPrimAtPath(_target)\n'
        '    if not _prim or not _prim.IsValid():\n'
        '        continue\n'
        '    phys_stage.OverridePrim(_target).SetActive(False)\n'
        '    physics_deactivated.append(str(_target))\n'
        'assert len(physics_deactivated) == len(PHYSICS_DEACTIVATE_PRIMS), (\n'
        '    f"deactivated {physics_deactivated} of the requested {PHYSICS_DEACTIVATE_PRIMS} on the physics stage. A prim named here and "\n'
        '    "absent from the stage means the delivered asset changed shape under a knob that still claims to remove something from it, "\n'
        '    "and the uncollided-ray ceiling below is set to zero on the assumption that this deactivation happened")\n'
        'print(f"physics stage deactivations: {physics_deactivated}, which is what takes the uncollided reference-ray share to zero")')

    # The mass groups walk the composed stage, so the deactivated cube has to be excluded there too or it
    # would be given mass and a collider despite being inactive.
    nb.sub(
        'for mesh_prim in mesh_prims:\n'
        '    mesh_path = str(mesh_prim.GetPath())\n'
        '    if not mesh_path.startswith(assembly_prefix):\n'
        '        continue',
        '_deactivated_prefixes = tuple(physics_deactivated)\n'
        'for mesh_prim in mesh_prims:\n'
        '    mesh_path = str(mesh_prim.GetPath())\n'
        '    if not mesh_path.startswith(assembly_prefix):\n'
        '        continue\n'
        '    if mesh_path.startswith(_deactivated_prefixes):\n'
        '        continue  # deactivated above; giving it mass and a collider would reinstate what the deactivation removed')


# --------------------------------------------------------------------------- runtime device assertion
def _device(nb: Notebook) -> None:
    nb.edit(
        PHYSICS_CELL,
        '    log(f"{label}: stage open {open_s:.2f}s, cook and first step {cook_s:.2f}s after {pumped} update(s), "\n'
        '        f"{shape_count} cooked shape(s), gravity {gravity} m/s^2 on {JOB[\'scene\']}, "\n'
        '        f"dt {SimulationManager.get_physics_dt()}s on device {SimulationManager.get_device()}")',
        '    # The device is a request this run made, so the runtime is asked to confirm it rather than merely\n'
        '    # asked what it happened to do. simulation_manager derives its answer from readback suppression\n'
        '    # together with the scene\'s broadphase and GPU-dynamics flags, all three of which section 8.1\n'
        '    # authored, so a mismatch means the authored scene did not reach the simulation.\n'
        '    runtime_device = str(SimulationManager.get_device())\n'
        '    requested_device = str(JOB["device"])\n'
        '    assert runtime_device.split(":")[0] == requested_device.split(":")[0], (\n'
        '        f"{label}: this run authored PhysxSceneAPI for {requested_device} and the simulation reports {runtime_device}. "\n'
        '        "That is not a fallback to be noted in passing: every step cost, drift, momentum and collider number below was "\n'
        '        "produced by a device other than the one the scene asked for, so none of them describes the configuration this "\n'
        '        "run claims to have measured")\n'
        '    physx_scene_prim = stage.GetPrimAtPath(JOB["scene"])\n'
        '    scene_flags = {"enable_gpu_dynamics": physx_scene_prim.GetAttribute("physxScene:enableGPUDynamics").Get(),\n'
        '                   "broadphase": physx_scene_prim.GetAttribute("physxScene:broadphaseType").Get()}\n'
        '    assert scene_flags["broadphase"] is not None, (\n'
        '        f"{label}: the opened scene at {JOB[\'scene\']} carries no PhysxSceneAPI broadphase attribute, so the device this run "\n'
        '        "authored did not compose into the stage the simulation opened and the agreement above is a coincidence")\n'
        '    log(f"{label}: stage open {open_s:.2f}s, cook and first step {cook_s:.2f}s after {pumped} update(s), "\n'
        '        f"{shape_count} cooked shape(s), gravity {gravity} m/s^2 on {JOB[\'scene\']}, "\n'
        '        f"dt {SimulationManager.get_physics_dt()}s on device {runtime_device} as requested, "\n'
        '        f"GPU dynamics {scene_flags[\'enable_gpu_dynamics\']} on a {scene_flags[\'broadphase\']} broad phase")')

    nb.edit(
        PHYSICS_CELL,
        '    return {"stage": stage, "body": body, "open_s": round(open_s, 3), "cook_s": round(cook_s, 3),\n'
        '            "shapes": shape_count, "gravity": gravity, "view_updates": pumped,',
        '    return {"stage": stage, "body": body, "open_s": round(open_s, 3), "cook_s": round(cook_s, 3),\n'
        '            "shapes": shape_count, "gravity": gravity, "view_updates": pumped,\n'
        '            "device": runtime_device, "device_requested": requested_device, "scene_flags": scene_flags,\n'
        '            "cook_cache_warm": bool(JOB.get("cook_cache_warm", True)),')


# --------------------------------------------------------------------------- per-class fidelity
def _job_and_report(nb: Notebook) -> None:
    nb.sub(
        '    "scene": str(PHYSICS_SCENE_PATH), "settle_updates": int(PHYSICS_SETTLE_UPDATES),',
        '    "scene": str(PHYSICS_SCENE_PATH), "settle_updates": int(PHYSICS_SETTLE_UPDATES),\n'
        '    "device": str(PHYSICS_DEVICE), "cook_cache_warm": bool(PHYSICS_COOK_CACHE_MOUNTED),')

    nb.edit(
        PHYSICS_CELL,
        'REPORT["runtime"] = {"scene": JOB["scene"], "gravity": baseline["gravity"], "device": baseline["device"],',
        'REPORT["runtime"] = {"scene": JOB["scene"], "gravity": baseline["gravity"], "device": baseline["device"],\n'
        '                     "device_requested": baseline["device_requested"], "scene_flags": baseline["scene_flags"],\n'
        '                     "device_decision": "authored through PhysxSceneAPI in section 8.1 and asserted here; not an inherited default",\n'
        '                     "cook_s_warm_cache": baseline["cook_cache_warm"],')


def _fidelity(nb: Notebook) -> None:
    nb.sub(
        'ray_bundle_path = DIR_AUDIT / "collider_ray_bundle.npz"',
        '# Per-class fidelity limits, derived from each class\'s own size. A single 2.5 m scalar asked a tenth of\n'
        '# its span from the sunshield and several times its whole extent from a sub-metre support, which is one\n'
        '# bar wearing two meanings. Each class instead gets a limit that is the same fraction of its own bounding\n'
        "# diagonal, floored so a small class is not held to the cooking quantization, and capped by the\n"
        '# whole-asset ceiling so no class can be given a looser bar than the asset as a whole.\n'
        'ray_class_of_mesh = np.full(len(ray_mesh_paths), -1, dtype=np.int64)\n'
        '_mesh_class_names = sorted({entry["class"] for entry in instance_members.values()})\n'
        '_class_index = {name: i for i, name in enumerate(_mesh_class_names)}\n'
        '_path_to_class = {str(mesh.GetPath()): entry["class"] for entry in instance_members.values() for mesh in entry["meshes"]}\n'
        'for _i, _path in enumerate(ray_mesh_paths):\n'
        '    _cls = _path_to_class.get(_path)\n'
        '    if _cls is not None:\n'
        '        ray_class_of_mesh[_i] = _class_index[_cls]\n'
        'physics_class_fidelity_limits = {}\n'
        'for _name, _index in _class_index.items():\n'
        '    _class_triangles = ray_triangles[ray_class_of_mesh[ray_mesh_of_triangle] == _index]\n'
        '    if _class_triangles.size == 0:\n'
        '        continue\n'
        '    _points = _flat["points"][np.unique(_class_triangles.reshape(-1))]\n'
        '    _diagonal = float(np.linalg.norm(_points.max(axis=0) - _points.min(axis=0)))\n'
        '    physics_class_fidelity_limits[_name] = {\n'
        '        "bounding_diagonal_m": round(_diagonal, 4),\n'
        '        "limit_m": round(min(max(_diagonal * float(PHYSICS_LOD_FIDELITY_TOL_FRAC), float(PHYSICS_LOD_FIDELITY_TOL_FLOOR_M)),\n'
        '                             float(PHYSICS_LOD_FIDELITY_TOL_M)), 4),\n'
        '        "meshes": int((ray_class_of_mesh == _index).sum())}\n'
        'assert physics_class_fidelity_limits, "no labelled class reaches the reference mesh, so the per-class fidelity limits have nothing to be derived from and the study would fall back to the single scalar this revision replaced"\n'
        'print(f"per-class collider fidelity limits at {float(PHYSICS_LOD_FIDELITY_TOL_FRAC):.0%} of each class\'s bounding diagonal, "\n'
        '      f"floored at {PHYSICS_LOD_FIDELITY_TOL_FLOOR_M} m and capped at the {PHYSICS_LOD_FIDELITY_TOL_M} m whole-asset ceiling: "\n'
        '      + ", ".join(f"{_n} {_v[\'limit_m\']:.2f} m on a {_v[\'bounding_diagonal_m\']:.1f} m diagonal" for _n, _v in sorted(physics_class_fidelity_limits.items())))\n'
        'ray_bundle_path = DIR_AUDIT / "collider_ray_bundle.npz"')


# --------------------------------------------------------------------------- de-duplication and selection
def _selection(nb: Notebook) -> None:
    nb.sub(
        '        row["inside_prims"] = sorted(_inside_meshes.items(), key=lambda kv: -kv[1])',
        '        row["inside_prims"] = sorted(_inside_meshes.items(), key=lambda kv: -kv[1])\n'
        '        # A level is identified by the distances it produced, not by the name it was asked for. The\n'
        '        # previous revision ranked convexHull:255 against the authored hull and recommended switching\n'
        '        # between them on a 1.9 percent step-time difference, while their raw distance arrays were\n'
        '        # identical to the last bit: PhysX never needed more than 64 hull vertices on any mesh here, so\n'
        '        # raising the limit produced the same colliders under another name.\n'
        '        row["distance_digest"] = hashlib.sha256(collider_distance.tobytes()).hexdigest()[:16]\n'
        '        # Per class, against that class\'s own limit rather than against one number for the asset.\n'
        '        _class_rows = []\n'
        '        for _name, _limit in sorted(physics_class_fidelity_limits.items()):\n'
        '            _in_class = np.zeros(collider_distance.shape[0], dtype=bool)\n'
        '            _in_class[np.flatnonzero(both)] = ray_class_of_mesh[ray_reference_mesh[both]] == _class_index[_name]\n'
        '            _hits = int(_in_class.sum())\n'
        '            _judged = _hits >= int(PHYSICS_LOD_FIDELITY_TOL_MIN_HITS)\n'
        '            _p95 = float(np.quantile(np.abs(collider_distance[_in_class] - ray_reference_distance[_in_class]), 0.95)) if _hits else float("nan")\n'
        '            _class_rows.append({"class": _name, "hits": _hits, "distance_p95_m": round(_p95, 4) if _hits else None,\n'
        '                                "limit_m": _limit["limit_m"], "judged": _judged,\n'
        '                                "within": bool(_judged and _p95 <= _limit["limit_m"])})\n'
        '        row["per_class"] = _class_rows\n'
        '        row["classes_judged"] = sum(1 for c in _class_rows if c["judged"])\n'
        '        row["classes_over_limit"] = sorted(c["class"] for c in _class_rows if c["judged"] and not c["within"])')

    nb.sub(
        '                             and row.get("distance_p95_m", float("inf")) <= float(PHYSICS_LOD_FIDELITY_TOL_M)\n',
        '                             and row.get("distance_p95_m", float("inf")) <= float(PHYSICS_LOD_FIDELITY_TOL_M)\n'
        '                             and not row.get("classes_over_limit", ["unmeasured"])\n')

    nb.sub(
        'lod_df = dframe("lod", [{k: v for k, v in r.items() if k not in ("error", "inside_prims")} for r in lod_rows])',
        '# A level that reproduces another level exactly is that level. It stays in the table, because the identity\n'
        '# is a finding about this asset - no mesh on it needs more than the default 64 hull vertices - but it stops\n'
        '# being a candidate, so the selector cannot recommend a switch between two names for the same colliders on\n'
        '# the strength of timing noise between two runs of identical work.\n'
        '_by_digest = {}\n'
        'for _row in lod_rows:\n'
        '    _digest = _row.get("distance_digest")\n'
        '    if not _digest:\n'
        '        continue\n'
        '    _primary = _by_digest.get(_digest)\n'
        '    if _primary is None or (_row["authored"] and not _primary["authored"]):\n'
        '        if _primary is not None:\n'
        '            _primary["duplicate_of"] = _row["lod"]\n'
        '        _by_digest[_digest] = _row\n'
        '    else:\n'
        '        _row["duplicate_of"] = _primary["lod"]\n'
        'physics_lod_duplicates = [{"lod": r["lod"], "duplicate_of": r["duplicate_of"], "digest": r["distance_digest"]}\n'
        '                          for r in lod_rows if r.get("duplicate_of")]\n'
        'for _row in lod_rows:\n'
        '    if _row.get("duplicate_of"):\n'
        '        _row["selectable"] = False\n'
        'if physics_lod_duplicates:\n'
        '    print("collider levels that measured identically and are therefore not candidates against each other: "\n'
        '          + "; ".join(f"{d[\'lod\']} reproduces {d[\'duplicate_of\']} bit for bit (distance digest {d[\'digest\']})" for d in physics_lod_duplicates))\n'
        'lod_df = dframe("lod", [{k: v for k, v in r.items() if k not in ("error", "inside_prims", "per_class")} for r in lod_rows])')

    nb.sub(
        'assert _selectable, f"no collider level of detail meets the selection criteria (p95 hit-distance error under {PHYSICS_LOD_FIDELITY_TOL_M} m, hit agreement over {float(PHYSICS_LOD_HIT_AGREE_MIN):.0%}, enclosing on {float(PHYSICS_LOD_ENVELOPE_MIN):.0%} of shared hits); the physics asset has no defensible collider level and the numbers per level are in the table above"',
        'assert _selectable, f"no collider level of detail meets the selection criteria (p95 hit-distance error under {PHYSICS_LOD_FIDELITY_TOL_M} m overall and under each class\'s own limit {({k: v[\'limit_m\'] for k, v in physics_class_fidelity_limits.items()})}, hit agreement over {float(PHYSICS_LOD_HIT_AGREE_MIN):.0%}, enclosing on {float(PHYSICS_LOD_ENVELOPE_MIN):.0%} of shared hits); the physics asset has no defensible collider level and the numbers per level are in the table above"')

    nb.sub(
        '    "recommendation": physics_lod_recommendation, "hull_unsuited_prims": physics_hull_unsuited,',
        '    "recommendation": physics_lod_recommendation, "hull_unsuited_prims": physics_hull_unsuited,\n'
        '    "class_fidelity_limits": physics_class_fidelity_limits, "duplicate_levels": physics_lod_duplicates,\n'
        '    "per_class_fidelity": {r["lod"]: r.get("per_class", []) for r in lod_rows},\n'
        '    "device": physics_device_decision | {"runtime": physics_report.get("device"), "asserted": True},\n'
        '    "cook_time_note": ("cook times here are warm-cache figures: the container mounts PhysX\'s cooked-collision cache, so only "\n'
        '                       "the first run of a level pays the cold cost, measured at 318 s for 1,600 convex hulls. Both are "\n'
        '                       "reported because a fresh environment pays the cold one and a repeat run pays neither"),\n'
        '    "cook_s_cold_measured": PHYSICS_COOK_S_COLD_MEASURED,')
