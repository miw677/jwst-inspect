"""One-shot edit: choose each class view direction by measurement instead of by hand, and reuse one target measurement for both the direction search and the distance autofit."""
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def sub(i, old, new, count=1):
    s = "".join(nb["cells"][i]["source"])
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:70]!r}"
    nb["cells"][i]["source"] = s.replace(old, new).splitlines(keepends=True)


sub(4,
    'CLASS_VIEW_AUTOFIT_MIN_SCALE = knob("CLASS_VIEW_AUTOFIT_MIN_SCALE", 0.3, float, units="fraction of the bounding-sphere fit distance", source_note="closest the autofit may pull the camera; the border-touch guard normally stops it first")',
    'CLASS_VIEW_AUTOFIT_MIN_SCALE = knob("CLASS_VIEW_AUTOFIT_MIN_SCALE", 0.3, float, units="fraction of the bounding-sphere fit distance", source_note="closest the autofit may pull the camera; the border-touch guard normally stops it first")\n'
    'CLASS_VIEW_ANGLE_SEARCH = knob("CLASS_VIEW_ANGLE_SEARCH", "1", as_bool, source_note="a class hidden behind the structure cannot be rescued by any framing fit, so the view direction is chosen by measured visibility with the authored direction kept as a candidate")\n'
    'CLASS_VIEW_SEARCH_AZ_STEP_DEG = knob("CLASS_VIEW_SEARCH_AZ_STEP_DEG", 45.0, float, units="degrees", source_note="azimuth grid for the direction search; each candidate costs one unsaved frame")\n'
    'CLASS_VIEW_SEARCH_ELEVS_DEG = knob("CLASS_VIEW_SEARCH_ELEVS_DEG", "-30,0,30", source_note="elevations paired with every searched azimuth")')

sub(4,
    'source_note="class:azimuth_deg:elevation_deg:starting_fit_factor per view;',
    'source_note="class:seed_azimuth_deg:seed_elevation_deg:starting_fit_factor per view; the direction search may replace the seed and the direction actually used is recorded per view;')

sub(51, '"frame_on_paths": spec["paths"], "autofit_target_frac": CLASS_VIEW_AUTOFIT_TARGET_FRAC,',
        '"frame_on_paths": spec["paths"], "autofit_target_frac": CLASS_VIEW_AUTOFIT_TARGET_FRAC, "angle_search": CLASS_VIEW_ANGLE_SEARCH,')

sub(51, '    "autofit_iters": CLASS_VIEW_AUTOFIT_ITERS, "autofit_min_scale": CLASS_VIEW_AUTOFIT_MIN_SCALE,',
        '    "autofit_iters": CLASS_VIEW_AUTOFIT_ITERS, "autofit_min_scale": CLASS_VIEW_AUTOFIT_MIN_SCALE,\n'
        '    "angle_search_az_step_deg": CLASS_VIEW_SEARCH_AZ_STEP_DEG, "angle_search_elevs_deg": CLASS_VIEW_SEARCH_ELEVS_DEG,')

sub(50, '"rt_subframes", "rt_antialiasing", "autofit_iters", "autofit_min_scale"):',
        '"rt_subframes", "rt_antialiasing", "autofit_iters", "autofit_min_scale",\n'
        '                 "angle_search_az_step_deg", "angle_search_elevs_deg"):')

OLD_BLOCK = '''    autofit_target = float(job.get("autofit_target_frac", 0.0))
    fit_distance = distance
    autofit_trace = []
    if autofit_target > 0.0 and "instance_id_segmentation" in annots:
        last_good = distance
        for iteration in range(int(CFG["autofit_iters"])):
            place_camera(start)
            for _ in range(updates_between):
                sim.update()
            rep.orchestrator.step(rt_subframes=int(CFG["rt_subframes"]), delta_time=0.0, wait_for_render=True)
            rep.orchestrator.wait_until_complete()
            probe = annots["instance_id_segmentation"].get_data()
            seg = np.asarray(probe["data"])
            id_to_path = {int(k): v for k, v in probe.get("info", {}).get("idToLabels", {}).items() if str(k).isdigit()}
            target_ids = [i for i, path in id_to_path.items() if any(path == root or path.startswith(root + "/") for root in frame_paths)]
            mask = np.isin(seg, target_ids) if target_ids else np.zeros(seg.shape[:2], dtype=bool)
            frac = float(mask.mean())
            touches_border = bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())
            autofit_trace.append({"iteration": iteration, "distance_units": round(distance, 3), "target_frac": round(frac, 5), "touches_border": touches_border})
            print(f"capture {name} autofit {iteration}: distance {distance:.2f} puts {frac * 100:.2f} percent of frame on the target, border touch {touches_border}", flush=True)
            if touches_border:
                distance = last_good
                break
            if frac >= autofit_target or frac <= 0.0:
                break
            last_good = distance
            distance = max(distance * math.sqrt(frac / autofit_target), fit_distance * float(CFG["autofit_min_scale"]))
        cam.CreateClippingRangeAttr(Gf.Vec2f(max(distance * 1e-4, 0.01), float(distance * 20)))
'''

NEW_BLOCK = '''    autofit_target = float(job.get("autofit_target_frac", 0.0))
    fit_distance = distance
    autofit_trace = []
    angle_trace = []
    seed_az, seed_elev = start, elev
    measurable = autofit_target > 0.0 and "instance_id_segmentation" in annots

    def measure_target():
        """Render one unsaved frame and report the share of pixels the framed class owns and whether it reaches a frame border."""
        for _ in range(updates_between):
            sim.update()
        rep.orchestrator.step(rt_subframes=int(CFG["rt_subframes"]), delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        probe = annots["instance_id_segmentation"].get_data()
        seg = np.asarray(probe["data"])
        id_to_path = {int(k): v for k, v in probe.get("info", {}).get("idToLabels", {}).items() if str(k).isdigit()}
        target_ids = [i for i, path in id_to_path.items() if any(path == root or path.startswith(root + "/") for root in frame_paths)]
        mask = np.isin(seg, target_ids) if target_ids else np.zeros(seg.shape[:2], dtype=bool)
        return float(mask.mean()), bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())

    # A class sitting behind the structure that hides it cannot be rescued by any framing fit, so the direction comes from
    # measured visibility over a coarse grid, with the authored direction kept as a candidate so intent is never overruled by noise.
    if measurable and job.get("angle_search"):
        az_step = float(CFG["angle_search_az_step_deg"])
        elevs = [float(v) for v in str(CFG["angle_search_elevs_deg"]).split(",") if v.strip()]
        candidates = [(seed_az, seed_elev)] + [(i * az_step, el) for i in range(int(round(360.0 / az_step))) for el in elevs]
        best_az, best_elev, best_frac = seed_az, seed_elev, -1.0
        for az_c, elev_c in candidates:
            elev = elev_c
            place_camera(az_c)
            frac, touches_border = measure_target()
            angle_trace.append({"az_deg": round(az_c, 2), "elev_deg": round(elev_c, 2), "target_frac": round(frac, 5), "touches_border": touches_border})
            if frac > best_frac:
                best_az, best_elev, best_frac = az_c, elev_c, frac
        start, elev = best_az, best_elev
        print(f"capture {name} direction search over {len(candidates)} candidates: azimuth {best_az} elevation {best_elev} shows the most of the class at {best_frac * 100:.2f} percent of frame (seed direction {seed_az}/{seed_elev})", flush=True)

    if measurable:
        last_good = distance
        for iteration in range(int(CFG["autofit_iters"])):
            place_camera(start)
            frac, touches_border = measure_target()
            autofit_trace.append({"iteration": iteration, "distance_units": round(distance, 3), "target_frac": round(frac, 5), "touches_border": touches_border})
            print(f"capture {name} autofit {iteration}: distance {distance:.2f} puts {frac * 100:.2f} percent of frame on the target, border touch {touches_border}", flush=True)
            if touches_border:
                distance = last_good
                break
            if frac >= autofit_target or frac <= 0.0:
                break
            last_good = distance
            distance = max(distance * math.sqrt(frac / autofit_target), fit_distance * float(CFG["autofit_min_scale"]))
        cam.CreateClippingRangeAttr(Gf.Vec2f(max(distance * 1e-4, 0.01), float(distance * 20)))
'''

sub(50, OLD_BLOCK, NEW_BLOCK)

sub(50, '"autofit": {"target_frac": autofit_target, "fit_distance_units": round(fit_distance, 3), "final_distance_units": round(distance, 3),',
        '"az_deg": round(start, 2), "elev_deg": round(elev, 2), "seed_az_deg": round(seed_az, 2), "seed_elev_deg": round(seed_elev, 2), "direction_search": angle_trace,\n'
        '                              "autofit": {"target_frac": autofit_target, "fit_distance_units": round(fit_distance, 3), "final_distance_units": round(distance, 3),')

# The visibility gate must report the direction actually rendered, not the seed the knob carried in.
sub(52, '''        "class": spec["class"], "view": f"class_view_{spec['class']}", "az_deg": spec["az_deg"], "elev_deg": spec["elev_deg"],''',
        '''        "class": spec["class"], "view": f"class_view_{spec['class']}", "az_deg": view_camera.get("az_deg", spec["az_deg"]), "elev_deg": view_camera.get("elev_deg", spec["elev_deg"]),''')

sub(52, '''    seg = np.load(seg_npy)''',
        '''    view_camera = json.loads((job_dir / "frames_sidecar.json").read_text())["camera"] if (job_dir / "frames_sidecar.json").exists() else {}
    seg = np.load(seg_npy)''')

p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("angle search applied; cells:", len(json.loads(p.read_text())["cells"]))
