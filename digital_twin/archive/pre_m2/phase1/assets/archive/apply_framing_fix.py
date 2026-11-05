"""One-shot edit: retire the stale zoom knob from the probe and give class views a measured framing autofit."""
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def get(i):
    return "".join(nb["cells"][i]["source"])


def sub(i, old, new, count=1):
    s = get(i)
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:70]!r}"
    nb["cells"][i]["source"] = s.replace(old, new).splitlines(keepends=True)


sub(4,
    'CAPTURE_WARMUP_UPDATES = knob("CAPTURE_WARMUP_UPDATES", 120, int)',
    'BASELINE_FRAME_MARGIN = knob("BASELINE_FRAME_MARGIN", 0.75, float, units="bounding-sphere fit factor", source_note="the probe reused RENDER_ZOOM, a tool knob counted in bbox diagonals, and stood off three fit distances: run 20260802T185814Z_test measured 0.58 percent occupancy, so the silhouette fills about 5 percent of its own sphere fit and the fit tightens to clear GATE_OCCUPANCY_MIN")\n'
    'CAPTURE_WARMUP_UPDATES = knob("CAPTURE_WARMUP_UPDATES", 120, int)')

sub(4,
    '                   "primary_mirror_segment:35:25:1.6;"\n'
    '                   "sunshield_layer:200:-25:1.4;"\n'
    '                   "spacecraft_bus:200:-10:2.2;"\n'
    '                   "instrument_housing:120:5:2.4;"\n'
    '                   "high_gain_antenna:250:15:2.6;"\n'
    '                   "truss:70:0:1.8",\n'
    '                   source_note="class:azimuth_deg:elevation_deg:fit_factor per view; angles chosen to place the named component unoccluded against the observatory geometry")',
    '                   "primary_mirror_segment:35:25:1.05;"\n'
    '                   "sunshield_layer:200:-25:1.05;"\n'
    '                   "spacecraft_bus:200:-10:1.05;"\n'
    '                   "instrument_housing:120:5:1.05;"\n'
    '                   "high_gain_antenna:250:15:1.05;"\n'
    '                   "truss:70:0:1.05",\n'
    '                   source_note="class:azimuth_deg:elevation_deg:starting_fit_factor per view; angles place the named component unoccluded against the observatory geometry, and the fit factor only seeds the measured autofit because a bounding sphere says nothing about how much frame a thin or distributed class covers")')

sub(4,
    'CLASS_VIEW_MOSAIC_COLS = knob("CLASS_VIEW_MOSAIC_COLS", 3, int, units="columns")',
    'CLASS_VIEW_MOSAIC_COLS = knob("CLASS_VIEW_MOSAIC_COLS", 3, int, units="columns")\n'
    'CLASS_VIEW_AUTOFIT_TARGET_FRAC = knob("CLASS_VIEW_AUTOFIT_TARGET_FRAC", round(CLASS_VIEW_MIN_TARGET_FRAC * 1.5, 4), float, units="fraction of frame", source_note="occupancy the autofit drives each class view towards, set above the floor so no view passes by a hair")\n'
    'CLASS_VIEW_AUTOFIT_ITERS = knob("CLASS_VIEW_AUTOFIT_ITERS", moded(4, 3), int, units="measure and correct cycles", source_note="each cycle costs one unsaved frame; the area correction is exact under an inverse-square law, so convergence takes one or two")\n'
    'CLASS_VIEW_AUTOFIT_MIN_SCALE = knob("CLASS_VIEW_AUTOFIT_MIN_SCALE", 0.3, float, units="fraction of the bounding-sphere fit distance", source_note="closest the autofit may pull the camera; the border-touch guard normally stops it first")')

sub(42, '"h_aperture_mm": CAM_H_APERTURE_MM, "frame_margin": RENDER_ZOOM,',
        '"h_aperture_mm": CAM_H_APERTURE_MM, "frame_margin": BASELINE_FRAME_MARGIN,')

sub(51, '"frame_margin": spec["fit"], "frame_on_paths": spec["paths"],',
        '"frame_margin": spec["fit"], "frame_on_paths": spec["paths"], "autofit_target_frac": CLASS_VIEW_AUTOFIT_TARGET_FRAC,')

sub(51, '    "rt_subframes": RENDER_RT_SUBFRAMES, "rt_antialiasing": RENDER_RT_ANTIALIASING,',
        '    "rt_subframes": RENDER_RT_SUBFRAMES, "rt_antialiasing": RENDER_RT_ANTIALIASING,\n'
        '    "autofit_iters": CLASS_VIEW_AUTOFIT_ITERS, "autofit_min_scale": CLASS_VIEW_AUTOFIT_MIN_SCALE,')

sub(50, '                 "pt_mode", "rt_mode", "max_asset_load_s", "rt_subframes", "rt_antialiasing"):',
        '                 "pt_mode", "rt_mode", "max_asset_load_s", "rt_subframes", "rt_antialiasing", "autofit_iters", "autofit_min_scale"):')

AUTOFIT = '''    # Measured framing autofit: a bounding-sphere fit leaves a thin or distributed class at a few percent of frame, so the camera
    # closes in until the class owns its target share of pixels, measured the way the visibility gate measures it, and stops as
    # soon as the class touches a frame border, so a tighter number is never bought by cropping the evidence.
    autofit_target = float(job.get("autofit_target_frac", 0.0))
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
sub(50, '    frames = int(job["frames"])\n', AUTOFIT + '    frames = int(job["frames"])\n')

sub(50, '"bound_radius_units": round(radius, 3), "frame_on_paths": frame_paths},',
        '"bound_radius_units": round(radius, 3), "frame_on_paths": frame_paths,\n'
        '                              "autofit": {"target_frac": autofit_target, "fit_distance_units": round(fit_distance, 3), "final_distance_units": round(distance, 3),\n'
        '                                          "measured_against": "instance-id segmentation pixels under the frame targets of this view", "iterations": autofit_trace}},')

p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("all edits applied; cells:", len(json.loads(p.read_text())["cells"]))
