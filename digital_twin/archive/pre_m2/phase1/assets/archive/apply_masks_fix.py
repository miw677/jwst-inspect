"""One-shot edit for review finding 9: segmentation-derived target and zone masks replace the green-dominant colour threshold, per-view thresholds ride one gate function, the validation views share the baseline's canonical preset, and every measured PNG gains a scene-linear EXR companion with colour metadata and a log-luminance histogram."""
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def sub(i, old, new, count=1):
    s = "".join(nb["cells"][i]["source"])
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:90]!r}"
    nb["cells"][i]["source"] = s.replace(old, new).splitlines(keepends=True)


# 1. Cell 4: per-view threshold sets and the histogram bin knob.
sub(4,
    'GATE_OVERLAY_OCCLUSION_MAX = knob("GATE_OVERLAY_OCCLUSION_MAX", 0.35, float, units="fraction of frame", source_note="zone-overlay pixels may not dominate the safety view")',
    'GATE_OVERLAY_OCCLUSION_MAX = knob("GATE_OVERLAY_OCCLUSION_MAX", 0.35, float, units="fraction of the subject", source_note="zone geometry may not occlude more than this share of the target subject in the safety view; measured on the zone-to-target intersection, never on a colour guess")\n'
    'GATE_VIEW_THRESHOLDS = json.loads(knob("GATE_VIEW_THRESHOLDS", \'{"safety_zone": {"occupancy_min": 0.02}}\', source_note="per-view overrides of the image-quality floors as JSON view to threshold map; the safety view frames the whole keep-out volume at margin times one plus the keep-out fraction, so its subject geometrically sits below the tight-framed baseline floor"))\n'
    'LINEAR_HIST_BINS = knob("LINEAR_HIST_BINS", 32, int, units="bins", source_note="log10-luminance histogram resolution stored beside every scene-linear EXR")')

# 2. Cell 42: gate function rewrite plus the shared mask and EXR helpers; the old function is located by span, not by transcription.
NEW_GATE = '''def image_quality_gates(png_path, target_mask=None, view="scientific_validation", zone_mask=None):
    """Score one rendered frame against its view family's image quality gates. The subject is the segmentation-derived target mask when one exists (falling back to non-background luminance only for views that render no overlay geometry), zone occlusion is measured only where zone geometry intersects the subject, and per-view floors come from GATE_VIEW_THRESHOLDS layered over the global defaults."""
    eff = {"occupancy_min": GATE_OCCUPANCY_MIN, "occupancy_max": GATE_OCCUPANCY_MAX, "lum_p50_min": GATE_LUM_P50_MIN,
           "shadow_clip_max": GATE_SHADOW_CLIP_MAX, "contrast_min": GATE_CONTRAST_MIN, "edge_density_min": GATE_EDGE_DENSITY_MIN,
           "sat_max": BASELINE_SAT_MAX, "edge_clip_max": BASELINE_EDGE_MAX, "overlay_occlusion_max": GATE_OVERLAY_OCCLUSION_MAX}
    eff.update(GATE_VIEW_THRESHOLDS.get(view, {}))
    arr = cp.asarray(plt.imread(str(png_path)))
    rgb = (arr[..., :3] * 255).astype(cp.uint8) if arr.dtype.kind == "f" else arr[..., :3]
    lum = rgb.max(axis=2).astype(cp.float32)
    nonbg = lum > BLACK_LEVEL
    subject = cp.asarray(target_mask).astype(bool) if target_mask is not None else nonbg
    zone = cp.asarray(zone_mask).astype(bool) if zone_mask is not None else None
    border = cp.zeros_like(nonbg)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    occupancy = float(subject.mean())
    subject_lum = lum[subject] if bool(subject.any()) else lum
    gy, gx = cp.gradient(lum)
    grad_mag = cp.sqrt(gx * gx + gy * gy)
    gates = {
        "view": view,
        "subject_source": "segmentation target mask" if target_mask is not None else "non-background luminance (no overlay geometry in this view)",
        "occupancy": occupancy,
        "lum_p05": float(cp.percentile(subject_lum, 5)), "lum_p50": float(cp.percentile(subject_lum, 50)), "lum_p95": float(cp.percentile(subject_lum, 95)),
        "shadow_clip_frac": float((subject_lum <= BLACK_LEVEL).mean()),
        "highlight_sat_frac": float((subject_lum >= SAT_LEVEL).mean()),
        "local_contrast": float(subject_lum.std()),
        "edge_density": float((grad_mag[subject] > GATE_EDGE_MAG_LEVEL).mean()) if bool(subject.any()) else 0.0,
        "frustum_margin_clip": float((nonbg & border).sum() / border.sum()),
        "zone_visibility_frac": float(zone.mean()) if zone is not None else 0.0,
        "overlay_frac": float((zone & subject).sum() / max(int(subject.sum()), 1)) if zone is not None else 0.0,
        "thresholds": dict(eff),
    }
    checks = {
        "occupancy_in_range": eff["occupancy_min"] <= occupancy <= eff["occupancy_max"],
        "median_luminance_floor": gates["lum_p50"] >= eff["lum_p50_min"],
        "shadow_clip_cap": gates["shadow_clip_frac"] <= eff["shadow_clip_max"],
        "highlight_sat_cap": gates["highlight_sat_frac"] <= eff["sat_max"],
        "local_contrast_floor": gates["local_contrast"] >= eff["contrast_min"],
        "edge_density_floor": gates["edge_density"] >= eff["edge_density_min"],
        "frustum_margin_cap": gates["frustum_margin_clip"] <= eff["edge_clip_max"],
    }
    if view == "safety_zone":
        checks["overlay_occlusion_cap"] = gates["overlay_frac"] <= eff["overlay_occlusion_max"]
    gates["checks"] = {k: bool(v) for k, v in checks.items()}
    gates["gates_ok"] = bool(all(checks.values()))
    return gates

def capture_masks(job_dir, frame=0):
    """Build the target and zone masks for one captured frame from its instance-id segmentation: zone pixels belong to overlay or safety-zone prims, target pixels are every other labeled prim, so occupancy and occlusion are measured on geometry identity rather than on colour."""
    seg_path = Path(job_dir) / f"instance_id_segmentation_f{frame:03d}.npy"
    info_path = Path(job_dir) / f"instance_id_segmentation_f{frame:03d}_info.json"
    if not seg_path.exists() or not info_path.exists():
        return None, None
    seg = np.load(seg_path)
    id_to_path = {int(k): v for k, v in json.loads(info_path.read_text()).get("idToLabels", {}).items() if str(k).isdigit()}
    zone_ids = [i for i, path in id_to_path.items() if path.startswith("/Overlay") or path.startswith("/World/SafetyZones")]
    target_ids = [i for i, path in id_to_path.items() if path.startswith("/") and i not in set(zone_ids)]
    target = np.isin(seg, target_ids) if target_ids else np.zeros(seg.shape[:2], dtype=bool)
    zone = np.isin(seg, zone_ids) if zone_ids else np.zeros(seg.shape[:2], dtype=bool)
    return target, zone

def write_linear_exr(linear_npy, exr_path, sources, spp, render_mode):
    """Write the scene-linear EXR companion of one measured PNG with explicit colour metadata and a log10-luminance histogram, so physical-lighting evidence never rests on an 8-bit display rendering alone."""
    linear = np.load(linear_npy)[..., :3].astype(np.float32)
    spec_out = oiio.ImageSpec(linear.shape[1], linear.shape[0], 3, "float")
    spec_out.attribute("oiio:ColorSpace", SWEEP_EXR_COLORSPACE)
    spec_out.attribute("jwst:run_id", RUN_ID)
    spec_out.attribute("jwst:spp", int(spp))
    spec_out.attribute("jwst:render_mode", render_mode)
    spec_out.attribute("jwst:transfer_function", "linear")
    spec_out.attribute("jwst:white_point", "D65, Rec709 primaries")
    spec_out.attribute("jwst:exposure", "1.0, no exposure applied")
    spec_out.attribute("jwst:tone_mapping", "none; the paired PNG carries the display transform")
    out_image = oiio.ImageOutput.create(str(exr_path))
    assert out_image is not None and out_image.open(str(exr_path), spec_out), f"could not open {exr_path} for writing: {oiio.geterror()}"
    assert out_image.write_image(linear), f"could not write {exr_path}: {out_image.geterror()}"
    out_image.close()
    record_artifact(exr_path, sources=list(sources), note="scene-linear companion of the measured PNG")
    lum = linear.mean(axis=2)
    hist, edges = np.histogram(np.log10(np.clip(lum, 1e-6, None)), bins=LINEAR_HIST_BINS)
    return {"exr": exr_path.name, "linear_mean": round(float(lum.mean()), 6), "linear_max": round(float(lum.max()), 4),
            "log10_luminance_histogram": {"counts": hist.tolist(), "bin_edges": [round(float(e), 4) for e in edges.tolist()]}}'''
s42 = "".join(nb["cells"][42]["source"])
i0 = s42.find("def image_quality_gates")
i1 = s42.find("\ndef ", i0 + 10)
assert i0 >= 0 and i1 > i0, "gate function span not found in cell 42"
nb["cells"][42]["source"] = (s42[:i0] + NEW_GATE + "\n" + s42[i1 + 1:]).splitlines(keepends=True)

# 3. Cell 42 probe: capture the linear buffer alongside the display frame.
sub(42,
    '''rp = rep.create.render_product("/World/_ProbeCam", (int(spec["width"]), int(spec["height"])))
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach([rp])''',
    '''rp = rep.create.render_product("/World/_ProbeCam", (int(spec["width"]), int(spec["height"])))
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach([rp])
hdr_annot = rep.AnnotatorRegistry.get_annotator("HdrColor")
hdr_annot.attach([rp])''')
sub(42,
    'Image.fromarray(first_frame[..., :3]).save(spec["out_png"])',
    'Image.fromarray(first_frame[..., :3]).save(spec["out_png"])\nnp.save(spec["out_png"] + ".linear.npy", np.asarray(hdr_annot.get_data()))')

# 4. Cell 42 host side: convert the probe's linear buffer and fold the report into the sidecar.
sub(42,
    '''    out_png = Path(record["out_png"])
    content = image_content_metrics(out_png)
    gates = image_quality_gates(out_png, view="scientific_validation")''',
    '''    out_png = Path(record["out_png"])
    content = image_content_metrics(out_png)
    gates = image_quality_gates(out_png, view="scientific_validation")
    probe_linear_npy = Path(str(out_png) + ".linear.npy")
    linear_report = write_linear_exr(probe_linear_npy, out_png.with_name(out_png.stem + "_linear.exr"), [CHECK_STAGES[stage_name]], RENDER_SPP, "PathTracing") if probe_linear_npy.exists() else {}''')

# The probe sidecar carries the linear companion.
sub(42,
    '"data": {**content, "quality_gates": gates, "gates_ok": gates["gates_ok"]}}, indent=2, default=str))',
    '"data": {**content, "quality_gates": gates, "gates_ok": gates["gates_ok"], "linear": linear_report}}, indent=2, default=str))')

# 5. Cell 51: canonical preset for the validation views, segmentation plus linear annotators, and the unoccluded reference pair for the safety view.
sub(51,
    '''    {"name": "material_plates", "view": "scientific_validation", "stage": str(CHECK_STAGES["material_check"]), "mode": "pt", "width": MOSAIC_W, "height": MOSAIC_H, "spp": MOSAIC_SPP,
     "frames": 1, "camera": {"orbit_start_deg": 15, "orbit_span_deg": 0, "elev_deg": 10}, "frame_margin": FRAME_MARGIN, "frame_on": "/World",
     "sun_dir": [math.cos(math.radians(15)) * math.cos(math.radians(10)), math.sin(math.radians(15)) * math.cos(math.radians(10)), math.sin(math.radians(10))],
     "annotators": ["rgb"], "apply_semantics": False},
    {"name": "semantic_view", "view": "semantic_debug", "stage": str(CHECK_STAGES["semantic_colors_model_a"]), "mode": "pt", "width": MOSAIC_W, "height": MOSAIC_H, "spp": MOSAIC_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN,
     "annotators": ["rgb"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY},
    {"name": "annotated_view", "view": "safety_zone", "stage": str(CHECK_STAGES["scene_check_model_a_annotated"]), "mode": "pt", "width": MOSAIC_W, "height": MOSAIC_H, "spp": MOSAIC_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN * (1.0 + ZONE_KEEP_OUT_MARGIN_FRAC),
     "annotators": ["rgb"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0},''',
    '''    {"name": "material_plates", "view": "scientific_validation", "stage": str(CHECK_STAGES["material_check"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": 15, "orbit_span_deg": 0, "elev_deg": 10}, "frame_margin": FRAME_MARGIN, "frame_on": "/World",
     "sun_dir": [math.cos(math.radians(15)) * math.cos(math.radians(10)), math.sin(math.radians(15)) * math.cos(math.radians(10)), math.sin(math.radians(10))],
     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False},
    {"name": "semantic_view", "view": "semantic_debug", "stage": str(CHECK_STAGES["semantic_colors_model_a"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN,
     "annotators": ["rgb", "instance_id_segmentation"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY},
    {"name": "annotated_view", "view": "safety_zone", "stage": str(CHECK_STAGES["scene_check_model_a_annotated"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN * (1.0 + ZONE_KEEP_OUT_MARGIN_FRAC),
     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0},
    {"name": "annotated_reference", "view": "scientific_validation", "stage": str(CHECK_STAGES["scene_check_model_a"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN * (1.0 + ZONE_KEEP_OUT_MARGIN_FRAC),
     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0},''')

# 6. Cell 53: masks replace the colour threshold; before-and-after overlay visibility; linear companions.
sub(53,
    '''# Material plates and the annotated safety view, each scored by its view family's image quality gates; the safety view additionally measures overlay occlusion via the green-dominant annotati''',
    '''# Material plates and the annotated safety view, each scored on segmentation-derived masks by its view family's gates; the safety view measures overlay occlusion only where zone geometry intersects the subject, the unoccluded reference pair measures how much target the overlay hides, and every measured PNG gets its scene-linear companion. The previous green-dominant colour threshold is gone: a greenish cast can no longer read as zone geometry''')
sub(53,
    '''plates_png = DIR_CAPTURE / "material_plates/rgb_f000.png"
plates_metrics = image_content_metrics(plates_png)
plates_gates = image_quality_gates(plates_png, view="scientific_validation")
material_render_ok = bool(plates_metrics["content_ok"] and plates_gates["gates_ok"])''',
    '''plates_png = DIR_CAPTURE / "material_plates/rgb_f000.png"
plates_target, plates_zone = capture_masks(DIR_CAPTURE / "material_plates")
assert plates_target is not None, "material plates captured no instance segmentation; the quality gates require a geometry-identity subject mask"
plates_metrics = image_content_metrics(plates_png)
plates_gates = image_quality_gates(plates_png, target_mask=plates_target, view="scientific_validation")
plates_linear = write_linear_exr(DIR_CAPTURE / "material_plates/HdrColor_f000.npy", DIR_CAPTURE / "material_plates/linear_f000.exr", [plates_png], RENDER_SPP, "PathTracing")
material_render_ok = bool(plates_metrics["content_ok"] and plates_gates["gates_ok"])''')
sub(53,
    '''annotated_png = DIR_CAPTURE / "annotated_view/rgb_f000.png"
annotated_arr = plt.imread(str(annotated_png))[..., :3]
overlay_mask_np = (annotated_arr[..., 1] > annotated_arr[..., 0] * 1.15) & (annotated_arr[..., 1] > annotated_arr[..., 2] * 1.15) & (annotated_arr[..., 1] > 0.08)
annotated_gates = image_quality_gates(annotated_png, view="safety_zone", overlay_mask=overlay_mask_np)
safety_view_ok = bool(annotated_gates["gates_ok"])''',
    '''annotated_png = DIR_CAPTURE / "annotated_view/rgb_f000.png"
annotated_arr = plt.imread(str(annotated_png))[..., :3]
annotated_target, annotated_zone = capture_masks(DIR_CAPTURE / "annotated_view")
assert annotated_target is not None and annotated_zone is not None, "the safety view captured no instance segmentation; overlay occlusion is never measured from colour"
reference_target, _ = capture_masks(DIR_CAPTURE / "annotated_reference")
assert reference_target is not None, "the unoccluded reference view captured no instance segmentation; the before-overlay visibility has no measurement"
annotated_gates = image_quality_gates(annotated_png, target_mask=annotated_target, view="safety_zone", zone_mask=annotated_zone)
annotated_linear = write_linear_exr(DIR_CAPTURE / "annotated_view/HdrColor_f000.npy", DIR_CAPTURE / "annotated_view/linear_f000.exr", [annotated_png], RENDER_SPP, "PathTracing")
target_visible_before = float(reference_target.mean())
target_visible_after = float(annotated_target.mean())
safety_view_ok = bool(annotated_gates["gates_ok"])''')

# Sidecars carry the new evidence.
s53 = "".join(nb["cells"][53]["source"])
old_plates_side = '"view": "scientif'
assert old_plates_side in s53
s53 = s53.replace(
    'atomic_write_text(Path(str(plates_png) + ".sidecar.json"), json.dumps({"figure": plates_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "view": "scientific_validation",',
    'atomic_write_text(Path(str(plates_png) + ".sidecar.json"), json.dumps({"figure": plates_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "view": "scientific_validation", "linear": plates_linear, "mask_source": "instance-id segmentation",')
s53 = s53.replace(
    'atomic_write_text(Path(str(annotated_png) + ".sidecar.json"), json.dumps({"figure": annotated_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "view": "sa',
    'atomic_write_text(Path(str(annotated_png) + ".sidecar.json"), json.dumps({"figure": annotated_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "linear": annotated_linear, "mask_source": "instance-id segmentation", "target_visible_before_overlay": round(target_visible_before, 5), "target_visible_after_overlay": round(target_visible_after, 5), "view": "sa')
s53 = s53.replace(
    '''axes2[1].set_title(f"Safety-zone view: axes, sun vector, zone shells as design hypotheses (overlay {annotated_gates['overlay_frac']:.2f} of frame, cap {GATE_OVERLAY_OCCLUSION_MAX})"''',
    '''axes2[1].set_title(f"Safety-zone view: zone occludes {annotated_gates['overlay_frac']:.2f} of the subject (cap {GATE_OVERLAY_OCCLUSION_MAX}); zones cover {annotated_gates['zone_visibility_frac']:.2f} of frame; target visible {target_visible_after:.3f} against {target_visible_before:.3f} unoccluded"''')
nb["cells"][53]["source"] = s53.splitlines(keepends=True)

# 7. Cell 54: the hero call uses the renamed parameter.
sub(54,
    'hero_gates = image_quality_gates(hero_path, mask=hero_mask_np, view="presentation")',
    'hero_gates = image_quality_gates(hero_path, target_mask=hero_mask_np, view="presentation")')

p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("finding 9 edits applied")
