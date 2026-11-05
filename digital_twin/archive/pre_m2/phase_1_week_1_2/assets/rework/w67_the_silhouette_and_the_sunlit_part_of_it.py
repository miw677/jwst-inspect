"""w67: occupancy is measured on the geometry silhouette, and every luminance statistic on the sunlit part of it.

The image quality gates took their subject from the pixels above the black level whenever no mask was passed,
which is what the baseline probe frames did. In a scene lit by one sun against a sky eight decades darker, that
makes the subject the sunlit part of the subject: the observatory covers about a twenty-fifth of the baseline
frame in lit pixels and the occupancy floor is a twelfth, so a correctly exposed picture of a body whose far
side is in shadow reads as a body that is not there. The hero frame failed the same floor at 4.8 percent of the
frame and passes it at 8.5 when the silhouette is measured on geometry.

The other half is the reverse error. With a silhouette for a subject, a median over the whole of it is a median
over a body that is half black by construction, and no exposure passes a median floor of 18 levels. Every
luminance statistic therefore moves to the sunlit part of the silhouette: the median, the contrast, the edge
density and the saturation cap all describe what the sun actually lights, and a new floor on the sunlit
fraction is what says whether there is enough of that to judge.

Lit is decided in physical units, on the scene-linear buffer beside the frame, against the same radiance floor
the capture radiometry already uses for the same question (LIT_RADIANCE_FLOOR, 4.0057 W/m2/sr on this stage).
The floor is not optional: a gate that silently fell back to an 8-bit proxy would be answering a different
question from the one it reports, so a frame with no scene-linear companion fails the assertion instead. The
hero job gains the HdrColor annotator it needs to have one, and the latency probe grows a silhouette pass that
runs after every timed regime has ended, from its own render product, at the view its written frame used.

The shadow-clip cap leaves the check list and stays in the record. It asked what share of the subject is
crushed to black, which for a body in space is the share the sun does not reach, and the sunlit fraction floor
is that same measurement read from the side that can be judged.

The frustum margin moves to the silhouette for the same reason from the other direction. It asks whether the
subject runs off the edge of the frame, and it asked it of every pixel above the black level, which on the hero
composite is a star field: 94 percent of the border, against a cap of 2, on a subject whose silhouette touches
no border at all. That is the whole of the hero's current failure.
"""

KNOB_OLD = '''GATE_SHADOW_CLIP_MAX = knob("GATE_SHADOW_CLIP_MAX", 0.35, float, units="fraction of mask", source_note="mask pixels at or below BLACK_LEVEL")'''
KNOB_NEW = '''GATE_SHADOW_CLIP_MAX = knob("GATE_SHADOW_CLIP_MAX", 0.35, float, units="fraction of mask", source_note="mask pixels at or below BLACK_LEVEL; reported rather than gated since W67, because on a body in sunlight it measures the share the sun does not reach and GATE_LIT_FRACTION_MIN is that same share read from the side a gate can judge")
GATE_LIT_FRACTION_MIN = knob("GATE_LIT_FRACTION_MIN", 0.10, float, units="fraction of the subject", source_note="how much of the geometry silhouette must carry direct sunlight before the frame is evidence about materials or geometry. Lit is decided on the scene-linear buffer against LIT_RADIANCE_FLOOR, the same floor the capture radiometry uses. Measured on this asset: the unoccluded safety reference frame is 0.42 sunlit, the material plates 0.71, and the baseline probe frame 0.36, so a tenth is a floor every view that carries light clears and a shadowed-side view does not")'''

GATES_OLD = '''def image_quality_gates(png_path, target_mask=None, view="scientific_validation", zone_mask=None):
    """Score one rendered frame against its view family's image quality gates. The subject is the segmentation-derived target mask when one exists (falling back to non-background luminance only for views that render no overlay geometry), zone occlusion is measured only where zone geometry intersects the subject, and per-view floors come from GATE_VIEW_THRESHOLDS layered over the global defaults."""
    eff = {"occupancy_min": GATE_OCCUPANCY_MIN, "occupancy_max": GATE_OCCUPANCY_MAX, "lum_p50_min": GATE_LUM_P50_MIN,
           "shadow_clip_max": GATE_SHADOW_CLIP_MAX, "contrast_min": GATE_CONTRAST_MIN, "edge_density_min": GATE_EDGE_DENSITY_MIN,
           "sat_max": BASELINE_SAT_MAX, "edge_clip_max": BASELINE_EDGE_MAX, "overlay_occlusion_max": GATE_OVERLAY_OCCLUSION_MAX}
    eff.update(GATE_VIEW_THRESHOLDS.get(view, {}))
    frame_host = plt.imread(str(png_path))
    xp, ndi = dbackend("image quality gates", frame_host.size, op="percentile_stats")
    arr = xp.asarray(frame_host)
    rgb = (arr[..., :3] * 255).astype(xp.uint8) if arr.dtype.kind == "f" else arr[..., :3]
    lum = rgb.max(axis=2).astype(xp.float32)
    nonbg = lum > BLACK_LEVEL
    subject = xp.asarray(target_mask).astype(bool) if target_mask is not None else nonbg
    zone = xp.asarray(zone_mask).astype(bool) if zone_mask is not None else None
    border = xp.zeros_like(nonbg)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    occupancy = float(subject.mean())
    subject_lum = lum[subject] if bool(subject.any()) else lum
    gy, gx = xp.gradient(lum)
    grad_mag = xp.sqrt(gx * gx + gy * gy)
    gates = {
        "view": view,
        "subject_source": "segmentation target mask" if target_mask is not None else "non-background luminance (no overlay geometry in this view)",
        "occupancy": occupancy,
        "lum_p05": float(xp.percentile(subject_lum, 5)), "lum_p50": float(xp.percentile(subject_lum, 50)), "lum_p95": float(xp.percentile(subject_lum, 95)),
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
    return gates'''

GATES_NEW = '''def image_quality_gates(png_path, linear, target_mask=None, view="scientific_validation", zone_mask=None):
    """Score one rendered frame against its view family's image quality gates.

    The subject is the geometry silhouette: the segmentation mask of the prims under this view, or the pixels
    the renderer put geometry in. Occupancy is how much of the frame that silhouette covers, which is a framing
    question and has nothing to do with how much of it the sun reaches.

    Every luminance statistic is measured on the sunlit part of that silhouette instead of on all of it, because
    a body lit by one sun has a far side that is correctly black and a median over both sides is a median over
    an exposure no camera chose. Lit is decided in physical units on the scene-linear buffer of this same frame,
    against LIT_RADIANCE_FLOOR, the radiance the capture radiometry uses to answer the same question. How much
    of the silhouette is lit is itself a gate, so a shadowed-side view fails as a lighting-geometry finding
    rather than as a dozen derived statistics each falling short of its own floor.

    Zone occlusion is measured only where zone geometry intersects the subject, and per-view floors come from
    GATE_VIEW_THRESHOLDS layered over the global defaults."""
    eff = {"occupancy_min": GATE_OCCUPANCY_MIN, "occupancy_max": GATE_OCCUPANCY_MAX, "lum_p50_min": GATE_LUM_P50_MIN,
           "shadow_clip_max": GATE_SHADOW_CLIP_MAX, "contrast_min": GATE_CONTRAST_MIN, "edge_density_min": GATE_EDGE_DENSITY_MIN,
           "sat_max": BASELINE_SAT_MAX, "edge_clip_max": BASELINE_EDGE_MAX, "overlay_occlusion_max": GATE_OVERLAY_OCCLUSION_MAX,
           "lit_fraction_min": GATE_LIT_FRACTION_MIN}
    eff.update(GATE_VIEW_THRESHOLDS.get(view, {}))
    frame_host = plt.imread(str(png_path))
    linear_host = np.load(str(linear)) if isinstance(linear, (str, Path)) else np.asarray(linear)
    assert linear_host is not None and linear_host.size, (
        f"{Path(png_path).name} has no scene-linear companion, so whether a pixel carries sunlight could only be "
        f"guessed from its display value; the gates decide that in physical units against LIT_RADIANCE_FLOOR")
    assert linear_host.shape[:2] == frame_host.shape[:2], (
        f"{Path(png_path).name} is {frame_host.shape[:2]} and its scene-linear companion is {linear_host.shape[:2]}; "
        f"they are not the same frame")
    xp, ndi = dbackend("image quality gates", frame_host.size, op="percentile_stats")
    arr = xp.asarray(frame_host)
    rgb = (arr[..., :3] * 255).astype(xp.uint8) if arr.dtype.kind == "f" else arr[..., :3]
    lum = rgb.max(axis=2).astype(xp.float32)
    radiance = xp.asarray(linear_host)[..., :3].mean(axis=2)
    nonbg = lum > BLACK_LEVEL
    subject = xp.asarray(target_mask).astype(bool) if target_mask is not None else nonbg
    zone = xp.asarray(zone_mask).astype(bool) if zone_mask is not None else None
    border = xp.zeros_like(nonbg)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    occupancy = float(subject.mean())
    sunlit = subject & (radiance > float(LIT_RADIANCE_FLOOR))
    lit_fraction = float(int(sunlit.sum()) / max(int(subject.sum()), 1))
    # Where nothing is lit there is nothing to describe, so the statistics are reported over the silhouette and
    # the sunlit floor below is the check that fails. Reporting them over an empty selection would raise here
    # instead, and a dark frame is a finding rather than a crash.
    measured_on = sunlit if bool(sunlit.any()) else subject
    subject_lum = lum[measured_on] if bool(measured_on.any()) else lum
    gy, gx = xp.gradient(lum)
    grad_mag = xp.sqrt(gx * gx + gy * gy)
    gates = {
        "view": view,
        "subject_source": "segmentation silhouette" if target_mask is not None else "pixels the renderer put geometry in",
        "statistics_measured_on": "sunlit silhouette" if bool(sunlit.any()) else "whole silhouette (nothing in it is sunlit)",
        "occupancy": occupancy,
        "lit_fraction": lit_fraction,
        "lit_radiance_floor_w_m2_sr": float(LIT_RADIANCE_FLOOR),
        "lum_p05": float(xp.percentile(subject_lum, 5)), "lum_p50": float(xp.percentile(subject_lum, 50)), "lum_p95": float(xp.percentile(subject_lum, 95)),
        "shadow_clip_frac": float((lum[subject] <= BLACK_LEVEL).mean()) if bool(subject.any()) else 0.0,
        "highlight_sat_frac": float((subject_lum >= SAT_LEVEL).mean()),
        "local_contrast": float(subject_lum.std()),
        "edge_density": float((grad_mag[measured_on] > GATE_EDGE_MAG_LEVEL).mean()) if bool(measured_on.any()) else 0.0,
        "frustum_margin_clip": float((subject & border).sum() / border.sum()),
        "zone_visibility_frac": float(zone.mean()) if zone is not None else 0.0,
        "overlay_frac": float((zone & subject).sum() / max(int(subject.sum()), 1)) if zone is not None else 0.0,
        "thresholds": dict(eff),
    }
    checks = {
        "occupancy_in_range": eff["occupancy_min"] <= occupancy <= eff["occupancy_max"],
        "sunlit_fraction_floor": lit_fraction >= eff["lit_fraction_min"],
        "median_luminance_floor": gates["lum_p50"] >= eff["lum_p50_min"],
        "highlight_sat_cap": gates["highlight_sat_frac"] <= eff["sat_max"],
        "local_contrast_floor": gates["local_contrast"] >= eff["contrast_min"],
        "edge_density_floor": gates["edge_density"] >= eff["edge_density_min"],
        "frustum_margin_cap": gates["frustum_margin_clip"] <= eff["edge_clip_max"],
    }
    if view == "safety_zone":
        checks["overlay_occlusion_cap"] = gates["overlay_frac"] <= eff["overlay_occlusion_max"]
    gates["checks"] = {k: bool(v) for k, v in checks.items()}
    gates["gates_ok"] = bool(all(checks.values()))
    return gates'''

# The baseline probe frame: its silhouette comes from the pass the probe now runs after its timed regimes, and
# its scene-linear companion is the buffer the written frame was encoded from.
BASELINE_OLD = '''    out_png = Path(record["out_png"])
    content = image_content_metrics(out_png)
    gates = image_quality_gates(out_png, view="scientific_validation")
    probe_linear_npy = Path(str(out_png) + ".linear.npy")'''
BASELINE_NEW = '''    out_png = Path(record["out_png"])
    content = image_content_metrics(out_png)
    probe_linear_npy = Path(str(out_png) + ".linear.npy")
    probe_silhouette_npy = Path(str(out_png) + ".silhouette.npy")
    assert probe_silhouette_npy.exists(), (
        f"{out_png.name} has no silhouette beside it; the probe writes one from its own render product after every "
        f"timed regime has ended, and without it occupancy would be measured on the sunlit pixels again")
    gates = image_quality_gates(out_png, probe_linear_npy, target_mask=np.load(probe_silhouette_npy), view="scientific_validation")'''

PLATES_OLD = '''plates_gates = image_quality_gates(plates_png, target_mask=plates_target, view="scientific_validation")'''
PLATES_NEW = '''plates_gates = image_quality_gates(plates_png, DIR_CAPTURE / "material_plates/HdrColor_f000.npy", target_mask=plates_target, view="scientific_validation")'''

ANNOTATED_OLD = '''annotated_gates = image_quality_gates(annotated_png, target_mask=reference_target, view="safety_zone", zone_mask=zone_drawn)'''
ANNOTATED_NEW = '''annotated_gates = image_quality_gates(annotated_png, DIR_CAPTURE / "annotated_view/HdrColor_f000.npy", target_mask=reference_target, view="safety_zone", zone_mask=zone_drawn)'''

HERO_OLD = '''hero_gates = image_quality_gates(hero_path, target_mask=hero_mask_np, view="presentation")'''
HERO_NEW = '''hero_gates = image_quality_gates(hero_path, DIR_CAPTURE / "hero_scene_check_model_a/HdrColor_f000.npy", target_mask=hero_mask_np, view="presentation")'''

HERO_JOB_OLD = '''     "annotators": ["rgb", "semantic_segmentation"], "apply_semantics": True, "phase_angle_deg": None, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY},'''
HERO_JOB_NEW = '''     "annotators": ["rgb", "semantic_segmentation", "HdrColor"], "apply_semantics": True, "phase_angle_deg": None, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY},'''

# The probe's silhouette pass: after the determinism pair, so nothing it does can land in a timed regime.
PROBE_OLD = '''print(f"probe determinism pair {spec['stage']} {spec['kind']}: two renders of azimuth {waterfall_az:.1f} deg differ by {repeat_rms:.4f} of 255 levels root mean squared, digests {first_digest} and {repeat_digest}", flush=True)
'''
PROBE_NEW = '''print(f"probe determinism pair {spec['stage']} {spec['kind']}: two renders of azimuth {waterfall_az:.1f} deg differ by {repeat_rms:.4f} of 255 levels root mean squared, digests {first_digest} and {repeat_digest}", flush=True)

# Silhouette of the written frame, for the image quality gates. Which pixels hold geometry is a question about
# the stage rather than about the light, and it cannot be read off a rendered frame: the sky here is a star dome
# that is nowhere exactly black, and a surface the sun does not reach is. So it comes from an instance-id
# segmentation, on its own render product, at the azimuth the written frame used, after every timed regime has
# ended: the annotator this attaches is never read inside a measurement, and the product carrying it is created
# after the last one is destroyed.
drop_products(rp, (rgb_annot, hdr_annot))
sil_product = rep.create.render_product("/World/_ProbeCam", (int(spec["width"]), int(spec["height"])))
sil_annot = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
sil_annot.attach([sil_product])
place_camera(waterfall_az)
for _ in range(2):
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
sil_data = sil_annot.get_data()
sil_ids = np.asarray(sil_data["data"])
sil_labels = sil_data.get("info", {}).get("idToLabels", {})
geometry_ids = [int(k) for k, v in sil_labels.items() if str(k).isdigit() and str(v).startswith("/")]
assert geometry_ids, (
    f"the silhouette pass labelled no prim path, so the frame's geometry cannot be told from its sky; the "
    f"annotator returned {sorted(sil_labels.items())[:4]}")
silhouette = np.isin(sil_ids, geometry_ids)
np.save(spec["out_png"] + ".silhouette.npy", silhouette)
with open(spec["out_png"] + ".silhouette.json", "w") as handle:
    json.dump({"view_azimuth_deg": round(waterfall_az, 3), "annotator": "instance_id_segmentation",
               "prim_paths": len(geometry_ids), "covered_fraction": round(float(silhouette.mean()), 6),
               "note": "the geometry mask of the written frame, read after the timed regimes from a product created for it"}, handle, indent=2)
print(f"probe silhouette {spec['stage']} {spec['kind']}: {len(geometry_ids)} prim path(s) cover {silhouette.mean():.4f} of the frame at azimuth {waterfall_az:.1f} deg", flush=True)
sil_annot.detach()
sil_product.destroy()
'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(GATES_OLD, GATES_NEW)
    nbk.sub(BASELINE_OLD, BASELINE_NEW)
    nbk.sub(PLATES_OLD, PLATES_NEW)
    nbk.sub(ANNOTATED_OLD, ANNOTATED_NEW)
    nbk.sub(HERO_OLD, HERO_NEW)
    nbk.sub(HERO_JOB_OLD, HERO_JOB_NEW)
    nbk.sub(PROBE_OLD, PROBE_NEW)
