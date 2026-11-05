#!/usr/bin/env python3
"""W5: rebuild the samples-per-pixel quality study on an independent reference.

Closes P1-01. The study was circular: the highest measured sample count was also the reference, so the point that
mattered most was compared against itself and scored zero error by construction. The single number it reported was
a peak-normalised signal-to-noise ratio over the whole frame, which divides by the brightest pixel in the image
and averages the error over a frame that is mostly empty sky; 53 dB at 16 spp sat beside a root mean squared error
of 0.0205 against a mean linear signal of 0.00478, which is a four-fold error being reported as excellent.

What replaces it: an independent reference rendered above the measured ladder and repeated, so the reference has a
measured noise floor of its own; the sample counts of the ladder treated as measured points, including the one the
run renders at; errors taken on masked log luminance, where a unit is a ratio rather than a level, and reported
separately for highlights and shadows because the two converge at different rates; structural similarity; the
temporal variance across independent renders of one view, which is the noise the accumulation is supposed to be
removing; edge stability, which is what a geometry or a boundary claim depends on; several held-out cameras and
the material regimes visible in them; and a bootstrap over blocks and cameras, so the quality axis carries the
same kind of uncertainty the time axis already did.
"""
TITLE = "independent-reference spp quality study: masked log luminance, highlight and shadow, SSIM, temporal variance, edge stability"


# ---------------------------------------------------------------------------------------------- knobs
QUALITY_KNOBS = '''SWEEP_QUALITY_REFERENCE_SPP = knob("SWEEP_QUALITY_REFERENCE_SPP", moded(512, 64), int, units="samples per pixel", source_note="sample count of the independent reference the ladder is scored against. It has to sit above every measured count, because a reference that is also a measured point scores itself at zero error and makes the most important row of the study meaningless. 512 is where this build's own convergence measurement puts the residual an order of magnitude below the tightest bar in this section, and the reference's residual noise is measured rather than assumed by rendering it several times")
SWEEP_QUALITY_REFERENCE_REPEATS = knob("SWEEP_QUALITY_REFERENCE_REPEATS", moded(4, 2), int, units="renders", source_note="independent renders averaged into the reference. Averaging N of them divides the reference's own noise by the square root of N and, more importantly, measures it: the spread between the repeats is the noise floor below which no measured point's error can be believed, and the run asserts the convergence bar sits above it")
SWEEP_QUALITY_REPEATS = knob("SWEEP_QUALITY_REPEATS", moded(3, 2), int, units="renders", source_note="independent renders of each measured sample count at each camera in each block. Two things need more than one: the temporal variance, which is the frame-to-frame noise a sample count leaves behind and is the quantity a moving camera actually shows, and the error itself, which is a random variable at low sample counts")
SWEEP_QUALITY_CAMERAS = knob("SWEEP_QUALITY_CAMERAS", moded("held_out_a:118:24,held_out_b:214:-12,held_out_c:302:9", "held_out_a:118:24"), source_note="name:azimuth:elevation of the views the quality study is scored on, held out from the timed series so no quality frame can be a re-presentation of a frame the benchmark already rendered. Several of them because convergence is a property of what is in shot: a view filled with a smooth gold mirror converges at a different rate from one filled with a creased membrane, and one camera cannot say which the study measured. When the run holds a phase angle, the azimuth is the roll around the sun axis, so every camera is lit identically and only the aspect changes")
SWEEP_QUALITY_LOGLUM_TOL = knob("SWEEP_QUALITY_LOGLUM_TOL", 0.02, float, units="log10 radiance ratio", source_note="largest accepted root mean squared masked log-luminance error against the independent reference for a sample count to be called converged. 0.02 in log10 is 4.7 percent in radiance, which is below the smallest difference any measurement in this run draws a conclusion from; the metric is a ratio rather than a level, so it does not divide by the brightest pixel in the frame the way a peak signal-to-noise ratio does, and it is taken on the target mask rather than over a frame that is mostly empty sky")
SWEEP_QUALITY_HIGHLIGHT_PCT = knob("SWEEP_QUALITY_HIGHLIGHT_PCT", 95.0, float, units="percentile", source_note="percentile of the reference's masked luminance above which a pixel is scored as a highlight. Specular highlights on this asset carry most of the variance and converge last, so pooling them with the body would hide exactly the pixels a sample-count decision is about")
SWEEP_QUALITY_SHADOW_PCT = knob("SWEEP_QUALITY_SHADOW_PCT", 25.0, float, units="percentile", source_note="percentile of the reference's masked luminance below which a lit pixel is scored as a shadow. Indirect and grazing-angle pixels start with the fewest paths carrying energy, so they are the slowest to converge in relative terms even while their absolute error looks small")
SWEEP_QUALITY_SSIM_FLOOR = knob("SWEEP_QUALITY_SSIM_FLOOR", 0.98, float, source_note="masked structural similarity against the reference below which a sample count is not called converged. Structure is what a per-pixel error cannot see: a frame can carry a small mean error and still have its texture replaced by noise, and this is the term that catches that")
SWEEP_QUALITY_EDGE_FLOOR = knob("SWEEP_QUALITY_EDGE_FLOOR", 0.90, float, source_note="agreement between the log-luminance gradient magnitude of a measured frame and of the reference, on the target mask, below which a sample count is not called converged. Every geometric and boundary conclusion in this phase is read off an edge, so an edge that moves with the sample count is a measurement that moves with the sample count")
SWEEP_QUALITY_SSIM_WINDOW = knob("SWEEP_QUALITY_SSIM_WINDOW", 11, int, units="pixels", source_note="side of the uniform window the structural similarity map is computed over; 11 is the window of the original formulation and is kept so the number is comparable to published values")
SWEEP_QUALITY_EDGE_PCT = knob("SWEEP_QUALITY_EDGE_PCT", 90.0, float, units="percentile", source_note="percentile of the reference's masked gradient magnitude that defines an edge pixel for the intersection-over-union term reported beside the gradient agreement")
SWEEP_QUALITY_LOG_FLOOR_FRAC = knob("SWEEP_QUALITY_LOG_FLOOR_FRAC", 1e-3, float, source_note="fraction of the reference's own masked median radiance that becomes the floor of the log-luminance transform, which is three decades of dynamic range below the typical lit pixel. Deriving the floor from the frames rather than quoting one in W/m2/sr keeps the metric tied to the values the renderer writes, whose scale is set by the section 6 radiometric calibration; a hard-coded physical floor would become the wrong number the moment that calibration moved")
'''

RETIRED_PSNR = '''# Retired as a deciding metric: a peak-normalised signal-to-noise ratio divides the error by the brightest pixel
# in the frame and averages it over a frame that is mostly empty sky, which is how 16 spp came to be reported at
# 53 dB while carrying a four-fold error on the target. It is still computed and reported for continuity with the
# previous revision, and this knob is now only the label on that legacy row.
SWEEP_QUALITY_PSNR_FLOOR = knob("SWEEP_QUALITY_PSNR_FLOOR", 30.0, float, units="dB", source_note="retired as a deciding metric in this revision: peak-normalised signal-to-noise against a reference that was itself a measured point is both circular and insensitive to the target. The deciding bars are SWEEP_QUALITY_LOGLUM_TOL, SWEEP_QUALITY_SSIM_FLOOR and SWEEP_QUALITY_EDGE_FLOOR; this value is reported beside them so the two revisions can be compared")
'''


def _knobs(nbk):
    nbk.sub('''SWEEP_QUALITY_REFERENCE_SPP = knob("SWEEP_QUALITY_REFERENCE_SPP", 0, int, units="samples per pixel", source_note="sample count treated as ground truth on the quality axis; 0 means the highest measured count")
SWEEP_QUALITY_PSNR_FLOOR = knob("SWEEP_QUALITY_PSNR_FLOOR", 30.0, float, units="dB", source_note="peak signal to noise against the linear reference below which a sample count is reported as visually unconverged on the Pareto curve")''',
            QUALITY_KNOBS.rstrip("\n") + "\n" + RETIRED_PSNR.rstrip("\n"))
    # The reference has to sit above the ladder for the study to be a comparison rather than a tautology, and the
    # cameras have to parse into something the container can place a camera from.
    nbk.sub('''SWEEP_EXR_COLORSPACE = knob("SWEEP_EXR_COLORSPACE"''',
            '''assert SWEEP_QUALITY_REFERENCE_SPP > max(SWEEP_SPP_LIST), f"the quality reference renders at {SWEEP_QUALITY_REFERENCE_SPP} spp and the measured ladder goes to {max(SWEEP_SPP_LIST)}; a reference inside the ladder scores itself at zero error and the study would be comparing the most important sample count against itself"
SWEEP_QUALITY_CAMERA_LIST = [{"name": _n, "az_deg": float(_a), "elev_deg": float(_e)}
                             for _n, _a, _e in (_spec.split(":") for _spec in SWEEP_QUALITY_CAMERAS.split(",") if _spec.strip())]
assert SWEEP_QUALITY_CAMERA_LIST, f"SWEEP_QUALITY_CAMERAS parsed to no camera from {SWEEP_QUALITY_CAMERAS!r}; the quality study has no view to score"
SWEEP_EXR_COLORSPACE = knob("SWEEP_EXR_COLORSPACE"''')


# ---------------------------------------------------------------------------------------------- in-container
SWEEP_RESIDENCY = '''
def material_loading_state():
    """The settings that decide whether the frames this benchmark times contain their materials at all. Two of
    them are skip controls any config layer can set, and a renderer told to skip materials is fast and is not
    rendering the asset; the other two say material loading is synchronous with the hydra sync, which is what
    makes a delivered frame evidence that its materials finished compiling."""
    return {"skip_material_loading": bool(settings.get("/app/renderer/skipMaterialLoading")),
            "skip_material_loading_regex": settings.get("/app/renderer/skipMaterialLoadingRegex") or "",
            "allow_material_loading_regex": settings.get("/app/renderer/allowMaterialLoadingRegex") or "",
            "material_sync_loads": bool(settings.get("/rtx/hydra/materialSyncLoads")),
            "per_material_sync_loads": bool(settings.get("/rtx/hydra/perMaterialSyncLoads"))}

def stage_load_state():
    """Kit's own asset-streaming counters: what the stage is still fetching and what the renderer is still
    streaming in behind it."""
    message, loaded, total = ctx.get_stage_loading_status()
    return {"message": str(message), "files_loaded": int(loaded), "files_total": int(total),
            "assets_idle": int(loaded) == 0 and int(total) == 0}

def wait_for_residency():
    """The same stated residency conditions the latency probe uses, applied to the instrument that is the timing
    source of record. The old gate here exited on the first non-black pixel, which a stage whose materials are
    still compiling and whose textures are still streaming satisfies immediately, and this benchmark is the one
    whose numbers the run quotes. Two questions: is the frame complete, which at a held view shows up as
    consecutive frames identical byte for byte because this build re-presents a finished accumulation rather than
    re-rendering it; and has the cost stopped falling, which is a downward trend and not a spread, so it is
    checked between window medians rather than between single frames."""
    detail = {"materials": material_loading_state()}
    m = detail["materials"]
    assert not m["skip_material_loading"], "the renderer is configured to skip material loading, so the frames this benchmark would time do not contain the asset's materials"
    assert not m["skip_material_loading_regex"], f"a material-loading skip pattern is active ({m['skip_material_loading_regex']!r}); some of this asset's materials would be absent from every timed frame"
    assert not m["allow_material_loading_regex"], f"a material-loading allow pattern is active ({m['allow_material_loading_regex']!r}), so only the materials it matches would be present in a timed frame"
    assert m["material_sync_loads"], "material loading is not synchronous with the hydra sync on this build, so a delivered frame is not evidence that its materials finished compiling"

    window_n = int(spec["ready_stable_frames"])
    identical, last_digest, held_rows = 0, None, []
    for attempt in range(1, int(spec["ready_max_steps"]) + 1):
        step_s, frame, digest = fixed_view_render(base_az_deg)
        loads = stage_load_state()
        lit = bool(frame.size) and float(frame.max()) > 0.0
        identical = identical + 1 if (digest == last_digest and lit and loads["assets_idle"]) else 0
        last_digest = digest
        held_rows.append({"attempt": attempt, "step_s": round(step_s, 4), "digest": digest, "lit": lit,
                          "assets_idle": loads["assets_idle"], "files_total": loads["files_total"],
                          "consecutive_identical": identical})
        print(f"sweep block {block} residency attempt {attempt}: {step_s:.3f}s, digest {digest}, assets idle {loads['assets_idle']}, {identical} consecutive identical frame(s)", flush=True)
        if identical >= window_n - 1:
            break
    assert identical >= window_n - 1, f"the frame never stopped changing at a held view: {window_n} consecutive identical frames were required and the longest run in {len(held_rows)} attempt(s) was {max(r['consecutive_identical'] for r in held_rows) + 1}, with the last asset-streaming state {stage_load_state()}; something is still loading into every frame, so none of them is a render measurement"

    az, cost_rows, improvement = base_az_deg, [], None
    for attempt in range(1, int(spec["ready_max_steps"]) + 1):
        az += view_step_deg
        step_s, _, digest = render_frame(az)
        cost_rows.append({"attempt": attempt, "az_deg": round(az, 3), "frame_s": round(step_s, 5), "digest": digest})
        times = [r["frame_s"] for r in cost_rows]
        if len(times) >= 2 * window_n:
            recent = float(np.median(times[-window_n:]))
            earlier = float(np.median(times[-2 * window_n:-window_n]))
            improvement = (earlier - recent) / max(earlier, 1e-9)
            cost_rows[-1]["window_improvement"] = round(improvement, 4)
        print(f"sweep block {block} steady attempt {attempt}: {step_s:.3f}s at azimuth {az:.1f} deg" + (f", trailing window {improvement * 100:+.0f} percent against the one before it" if improvement is not None else ", collecting the first two windows"), flush=True)
        if improvement is not None and improvement <= float(spec["ready_frame_time_tol"]):
            break
    assert improvement is not None and improvement <= float(spec["ready_frame_time_tol"]), f"the frame cost never stopped falling: after {len(cost_rows)} advancing-view frame(s) the trailing {window_n}-frame window was still cheaper than the one before it by more than the {float(spec['ready_frame_time_tol']) * 100:.0f} percent band, so the renderer was still warming when timing would have started. Frame costs so far: {[r['frame_s'] for r in cost_rows]}"
    detail.update({"held_view": held_rows, "advancing_view": cost_rows, "assets": stage_load_state(),
                   "criterion": {"stable_frames": window_n, "frame_time_tolerance": float(spec["ready_frame_time_tol"]),
                                 "note": "identical digests at a held view and a window of advancing-view frames no cheaper than the window before it; the same conditions the latency probe applies, which is what lets the two instruments be required to agree"}})
    return az, detail

'''

QUALITY_PASS = '''
# ---------------------------------------------------------------------------------------------- quality pass
# The timing product goes first: it would otherwise keep rendering the same view into a second buffer beside every
# quality frame, which is a doubling of the pass's cost for pixels nothing reads.
for annot in annots.values():
    annot.detach()
rp.destroy()

# The quality axis, measured after every timing is finished so nothing here can affect a frame time. Each frame
# gets a render product created for it and destroyed after it: an annotator holds the buffer it last read and a
# product holds the accumulation it last finished, so a repeat that reused either would be handed the previous
# frame and would report a noise floor of exactly zero. Measured on this build, a freshly created product renders
# a new realisation of the same view while a repeated step at the same view returns the previous one byte for
# byte, which is why the reference repeats are independent renders and not repeated readbacks.
def make_quality_product():
    """One render product carrying the scene-linear buffer and the instance mask, for one quality frame."""
    product = rep.create.render_product("/World/_SweepCam", (int(spec["width"]), int(spec["height"])))
    quality_annots = {"HdrColor": rep.AnnotatorRegistry.get_annotator("HdrColor"),
                      "instance_id_segmentation": rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")}
    for annotator in quality_annots.values():
        annotator.attach([product])
    return product, quality_annots

def save_npy(path, array):
    """Write one array through a temporary name so a partial file can never be read as a finished one."""
    np.save(path + ".tmp.npy", array)
    os.replace(path + ".tmp.npy", path)
    return path

quality_points = [(int(s), int(spec["quality_repeats"]), "measured") for s in spec["quality_spp_list"]]
if block == int(spec["reference_block"]):
    quality_points.append((int(spec["quality_reference_spp"]), int(spec["quality_reference_repeats"]), "reference"))
quality_frames, quality_masks = [], {}
for camera in spec["quality_cameras"]:
    for spp, repeats, role in quality_points:
        for repeat in range(repeats):
            qp, qa = make_quality_product()
            apply_spp(spp)
            place_camera(float(camera["az_deg"]), float(camera["elev_deg"]))
            t_quality = time.time()
            rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
            rep.orchestrator.wait_until_complete()
            quality_s = time.time() - t_quality
            linear = np.asarray(qa["HdrColor"].get_data())
            assert linear.size and float(linear.max()) > 0.0, f"the scene-linear buffer came back empty for camera {camera['name']} at {spp} spp repeat {repeat}; a quality metric taken on a black frame would be meaningless"
            luminance = linear[..., :3].astype(np.float32).mean(axis=2)
            stem = f"{camera['name']}_spp{spp}_block{block}_r{repeat}"
            row = {"camera": camera["name"], "az_deg": float(camera["az_deg"]), "elev_deg": float(camera["elev_deg"]),
                   "spp": int(spp), "repeat": repeat, "role": role, "block": block, "render_s": round(quality_s, 4),
                   "luminance": save_npy(os.path.join(spec["quality_dir"], f"lum_{stem}.npy"), luminance),
                   "digest": hashlib.sha256(luminance.tobytes()).hexdigest()[:16],
                   "linear_mean": float(luminance.mean()), "linear_max": float(luminance.max()),
                   "product_generation": len(quality_frames) + 1}
            # The full-colour buffer is kept once per sample count, from the first camera, for the EXR companions;
            # every metric in this study is a luminance metric, and keeping four channels of every repeat would
            # multiply the float image volume by twelve for nothing.
            if repeat == 0 and camera is spec["quality_cameras"][0]:
                row["linear_rgb"] = save_npy(os.path.join(spec["quality_dir"], f"linear_{stem}.npy"), linear)
            if camera["name"] not in quality_masks:
                mask_data = qa["instance_id_segmentation"].get_data()
                ids = np.asarray(mask_data["data"] if isinstance(mask_data, dict) else mask_data)
                ids = ids[..., 0] if ids.ndim > 2 else ids
                id_to_path = {int(k): v for k, v in (mask_data.get("info", {}).get("idToLabels", {}) if isinstance(mask_data, dict) else {}).items() if str(k).isdigit()}
                mask_path = save_npy(os.path.join(spec["quality_dir"], f"instance_{camera['name']}_block{block}.npy"), ids.astype(np.int32))
                labels_path = os.path.join(spec["quality_dir"], f"instance_{camera['name']}_block{block}_labels.json")
                with open(labels_path + ".tmp", "w") as f:
                    json.dump(id_to_path, f)
                os.replace(labels_path + ".tmp", labels_path)
                quality_masks[camera["name"]] = {"instance_ids": mask_path, "id_to_path": labels_path,
                                                 "distinct_ids": int(len(np.unique(ids))), "spp_of_mask": int(spp)}
                print(f"sweep block {block} instance mask for camera {camera['name']}: {len(id_to_path)} labelled id(s) over {int(len(np.unique(ids)))} distinct id(s) in shot", flush=True)
            quality_frames.append(row)
            for annotator in qa.values():
                annotator.detach()
            qp.destroy()
            print(f"sweep block {block} quality frame {camera['name']} {role} {spp} spp repeat {repeat + 1}/{repeats} in {quality_s:.2f}s, mean linear {float(luminance.mean()):.6f}", flush=True)
_quality_digests = [r["digest"] for r in quality_frames]
assert len(set(_quality_digests)) == len(_quality_digests), f"{len(_quality_digests) - len(set(_quality_digests))} quality frame(s) returned pixels already seen, so those repeats are not independent renders and the temporal variance they feed would be zero by construction"
print(f"sweep block {block} quality pass: {len(quality_frames)} independent frame(s) over {len(spec['quality_cameras'])} camera(s) and {len(quality_points)} sample count(s), all distinct", flush=True)
'''


def _sweep_script(nbk):
    # Spec contract: the quality pass and the residency gate both arrive through the spec, and the retired
    # single-reference azimuth goes with the design it belonged to.
    nbk.sub('''                 "view_step_deg", "require_distinct_frames", "reference_az_deg", "calibration_spp", "calibration_away_deg", "calibration_subframes", "calibration_repeats", "out_dir"):''',
            '''                 "view_step_deg", "require_distinct_frames", "calibration_spp", "calibration_away_deg", "calibration_subframes", "calibration_repeats", "out_dir",
                 "ready_stable_frames", "ready_frame_time_tol", "quality_cameras", "quality_spp_list",
                 "quality_reference_spp", "quality_reference_repeats", "quality_repeats", "quality_dir"):''')

    # A camera the quality study can aim: elevation becomes an argument rather than a module-level constant, so
    # several held-out views can be scored inside one block.
    nbk.sub('''el = math.radians(float(spec["elev_deg"]))
cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()

def view_offset(az_deg):
    """Unit direction from the framing centre to the camera at this azimuth, on the constant-phase-angle cone
    around the sun when the spec asks for one, so every sample count is compared on an identically lit view."""
    if float(spec["phase_angle_deg"]) > 0:
        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])
    az = math.radians(az_deg)
    return Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)) if up == UsdGeom.Tokens.z else Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))

def place_camera(az_deg):
    """Point the camera at the framing centre from this azimuth, holding elevation, distance, and every optical parameter fixed."""
    cam_op.Set(Gf.Matrix4d().SetLookAt(center + view_offset(az_deg) * distance, center, upv).GetInverse())''',
            '''cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()

def view_offset(az_deg, elev_deg=None):
    """Unit direction from the framing centre to the camera at this azimuth, on the constant-phase-angle cone
    around the sun when the spec asks for one, so every sample count is compared on an identically lit view. On
    that cone the azimuth is the roll around the sun axis and the elevation has no meaning, which is exactly the
    property that lets the quality study score several cameras without changing the illumination between them."""
    if float(spec["phase_angle_deg"]) > 0:
        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])
    el = math.radians(float(spec["elev_deg"]) if elev_deg is None else float(elev_deg))
    az = math.radians(az_deg)
    return Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)) if up == UsdGeom.Tokens.z else Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))

def place_camera(az_deg, elev_deg=None):
    """Point the camera at the framing centre from this azimuth, holding distance and every optical parameter fixed."""
    cam_op.Set(Gf.Matrix4d().SetLookAt(center + view_offset(az_deg, elev_deg) * distance, center, upv).GetInverse())''')

    # The residency gate replaces the non-black readiness loop on the instrument the run quotes.
    nbk.sub('''def render_frame(az_deg):
    """Advance the view, render one frame, and return its wall clock with the digest of the pixels that came back. The path tracer stops once it reaches the configured total, so a step at an unchanged view re-presents the finished buffer instead of rendering; the digest is what proves which of the two happened."""
    place_camera(az_deg)
    t_frame = time.time()
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    elapsed = time.time() - t_frame
    data = np.asarray(annots["rgb"].get_data())
    return elapsed, data, hashlib.sha256(data.tobytes()).hexdigest()[:16] if data.size else "empty"
''',
            '''def fixed_view_render(az_deg):
    """Render at this view without moving from it, and return the wall clock, the scene-linear pixels and their
    digest. The residency gate needs the view held: at an unchanged view this build re-presents the finished
    accumulation, so an unchanged digest is evidence that nothing is still streaming or compiling into the frame
    and a changed one is evidence that something is."""
    place_camera(az_deg)
    t_frame = time.time()
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    elapsed = time.time() - t_frame
    data = np.asarray(annots["HdrColor"].get_data())[..., :3].astype(np.float32)
    return elapsed, data, hashlib.sha256(data.tobytes()).hexdigest()[:16] if data.size else "empty"

def render_frame(az_deg):
    """Advance the view, render one frame, and return its wall clock with the digest of the pixels that came back. The path tracer stops once it reaches the configured total, so a step at an unchanged view re-presents the finished buffer instead of rendering; the digest is what proves which of the two happened."""
    place_camera(az_deg)
    t_frame = time.time()
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    elapsed = time.time() - t_frame
    data = np.asarray(annots["rgb"].get_data())
    return elapsed, data, hashlib.sha256(data.tobytes()).hexdigest()[:16] if data.size else "empty"
''' + SWEEP_RESIDENCY.lstrip("\n"))

    nbk.sub('''apply_spp(order[0])
# Readiness gate. While geometry and materials are still streaming the renderer returns an all-black annotator buffer and reports no error at all, so readiness is a property of the pixels, not of a step count. Measured on this stage before this gate existed, the first sample count of every block rendered pure black, which made both its frame times and its linear reference describe an empty world. Each probe advances the view because an unchanged view re-presents whatever the buffer already holds.
t_init = time.time()
ready_steps, ready_max = 0, int(spec["ready_max_steps"])
probe_rgb, probe_hdr = np.zeros(0), np.zeros(0)
while ready_steps < ready_max:
    _, probe_rgb, _ = render_frame(base_az_deg + ready_steps * view_step_deg)
    probe_hdr = np.asarray(annots["HdrColor"].get_data())
    ready_steps += 1
    if probe_rgb.size and int(probe_rgb.max()) > 0 and probe_hdr.size and float(probe_hdr.max()) > 0.0:
        break
init_step_s = time.time() - t_init
assert probe_rgb.size and int(probe_rgb.max()) > 0 and probe_hdr.size and float(probe_hdr.max()) > 0.0, f"the colour buffer was still black after {ready_steps} readiness step(s) over {init_step_s:.1f}s; nothing timed against an unloaded scene is a render measurement"
assert init_step_s < float(spec["max_asset_load_s"]), f"initialisation took {init_step_s:.1f}s against a {spec['max_asset_load_s']}s asset-load ceiling; assets were still loading when timing began"
print(f"sweep block {block} renderer ready after {ready_steps} step(s) in {init_step_s:.1f}s, colour peak {int(probe_rgb.max())}, linear peak {float(probe_hdr.max()):.3f}", flush=True)''',
            '''apply_spp(order[0])
# Residency gate. The previous gate here exited on the first non-black pixel, which a stage whose materials are still compiling and whose textures are still streaming satisfies on its first frame; this benchmark is the run's timing source of record, so it holds to the same stated conditions the latency probe does. Kit's own streaming counters report nothing outstanding, material loading is confirmed synchronous and unskipped, consecutive frames at a held view come back identical, and a window of advancing-view frames is no cheaper than the window before it.
t_init = time.time()
ready_az, residency = wait_for_residency()
init_step_s = time.time() - t_init
ready_steps = len(residency["held_view"]) + len(residency["advancing_view"])
assert init_step_s < float(spec["max_asset_load_s"]), f"initialisation took {init_step_s:.1f}s against a {spec['max_asset_load_s']}s asset-load ceiling; assets were still loading when timing began"
print(f"sweep block {block} resident after {ready_steps} step(s) in {init_step_s:.1f}s: {len(residency['held_view'])} held-view frame(s) to an unchanged digest and {len(residency['advancing_view'])} advancing-view frame(s) to a cost that stopped falling", flush=True)''')

    # The per-sample-count reference frame inside the timing loop goes: it was the circular design itself.
    nbk.sub('''    if block == int(spec["reference_block"]):
        # One linear frame per sample count from the reference block: the quality axis of the Pareto curve has to be measured on linear data, not on tone-mapped bytes. Every reference is taken at the same azimuth so the sample-count comparison holds the view fixed, and the view is one the sweep never times, so no reference is read from a re-presented buffer.
        place_camera(float(spec["reference_az_deg"]))
        for _ in range(2):
            rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
            rep.orchestrator.wait_until_complete()
        linear = np.asarray(annots["HdrColor"].get_data())
        assert linear.size and float(linear.max()) > 0.0, f"the high dynamic range buffer read back empty at {spp} spp; the quality axis would compare a black frame"
        path = os.path.join(spec["out_dir"], f"linear_spp{spp}.npy")
        np.save(path + ".tmp.npy", linear)
        os.replace(path + ".tmp.npy", path)
        references[str(spp)] = {"path": path, "shape": list(linear.shape), "dtype": str(linear.dtype), "az_deg": float(spec["reference_az_deg"]),
                                "digest": hashlib.sha256(linear.tobytes()).hexdigest()[:16],
                                "min": float(linear.min()), "max": float(linear.max()), "mean": float(linear.mean())}
        print(f"sweep block {block} linear reference for spp {spp}: {linear.shape} {linear.dtype} range {linear.min():.4f} to {linear.max():.4f} at azimuth {float(spec['reference_az_deg']):.1f} deg", flush=True)
    view_az += view_step_deg''',
            '''    view_az += view_step_deg''')
    nbk.sub('''rows, setting_rows, references = [], [], {}''', '''rows, setting_rows = [], []''')

    # The quality pass lands after the timing loop and before the process tears its product down.
    nbk.sub('''for annot in annots.values():
    annot.detach()
rp.destroy()
record = {''',
            QUALITY_PASS.strip("\n") + '''

record = {''')

    nbk.sub('''    "linear_references": references, "calibration": calibration, "rows": rows, "setting_rows": setting_rows,''',
            '''    "quality_frames": quality_frames, "quality_masks": quality_masks,
    "quality_design": {"cameras": spec["quality_cameras"], "measured_spp": spec["quality_spp_list"],
                       "reference_spp": int(spec["quality_reference_spp"]), "reference_repeats": int(spec["quality_reference_repeats"]),
                       "repeats_per_measured_point": int(spec["quality_repeats"]),
                       "independence": "one render product created and destroyed per frame, which on this build produces an independent realisation of the view; a repeated step at an unchanged view returns the previous frame byte for byte and would report a noise floor of zero"},
    "residency": residency, "calibration": calibration, "rows": rows, "setting_rows": setting_rows,''')


def _spec(nbk):
    nbk.sub('''    "reference_az_deg": HERO_AZ_DEG - RENDER_VIEW_STEP_DEG * (SWEEP_FRAMES + SWEEP_WARMUP_FRAMES + 2) * len(SWEEP_SPP_LIST),''',
            '''    "ready_stable_frames": RENDER_READY_STABLE_FRAMES, "ready_frame_time_tol": RENDER_READY_FRAME_TIME_TOL,
    "quality_cameras": SWEEP_QUALITY_CAMERA_LIST, "quality_spp_list": SWEEP_SPP_LIST,
    "quality_reference_spp": SWEEP_QUALITY_REFERENCE_SPP, "quality_reference_repeats": SWEEP_QUALITY_REFERENCE_REPEATS,
    "quality_repeats": SWEEP_QUALITY_REPEATS, "quality_dir": str(DIR_SWEEP_QUALITY),''')
    nbk.sub('''DIR_SWEEP = DIR_CAPTURE / "sweep_blocks"
DIR_SWEEP.mkdir(parents=True, exist_ok=True)''',
            '''DIR_SWEEP = DIR_CAPTURE / "sweep_blocks"
DIR_SWEEP.mkdir(parents=True, exist_ok=True)
# The quality frames are shared across blocks and devices on purpose: the study resamples over blocks and cameras,
# so every block's frames have to sit in one place the analysis can enumerate.
DIR_SWEEP_QUALITY = DIR_SWEEP / "quality"
DIR_SWEEP_QUALITY.mkdir(parents=True, exist_ok=True)''')
    nbk.sub('''    device_spec = dict(sweep_spec)
    device_spec["out_dir"] = str(DIR_SWEEP / f"device{device_index}")''',
            '''    device_spec = dict(sweep_spec)
    device_spec["out_dir"] = str(DIR_SWEEP / f"device{device_index}")
    device_spec["quality_dir"] = str(DIR_SWEEP_QUALITY / f"device{device_index}")
    Path(device_spec["quality_dir"]).mkdir(parents=True, exist_ok=True)''')
    nbk.sub('''note(f"spp sweep: independent blocked Kit processes per device over the spp ladder {SWEEP_SPP_LIST} ({SWEEP_FRAMES} frame(s) per spp per block); thermal settling between blocks can hold a device quiet for a while, and each child streams its own progress here")''',
            '''note(f"spp sweep: independent blocked Kit processes per device over the spp ladder {SWEEP_SPP_LIST} ({SWEEP_FRAMES} frame(s) per spp per block); thermal settling between blocks can hold a device quiet for a while, and each child streams its own progress here")
note(f"spp quality study: an independent {SWEEP_QUALITY_REFERENCE_SPP} spp reference repeated {SWEEP_QUALITY_REFERENCE_REPEATS} time(s) above the measured ladder, scored on {len(SWEEP_QUALITY_CAMERA_LIST)} held-out camera(s) with {SWEEP_QUALITY_REPEATS} independent render(s) per measured point per block, so the quality axis carries a noise floor and a confidence interval instead of one peak-normalised number")''')
    nbk.sub('''print("9.2.5 Blocked Sweep Launcher: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['DIR_SWEEP', 'sweep_spec']) + " (and 0 more binding(s))")''',
            '''print("9.2.5 Blocked Sweep Launcher: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['DIR_SWEEP', 'DIR_SWEEP_QUALITY', 'sweep_spec']) + " (and 0 more binding(s))")''')


# ---------------------------------------------------------------------------------------------- shared SSIM
def _ssim_shared(nbk):
    # One structural-similarity definition for the whole notebook. It lived inside the triptych cell, which runs
    # after the quality study that needs it.
    nbk.sub('''def image_content_metrics(png_path):''',
            '''def ssim_map(a, b, window):
    """Windowed structural similarity map for two single-channel images already scaled into the 0 to 1 range.

    Shared by the samples-per-pixel quality study and the regression triptychs so both report the same quantity.
    The 0.01 and 0.03 stability constants are the definitions from Wang et al. 2004, not experiment knobs."""
    c1, c2 = (0.01) ** 2, (0.03) ** 2
    mu_a = cndi.uniform_filter(a, window)
    mu_b = cndi.uniform_filter(b, window)
    var_a = cndi.uniform_filter(a * a, window) - mu_a**2
    var_b = cndi.uniform_filter(b * b, window) - mu_b**2
    cov = cndi.uniform_filter(a * b, window) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))

def image_content_metrics(png_path):''')
    nbk.sub('''def ssim_map(a, b, window):
    """Compute a windowed SSIM map on the GPU for two grayscale images in the 0 to 1 range."""
    # 0.01 and 0.03 are the standard SSIM stability constants from Wang et al. 2004: formula definitions, not experiment knobs.
    c1, c2 = (0.01) ** 2, (0.03) ** 2
    mu_a = cndi.uniform_filter(a, window)
    mu_b = cndi.uniform_filter(b, window)
    var_a = cndi.uniform_filter(a * a, window) - mu_a**2
    var_b = cndi.uniform_filter(b * b, window) - mu_b**2
    cov = cndi.uniform_filter(a * b, window) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))

def triptych''', '''def triptych''')


# ---------------------------------------------------------------------------------------------- analysis
QUALITY_ANALYSIS = '''%%step_checkpoint render_sweep middle
# Quality axis, rebuilt. Every frame it reads is an independent render at a held-out camera, the reference sits
# above the measured ladder and carries its own measured noise floor, and the sample count this run renders at is
# a measured point like any other rather than the thing everything else is compared against.
reference_spp = SWEEP_QUALITY_REFERENCE_SPP
quality_frame_rows = [{**f, "device_uuid": b["device"]["uuid"], "device_name": b["device"]["name"],
                       "block_key": f"{b['device']['uuid']}#{b['block']}"}
                      for b in sweep_block_records for f in b.get("quality_frames", [])]
assert quality_frame_rows, "no block saved a quality frame; the samples-per-pixel study has no data on its quality axis"
quality_cameras = sorted({r["camera"] for r in quality_frame_rows})
_reference_rows = [r for r in quality_frame_rows if r["role"] == "reference"]
assert _reference_rows, f"no block rendered the {reference_spp} spp reference; the ladder would have nothing independent to be scored against"
_missing_ref_cameras = [c for c in quality_cameras if not any(r["camera"] == c for r in _reference_rows)]
assert not _missing_ref_cameras, f"camera(s) {_missing_ref_cameras} carry measured frames but no reference frame, so nothing on them could be scored"

def load_luminance(path):
    """One scene-linear luminance frame on the device, as the quality pass wrote it."""
    return cp.asarray(np.load(str(path))).astype(cp.float32)

def gradient_magnitude(frame):
    """Sobel gradient magnitude of the log-luminance frame: the quantity every edge in this phase is read off."""
    return cp.hypot(cndi.sobel(frame, axis=0), cndi.sobel(frame, axis=1))

# What counts as target is decided by the instance segmentation the quality pass wrote beside every camera, not by
# a brightness threshold: the observatory occupies a minority of each frame, and a study that averages its error
# over the empty sky around it reports the sky. The masks are loaded first because the log floor is derived from
# what is inside them.
quality_instance_ids, quality_target = {}, {}
for camera in quality_cameras:
    _masks = next((b["quality_masks"][camera] for b in sweep_block_records if camera in b.get("quality_masks", {})), None)
    assert _masks is not None, f"camera {camera} carries quality frames but no instance mask, so the study has no way to say which pixels are the target rather than the sky behind it"
    quality_instance_ids[camera] = cp.asarray(np.load(_masks["instance_ids"]))
    quality_target[camera] = quality_instance_ids[camera] > 0
    assert bool(quality_target[camera].any()), f"the instance mask for camera {camera} labels no pixel; the view is empty and nothing in it could be scored"

# The reference per camera: the mean of its independent repeats, plus the spread between them, which is the noise
# floor no measured point's error can be believed below.
quality_reference_mean = {}
for camera in quality_cameras:
    _repeats = sorted([r for r in _reference_rows if r["camera"] == camera], key=lambda r: (r["block_key"], r["repeat"]))
    quality_reference_mean[camera] = (cp.stack([load_luminance(r["luminance"]) for r in _repeats]), _repeats)

# The log floor, from the data rather than from a physical constant. The renderer writes scene-linear values whose
# scale is set by the radiometric calibration of section 6, so a floor quoted in W/m2/sr would silently become the
# wrong number if that calibration moved; a floor a fixed number of decades below the reference's own masked median
# is the same statement in units the frames actually carry. Three decades covers every lit pixel on this asset and
# keeps an unlit one finite instead of dividing by it.
_quality_medians = {c: float(cp.median(stack.mean(axis=0)[quality_target[c]])) for c, (stack, _) in quality_reference_mean.items()}
_log_eps = float(np.median(list(_quality_medians.values()))) * float(SWEEP_QUALITY_LOG_FLOOR_FRAC)
assert _log_eps > 0.0, f"the reference frames are black inside the instance mask on every camera (masked medians {_quality_medians}); either the lighting did not take in the sweep process or the mask and the frame disagree about which pixels are which"

def log_luminance(frame):
    """Log10 radiance in decades above the run's log floor, so an unlit pixel contributes a finite value. A log
    scale is the scale a sample count acts on: doubling the paths halves a variance, and an error expressed as a
    ratio means the same thing on a mirror highlight and on a shadowed membrane, which a difference in levels does
    not."""
    return cp.log10(cp.clip(frame, _log_eps, None) / _log_eps)

quality_reference = {}
for camera in quality_cameras:
    stack, repeats = quality_reference_mean[camera]
    mean_frame = stack.mean(axis=0)
    mask = quality_target[camera] & (mean_frame > _log_eps)
    assert bool(mask.any()), f"the {reference_spp} spp reference for camera {camera} carries no labelled pixel above the log floor {_log_eps:.3g}; the target in this view is unlit and convergence on it is not defined"
    ref_log = log_luminance(mean_frame)
    per_repeat_error = [float(cp.sqrt(((log_luminance(stack[i]) - ref_log)[mask] ** 2).mean())) for i in range(stack.shape[0])]
    self_error = float(np.mean(per_repeat_error))
    quality_reference[camera] = {
        "frames": len(repeats), "blocks": sorted({r["block_key"] for r in repeats}), "spp": reference_spp,
        "mask_source": "instance segmentation of the labelled assemblies, intersected with the reference pixels above the log floor",
        "mask_pixel_frac": float(mask.mean()), "mask_pixels": int(mask.sum()),
        "labelled_pixel_frac": float(quality_target[camera].mean()), "log_floor": _log_eps,
        "linear_mean": float(mean_frame[mask].mean()), "linear_p50": float(cp.percentile(mean_frame[mask], 50)),
        "linear_p95": float(cp.percentile(mean_frame[mask], float(SWEEP_QUALITY_HIGHLIGHT_PCT))),
        "self_error_loglum_rmse": round(self_error, 5),
        "mean_error_loglum_rmse": round(self_error / math.sqrt(len(repeats)), 5),
        "per_repeat_error": [round(e, 5) for e in per_repeat_error],
        "note": "the reference is the mean of its independent repeats; self_error is how far one repeat sits from that mean and mean_error is that divided by the root of the repeat count, which is the resolution of this instrument",
        "_mean": mean_frame, "_log": ref_log, "_mask": mask,
        "_grad": gradient_magnitude(ref_log),
    }

# Every measured frame against its camera's reference. Five families of metric, because a sample count converges
# at different rates in different parts of one frame and a single number cannot say which part is still noisy.
quality_rows = []
for row in sorted(quality_frame_rows, key=lambda r: (r["camera"], r["spp"], r["block_key"], r["repeat"])):
    reference = quality_reference[row["camera"]]
    mask, ref_log, ref_mean, ref_grad = reference["_mask"], reference["_log"], reference["_mean"], reference["_grad"]
    frame = load_luminance(row["luminance"])
    frame_log = log_luminance(frame)
    error = (frame_log - ref_log)[mask]
    ref_masked = ref_mean[mask]
    hi = ref_masked >= cp.percentile(ref_masked, float(SWEEP_QUALITY_HIGHLIGHT_PCT))
    lo = ref_masked <= cp.percentile(ref_masked, float(SWEEP_QUALITY_SHADOW_PCT))
    # Structural similarity is computed on log luminance normalised by the reference's own range, so the number
    # describes structure rather than the exposure the two frames happen to share.
    _span = float(cp.percentile(ref_log[mask], 99.5)) or 1.0
    ssim = ssim_map(cp.clip(frame_log / _span, 0.0, 1.0), cp.clip(ref_log / _span, 0.0, 1.0), int(SWEEP_QUALITY_SSIM_WINDOW))
    grad = gradient_magnitude(frame_log)
    grad_ref_masked = ref_grad[mask]
    _grad_rms = float(cp.sqrt((grad_ref_masked ** 2).mean()))
    edge_threshold = float(cp.percentile(grad_ref_masked, float(SWEEP_QUALITY_EDGE_PCT)))
    edge_ref, edge_now = ref_grad > edge_threshold, grad > edge_threshold
    _union = float((edge_ref | edge_now)[mask].sum())
    quality_rows.append({
        "camera": row["camera"], "spp": int(row["spp"]), "role": row["role"], "block_key": row["block_key"],
        "device_name": row["device_name"], "repeat": int(row["repeat"]),
        "loglum_rmse": round(float(cp.sqrt((error ** 2).mean())), 5),
        "loglum_p95_abs": round(float(cp.percentile(cp.abs(error), 95)), 5),
        "loglum_bias": round(float(error.mean()), 5),
        "highlight_rmse": round(float(cp.sqrt((error[hi] ** 2).mean())), 5),
        "shadow_rmse": round(float(cp.sqrt((error[lo] ** 2).mean())), 5),
        "ssim": round(float(ssim[mask].mean()), 5),
        "edge_agreement": round(float(1.0 - float(cp.sqrt(((grad - ref_grad)[mask] ** 2).mean())) / max(_grad_rms, 1e-9)), 5),
        "edge_iou": round(float((edge_ref & edge_now)[mask].sum() / _union) if _union else float("nan"), 5),
        "linear_mean": round(float(frame[mask].mean()), 6),
        # Reported for continuity with the previous revision, which decided on this number alone.
        "psnr_db": round(float(10.0 * math.log10(float(ref_mean.max()) ** 2 / max(float(((frame - ref_mean)[mask] ** 2).mean()), 1e-30))), 2),
    })
quality_frame_df = cudf.DataFrame(quality_rows)

# Cells are block-and-camera pairs, which is the unit the study resamples: two repeats inside one block at one
# camera share that block's thermal state, its shader cache and its view, so resampling repeats would describe
# the repeats and not the renderer.
_rng_quality = np.random.RandomState(GLOBAL_SEED + 5)
_ci_lo, _ci_hi = (100.0 - SWEEP_CI_PCT) / 2.0, 100.0 - (100.0 - SWEEP_CI_PCT) / 2.0
_metric_names = ["loglum_rmse", "highlight_rmse", "shadow_rmse", "ssim", "edge_agreement", "edge_iou", "loglum_p95_abs", "psnr_db"]
quality_spp_rows = []
for spp_value in sorted({r["spp"] for r in quality_rows if r["role"] == "measured"}):
    at_spp = [r for r in quality_rows if r["spp"] == spp_value]
    cells = sorted({(r["block_key"], r["camera"]) for r in at_spp})
    cell_medians = {m: np.array([float(np.median([r[m] for r in at_spp if (r["block_key"], r["camera"]) == cell])) for cell in cells]) for m in _metric_names}
    draws = _rng_quality.randint(0, len(cells), size=(SWEEP_BOOTSTRAP_B, len(cells)))
    stats = {"spp": int(spp_value), "frames": len(at_spp), "cells": len(cells),
             "cameras": len({c for _, c in cells}), "blocks": len({b for b, _ in cells})}
    for metric in _metric_names:
        boot = np.median(cell_medians[metric][draws], axis=1)
        stats[metric] = round(float(np.median(cell_medians[metric])), 5)
        stats[f"{metric}_ci_lo"] = round(float(np.percentile(boot, _ci_lo)), 5)
        stats[f"{metric}_ci_hi"] = round(float(np.percentile(boot, _ci_hi)), 5)
    # Temporal variance: the spread between independent renders of one view inside one cell, which is the noise a
    # sample count leaves behind and the thing a moving camera shows as crawl. It is a property of the sample
    # count, not of the difference from the reference, so it is measured on the frames themselves.
    temporal = []
    for block_key, camera in cells:
        repeats = [r for r in quality_frame_rows if r["spp"] == spp_value and r["block_key"] == block_key and r["camera"] == camera]
        if len(repeats) < 2:
            continue
        stack = cp.stack([load_luminance(r["luminance"]) for r in repeats])
        mask = quality_reference[camera]["_mask"]
        temporal.append(float((stack.std(axis=0)[mask] / cp.clip(quality_reference[camera]["_mean"][mask], _log_eps, None)).mean()))
    stats["temporal_relative_std"] = round(float(np.mean(temporal)), 5) if temporal else float("nan")
    stats["temporal_cells"] = len(temporal)
    stats["converged"] = bool(stats["loglum_rmse_ci_hi"] <= SWEEP_QUALITY_LOGLUM_TOL
                              and stats["ssim_ci_lo"] >= SWEEP_QUALITY_SSIM_FLOOR
                              and stats["edge_agreement_ci_lo"] >= SWEEP_QUALITY_EDGE_FLOOR)
    quality_spp_rows.append(stats)
quality_by_spp = {r["spp"]: r for r in quality_spp_rows}
converged_spp = [r["spp"] for r in quality_spp_rows if r["converged"]]
recommended_spp = min(converged_spp) if converged_spp else None

# A bar below the instrument's own resolution is not a bar. The reference's mean error is how far the reference
# itself sits from the truth, so a convergence tolerance under it would be asking a measured point to agree with
# the reference more closely than the reference agrees with itself.
_reference_floor = max(q["mean_error_loglum_rmse"] for q in quality_reference.values())
assert SWEEP_QUALITY_LOGLUM_TOL > _reference_floor, f"the convergence tolerance {SWEEP_QUALITY_LOGLUM_TOL} sits at or below the reference's own mean error {_reference_floor:.5f}, so no sample count could clear it for a reason that has anything to do with the renderer; either raise the tolerance or raise SWEEP_QUALITY_REFERENCE_SPP and SWEEP_QUALITY_REFERENCE_REPEATS until the reference is that much better than the bar"

# Per material regime, from the instance mask each camera carried, so the study says which surfaces converge
# slowly rather than only that the frame does. A regime is scored where it owns pixels in a held-out view.
quality_regime_rows = []
for camera in quality_cameras:
    _masks = next(b["quality_masks"][camera] for b in sweep_block_records if camera in b.get("quality_masks", {}))
    ids = quality_instance_ids[camera]
    id_to_path = json.loads(Path(_masks["id_to_path"]).read_text())
    reference = quality_reference[camera]
    for regime, paths in sorted(QUALITY_REGIME_PATHS.items()):
        regime_ids = [int(i) for i, p in id_to_path.items() if any(str(p).startswith(str(prefix)) for prefix in paths)]
        if not regime_ids:
            continue
        regime_mask = cp.isin(ids, cp.asarray(regime_ids)) & reference["_mask"]
        if int(regime_mask.sum()) < GATE_CLASS_PIXEL_FLOOR:
            continue
        for spp_value in sorted({r["spp"] for r in quality_frame_rows if r["camera"] == camera and r["role"] == "measured"}):
            frames = [r for r in quality_frame_rows if r["camera"] == camera and r["spp"] == spp_value]
            errors = [float(cp.sqrt(((log_luminance(load_luminance(r["luminance"])) - reference["_log"])[regime_mask] ** 2).mean())) for r in frames]
            quality_regime_rows.append({"camera": camera, "regime": regime, "spp": int(spp_value),
                                        "pixels": int(regime_mask.sum()), "frames": len(frames),
                                        "loglum_rmse": round(float(np.median(errors)), 5),
                                        "loglum_rmse_max": round(float(np.max(errors)), 5),
                                        "converged": bool(np.median(errors) <= SWEEP_QUALITY_LOGLUM_TOL)})
quality_regime_df = cudf.DataFrame(quality_regime_rows) if quality_regime_rows else cudf.DataFrame({"regime": []})

# The display companions: one scene-linear EXR per sample count from the first held-out camera, which is what a
# reader looks at beside the numbers.
quality_exr_rows = []
for row in sorted([r for r in quality_frame_rows if r.get("linear_rgb")], key=lambda r: r["spp"]):
    linear = cp.asarray(np.load(row["linear_rgb"]))[..., :3].astype(cp.float32)
    exr_path = DIR_RENDERS / f"sweep_linear_spp{row['spp']}_{row['camera']}.exr"
    spec_out = oiio.ImageSpec(linear.shape[1], linear.shape[0], 3, "float")
    spec_out.attribute("oiio:ColorSpace", SWEEP_EXR_COLORSPACE)
    spec_out.attribute("jwst:run_id", RUN_ID)
    spec_out.attribute("jwst:spp", int(row["spp"]))
    spec_out.attribute("jwst:role", row["role"])
    spec_out.attribute("jwst:camera", row["camera"])
    spec_out.attribute("jwst:render_mode", RENDER_PT_MODE)
    spec_out.attribute("jwst:device", row["device_name"])
    out_image = oiio.ImageOutput.create(str(exr_path))
    assert out_image is not None and out_image.open(str(exr_path), spec_out), f"could not open {exr_path} for writing: {oiio.geterror()}"
    assert out_image.write_image(cp.asnumpy(linear)), f"could not write {exr_path}: {out_image.geterror()}"
    out_image.close()
    record_artifact(exr_path, sources=[Path(row["linear_rgb"])], note=f"scene-linear frame at {row['spp']} spp on held-out camera {row['camera']}, {row['device_name']}")
    quality_exr_rows.append({"spp": int(row["spp"]), "role": row["role"], "camera": row["camera"], "exr": exr_path.name})

pareto_rows = []
for stat in sweep_stat_rows:
    quality = quality_by_spp.get(stat["spp"])
    pareto_rows.append({"device_name": stat["device_name"], "spp": stat["spp"], "median_s": round(stat["median_s"], 4),
                        "joules_per_frame": stat["joules_per_frame"],
                        "loglum_rmse": quality["loglum_rmse"] if quality else float("nan"),
                        "loglum_rmse_ci_hi": quality["loglum_rmse_ci_hi"] if quality else float("nan"),
                        "ssim": quality["ssim"] if quality else float("nan"),
                        "edge_agreement": quality["edge_agreement"] if quality else float("nan"),
                        "temporal_relative_std": quality["temporal_relative_std"] if quality else float("nan"),
                        "psnr_db": quality["psnr_db"] if quality else float("nan"),
                        "converged": bool(quality and quality["converged"])})
quality_study = {
    "reference": {c: {k: v for k, v in q.items() if not k.startswith("_")} for c, q in quality_reference.items()},
    "reference_spp": reference_spp, "reference_repeats": SWEEP_QUALITY_REFERENCE_REPEATS,
    "repeats_per_measured_point": SWEEP_QUALITY_REPEATS, "cameras": SWEEP_QUALITY_CAMERA_LIST,
    "bars": {"loglum_rmse_max": SWEEP_QUALITY_LOGLUM_TOL, "ssim_min": SWEEP_QUALITY_SSIM_FLOOR,
             "edge_agreement_min": SWEEP_QUALITY_EDGE_FLOOR, "reference_mean_error": round(_reference_floor, 5),
             "highlight_pct": SWEEP_QUALITY_HIGHLIGHT_PCT, "shadow_pct": SWEEP_QUALITY_SHADOW_PCT,
             "retired": {"psnr_floor_db": SWEEP_QUALITY_PSNR_FLOOR,
                         "why": "peak-normalised signal-to-noise against a reference that was itself a measured point: circular at the top of the ladder and insensitive to the target everywhere else, since it divides by the brightest pixel and averages over a frame that is mostly empty sky"}},
    "per_spp": quality_spp_rows, "per_frame": quality_rows, "per_regime": quality_regime_rows,
    "exr_companions": quality_exr_rows, "converged_spp": converged_spp, "recommended_spp": recommended_spp,
    "resampling_unit": "block and camera pair; repeats inside one cell share that block's thermal state, shader cache and view",
}
print(f"quality study: {len(quality_frame_rows)} independent frame(s) over {len(quality_cameras)} held-out camera(s), scored against a {reference_spp} spp reference averaged from {SWEEP_QUALITY_REFERENCE_REPEATS} render(s) whose own mean error is {_reference_floor:.5f} in log10 radiance")
for _row in quality_spp_rows:
    print(f"  {_row['spp']:>4} spp: masked log-luminance error {_row['loglum_rmse']:.4f} [{_row['loglum_rmse_ci_lo']:.4f}, {_row['loglum_rmse_ci_hi']:.4f}] against a {SWEEP_QUALITY_LOGLUM_TOL} bar, highlights {_row['highlight_rmse']:.4f}, shadows {_row['shadow_rmse']:.4f}, structural similarity {_row['ssim']:.4f}, edge agreement {_row['edge_agreement']:.4f}, frame-to-frame noise {_row['temporal_relative_std']:.4f} of the signal, and the retired peak measure would have called it {_row['psnr_db']:.1f} dB: {'converged' if _row['converged'] else 'not converged'}")
print(f"recommended sample count: {recommended_spp if recommended_spp else 'none of the measured counts converged'}" + (f"; the run renders at {RENDER_SPP} spp, which the study scores as {'converged' if quality_by_spp.get(RENDER_SPP, {}).get('converged') else 'not converged'}" if RENDER_SPP in quality_by_spp else f"; the run renders at {RENDER_SPP} spp, which is not on the measured ladder {sorted(quality_by_spp)}"))
display(quality_frame_df.to_pandas().groupby(["spp", "camera"])[["loglum_rmse", "highlight_rmse", "shadow_rmse", "ssim", "edge_agreement"]].median().round(4))
'''


def _analysis(nbk):
    # The whole quality block is replaced rather than amended: its reference, its metric and its unit of
    # resampling all change, and nothing of the old one survives except the EXR companions.
    index = nbk.find('''# Quality axis: linear frames from the reference block, compared against the highest sample count on the same device''')
    old = nbk.nb.cells[index].source
    assert old.startswith("%%step_checkpoint render_sweep middle"), f"cell {index} no longer opens with its checkpoint magic"
    tail = old[old.index("\nsweep_sidecar = {"):]
    nbk.nb.cells[index].source = QUALITY_ANALYSIS.rstrip("\n") + tail
    nbk.nb.cells[index]["outputs"] = []
    nbk.nb.cells[index]["execution_count"] = None
    nbk.edits += 1

    nbk.sub('''"quality": {"reference_spp": reference_spp, "reference_block": SWEEP_REFERENCE_BLOCK, "psnr_floor_db": SWEEP_QUALITY_PSNR_FLOOR,''',
            '''"quality": quality_study, "retired_quality_axis": {''')
    nbk.sub('''for _n in ['reference_spp', 'quality_rows', 'reference_block', 'ref_linear']''',
            '''for _n in ['reference_spp', 'recommended_spp', 'quality_spp_rows', 'quality_regime_rows']''')
    nbk.sub('''                "converged_below_reference": converged_spp, "rows": quality_rows},''',
            '''        "note": "the previous revision reported one peak-normalised signal-to-noise ratio against a reference that was itself a measured point; the study above replaces it and this key records that it was replaced rather than dropped",
        "psnr_floor_db": SWEEP_QUALITY_PSNR_FLOOR, "converged_below_reference": converged_spp},''')

    # The regime prefixes come from the semantic work that already resolved which prims belong to which class.
    nbk.sub('''DIR_SWEEP = DIR_CAPTURE / "sweep_blocks"''',
            '''# Material regimes for the quality study, as prim-path prefixes: the instance mask each held-out camera carries
# resolves an id to a prim path, and these are the classes whose convergence the phase's appearance conclusions
# rest on. They come from the labelled assemblies this run already resolved rather than from a name pattern.
QUALITY_REGIME_PATHS = {_cls: sorted({wrapper_path(p) for p in _paths})
                        for _cls, _paths in class_assembly_paths.items() if _paths}
assert QUALITY_REGIME_PATHS, "no labelled assembly resolved a prim path, so the quality study could not score a single material regime"
DIR_SWEEP = DIR_CAPTURE / "sweep_blocks"''')


# ---------------------------------------------------------------------------------------------- figures
QUALITY_FIGURE = '''
# The quality panels: the deciding metric with its bootstrap interval, the highlight and shadow split that a
# pooled error hides, and the frame-to-frame noise against the reference's own resolution.
fig_q, (qx_err, qx_split, qx_noise) = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_H_STD))
_q_spp = [r["spp"] for r in quality_spp_rows]
qx_err.errorbar(_q_spp, [r["loglum_rmse"] for r in quality_spp_rows],
                yerr=[[r["loglum_rmse"] - r["loglum_rmse_ci_lo"] for r in quality_spp_rows],
                      [r["loglum_rmse_ci_hi"] - r["loglum_rmse"] for r in quality_spp_rows]],
                marker="o", capsize=3, color="#1f77b4", label=f"masked log-luminance error, {int(SWEEP_CI_PCT)} percent interval over block and camera")
qx_err.axhline(SWEEP_QUALITY_LOGLUM_TOL, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence bar ({SWEEP_QUALITY_LOGLUM_TOL})")
qx_err.axhline(_reference_floor, color="#7f7f7f", linewidth=1.0, linestyle="--", label=f"reference's own mean error ({_reference_floor:.4f})")
qx_err.set_xscale("log", base=2)
qx_err.set_yscale("log")
qx_err.set_xlabel(f"samples per pixel (reference {reference_spp} spp)", fontsize=FONT_MED)
qx_err.set_ylabel("root mean squared log10 radiance error", fontsize=FONT_SMALL)
qx_err.set_title("Convergence against an independent reference", fontsize=FONT_MED)
qx_err.legend(fontsize=FONT_SMALL)
qx_err.grid(alpha=0.3)
for _key, _colour, _label in (("highlight_rmse", "#ff7f0e", f"highlights, above the {SWEEP_QUALITY_HIGHLIGHT_PCT:.0f}th percentile"),
                              ("shadow_rmse", "#2ca02c", f"shadows, below the {SWEEP_QUALITY_SHADOW_PCT:.0f}th percentile"),
                              ("loglum_rmse", "#1f77b4", "whole target mask")):
    qx_split.plot(_q_spp, [r[_key] for r in quality_spp_rows], marker="o", color=_colour, label=_label)
qx_split.axhline(SWEEP_QUALITY_LOGLUM_TOL, color="#d62728", linewidth=1.0, linestyle=":")
qx_split.set_xscale("log", base=2)
qx_split.set_yscale("log")
qx_split.set_xlabel("samples per pixel", fontsize=FONT_MED)
qx_split.set_ylabel("root mean squared log10 radiance error", fontsize=FONT_SMALL)
qx_split.set_title("Where the error is", fontsize=FONT_MED)
qx_split.legend(fontsize=FONT_SMALL)
qx_split.grid(alpha=0.3)
qx_noise.plot(_q_spp, [r["temporal_relative_std"] for r in quality_spp_rows], marker="s", color="#9467bd", label="frame-to-frame noise, independent renders of one view")
qx_struct = qx_noise.twinx()
qx_struct.plot(_q_spp, [r["ssim"] for r in quality_spp_rows], marker="^", color="#8c564b", label="structural similarity")
qx_struct.plot(_q_spp, [r["edge_agreement"] for r in quality_spp_rows], marker="v", color="#e377c2", label="edge agreement")
qx_struct.axhline(SWEEP_QUALITY_SSIM_FLOOR, color="#8c564b", linewidth=0.8, linestyle=":")
qx_struct.axhline(SWEEP_QUALITY_EDGE_FLOOR, color="#e377c2", linewidth=0.8, linestyle=":")
qx_struct.set_ylabel("structural similarity and edge agreement", fontsize=FONT_SMALL)
qx_noise.set_xscale("log", base=2)
qx_noise.set_yscale("log")
qx_noise.set_xlabel("samples per pixel", fontsize=FONT_MED)
qx_noise.set_ylabel("noise standard deviation over the mean signal", fontsize=FONT_SMALL)
qx_noise.set_title("Noise and structure", fontsize=FONT_MED)
_h1, _l1 = qx_noise.get_legend_handles_labels()
_h2, _l2 = qx_struct.get_legend_handles_labels()
qx_noise.legend(_h1 + _h2, _l1 + _l2, fontsize=FONT_SMALL, loc="lower left")
qx_noise.grid(alpha=0.3)
fig_q.tight_layout()
save_fig(fig_q, "spp_quality_study.png", data={"per_spp": quality_spp_rows, "reference": {c: {k: v for k, v in q.items() if not k.startswith("_")} for c, q in quality_reference.items()}, "per_regime": quality_regime_rows},
         sources=[DIR_REPORTS / "persistent_render_sweep.json"])
'''


def _figures(nbk):
    nbk.sub('''ax_p.axhline(SWEEP_QUALITY_PSNR_FLOOR, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence floor ({SWEEP_QUALITY_PSNR_FLOOR:.0f} dB)")
ax_p.set_xlabel("seconds per frame", fontsize=FONT_MED)
ax_p.set_ylabel(f"peak signal to noise against {reference_spp} spp linear (dB)", fontsize=FONT_SMALL)
ax_p.set_xscale("log")
ax_p.set_title("Quality against time", fontsize=FONT_MED)''',
            '''ax_p.axhline(SWEEP_QUALITY_LOGLUM_TOL, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence bar ({SWEEP_QUALITY_LOGLUM_TOL})")
ax_p.set_xlabel("seconds per frame", fontsize=FONT_MED)
ax_p.set_ylabel(f"masked log-luminance error against the {reference_spp} spp reference", fontsize=FONT_SMALL)
ax_p.set_xscale("log")
ax_p.set_yscale("log")
ax_p.set_title("Quality against time", fontsize=FONT_MED)''')
    nbk.sub('''    finite = [r for r in rows if np.isfinite(r["psnr_db"])]
    ax_p.plot([r["median_s"] for r in finite], [r["psnr_db"] for r in finite], marker="o", color=color, label=device_name)
    for row in finite:
        ax_p.annotate(f"{row['spp']}", (row["median_s"], row["psnr_db"]), textcoords="offset points", xytext=(4, 3), fontsize=FONT_SMALL)''',
            '''    finite = [r for r in rows if np.isfinite(r["loglum_rmse"])]
    ax_p.plot([r["median_s"] for r in finite], [r["loglum_rmse"] for r in finite], marker="o", color=color, label=device_name)
    for row in finite:
        ax_p.annotate(f"{row['spp']}", (row["median_s"], row["loglum_rmse"]), textcoords="offset points", xytext=(4, 3), fontsize=FONT_SMALL)''')
    nbk.sub('''    ax_e.plot([r["joules_per_frame"] for r in rows], [quality_by_spp[r["spp"]]["psnr_db"] for r in rows], marker="s", color=color, label=device_name)
    for row in rows:
        ax_e.annotate(f"{row['spp']}", (row["joules_per_frame"], quality_by_spp[row["spp"]]["psnr_db"]), textcoords="offset points", xytext=(4, 3), fontsize=FONT_SMALL)
ax_e.set_xlabel("joules per frame (NVML energy counter)", fontsize=FONT_MED)
ax_e.set_ylabel("peak signal to noise (dB)", fontsize=FONT_SMALL)
ax_e.set_xscale("log")''',
            '''    ax_e.plot([r["joules_per_frame"] for r in rows], [quality_by_spp[r["spp"]]["loglum_rmse"] for r in rows], marker="s", color=color, label=device_name)
    for row in rows:
        ax_e.annotate(f"{row['spp']}", (row["joules_per_frame"], quality_by_spp[row["spp"]]["loglum_rmse"]), textcoords="offset points", xytext=(4, 3), fontsize=FONT_SMALL)
ax_e.set_xlabel("joules per frame (NVML energy counter)", fontsize=FONT_MED)
ax_e.set_ylabel("masked log-luminance error", fontsize=FONT_SMALL)
ax_e.set_xscale("log")
ax_e.set_yscale("log")''')
    nbk.sub('''save_fig(fig, "persistent_render_sweep.png", data={"stats": sweep_stat_rows, "pareto": pareto_rows, "concurrency": concurrency},
         sources=[DIR_REPORTS / "persistent_render_sweep.json"])''',
            '''save_fig(fig, "persistent_render_sweep.png", data={"stats": sweep_stat_rows, "pareto": pareto_rows, "concurrency": concurrency},
         sources=[DIR_REPORTS / "persistent_render_sweep.json"])
''' + QUALITY_FIGURE.strip("\n"))
    nbk.sub('''display(cudf.DataFrame(quality_rows))''',
            '''display(cudf.DataFrame(quality_spp_rows))''')
    nbk.sub('''step_done("render_sweep", spp_points=len(set(SWEEP_SPP_LIST)), blocks=len(sweep_block_records), median_at_baseline_spp=round(sweep_median_at_render_spp, 3))''',
            '''step_done("render_sweep", spp_points=len(set(SWEEP_SPP_LIST)), blocks=len(sweep_block_records), median_at_baseline_spp=round(sweep_median_at_render_spp, 3),
          quality_frames=len(quality_frame_rows), reference_spp=reference_spp, recommended_spp=recommended_spp or 0)''')


# ---------------------------------------------------------------------------------------------- markdown
QUALITY_MD = """<a id="sec9-2-8b"></a>
#### 9.2.8b What The Quality Axis Now Measures

The previous study compared every sample count against the highest sample count it measured. The row that mattered most, the one for the count this run actually renders at, was therefore compared against itself and scored zero error by construction, and the curve had no way to say whether the top of the ladder had converged or merely agreed with itself. The reference is now rendered above the ladder and several times over, so the ladder is scored against something independent and the reference carries a measured resolution of its own: the spread between its repeats is the floor below which no error can be believed, and the run asserts the convergence bar sits above that floor rather than assuming it.

The metric changed for the same reason. A peak-normalised signal-to-noise ratio divides the error by the brightest pixel in the frame and averages it over a frame that is mostly empty sky, which is how 16 spp came to be reported at 53 dB while carrying a root mean squared error of 0.0205 against a mean linear signal of 0.00478. What replaces it is a ratio taken on the target: the root mean squared error of log10 radiance over the pixels the reference finds lit, reported for the whole target and separately for the brightest and the darkest parts of it, because a specular highlight and a shadowed membrane converge at different rates and pooling them hides whichever one is still noisy. Beside it sit three quantities a per-pixel error cannot see: structural similarity, which catches a frame whose texture has been replaced by noise at an unchanged mean; the spread between independent renders of one view, which is the crawl a moving camera shows and is a property of the sample count rather than of the reference; and the agreement of the log-luminance gradient, because every geometric and boundary conclusion in this phase is read off an edge, and an edge that moves with the sample count is a measurement that moves with the sample count. The retired peak measure is still reported on every row so the two revisions can be read against each other.

Convergence is a property of what is in shot, so the study scores several held-out cameras rather than one, and reports each material regime the instance mask finds in them. The cameras are held out from the timed series, which matters on this build: a step at a view the benchmark already rendered re-presents the finished accumulation instead of rendering, and a reference read from a re-presented buffer would be a copy of a measured point. Every quality frame gets a render product created for it and destroyed after it, which is what makes the repeats independent realisations; measured here, a fresh product renders new noise on the same view while a repeated step returns the previous frame byte for byte.

The uncertainty follows the design. The quality axis is resampled over block-and-camera pairs, the same way the time axis is resampled over blocks, because two repeats inside one block at one camera share that block's thermal state, its shader cache and its view. A sample count is called converged only when the upper end of its interval clears the error bar and the lower ends of its structural-similarity and edge intervals clear theirs.
"""


def _markdown(nbk):
    nbk.insert_after('### 9.2.8 Quality Axis & Sweep Sidecar', [("markdown", QUALITY_MD)])


# ---------------------------------------------------------------------------------------------- consistency
AGREE_READINESS = '''
# The two instruments have to be readied the same way before their timings can be required to agree. Both records
# carry the criterion they applied, and this compares them rather than trusting that two scripts stayed in step.
_probe_criterion = {(s, k): (r["ready_stable_frames"], r["ready_frame_time_tol"]) for (s, k), r in probe_records.items()}
_sweep_criterion = {b["device"]["uuid"][:12] + "#" + str(b["block"]): (b["residency"]["criterion"]["stable_frames"],
                                                                      b["residency"]["criterion"]["frame_time_tolerance"])
                    for b in sweep_block_records}
_criteria = set(_probe_criterion.values()) | set(_sweep_criterion.values())
assert len(_criteria) == 1, f"the latency probe readied its renderer under {sorted(set(_probe_criterion.values()))} and the benchmark under {sorted(set(_sweep_criterion.values()))}; two instruments cannot be required to agree on a frame time while they disagree about when a renderer is ready to be timed"
note(f"both instruments applied the same residency criterion, {int(list(_criteria)[0][0])} identical frames at a held view and a {float(list(_criteria)[0][1]) * 100:.0f} percent band on the advancing-view cost, over {len(_probe_criterion)} probe launch(es) and {len(_sweep_criterion)} benchmark block(s)")
'''


def _agree(nbk):
    nbk.sub('''# The two instruments that time this renderer, and whether they agree.''',
            AGREE_READINESS.strip("\n") + '''

# The two instruments that time this renderer, and whether they agree.''')


def apply(nbk):
    _knobs(nbk)
    _ssim_shared(nbk)
    _sweep_script(nbk)
    _spec(nbk)
    _analysis(nbk)
    _figures(nbk)
    _agree(nbk)
    _markdown(nbk)
