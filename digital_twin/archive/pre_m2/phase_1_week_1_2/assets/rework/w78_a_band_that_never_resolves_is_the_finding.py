#!/usr/bin/env python3
"""W78 - The convergence instrument is rebuilt around what it can actually resolve.

The previous revision asked one pooled log-luminance error to decide convergence, and it never
answered: error fell as spp^-0.18 across the whole ladder, which no amount of sampling can push
under a bar, and the study returned no recommended sample count at all. The review found three
reasons, and this module addresses each of them rather than lengthening the ladder.

  * **One bar over two populations.** The pooled number is dominated by the shadow band, which sits
    at 0.161 at 128 spp, while the highlight band is already at 0.021 against the same 0.02 bar. A
    single bar over both says "not converged" without saying which half, and the half that matters
    for this phase's appearance conclusions had very nearly passed. Highlights and shadows are now
    gated separately, each against a tolerance derived the way the pooled one already was: the
    coarser of a requested bar and what the reference itself can resolve in that band.

  * **An undeclared denoiser.** The OptiX denoiser ran on all 306 frames of every profile without
    appearing in `design.fixed_across_settings`. A spatial filter flattens the sampling exponent by
    construction, so it is the leading explanation for -0.18. It is now declared, and an arm that
    turns it off runs at 128 and 512 spp so its effect is measured instead of argued about. The 512
    spp off frames double as an undenoised reference, which is what makes the noise floor comparison
    at the top of the ladder like for like.

  * **A reference from one launch.** All four reference repeats came out of block 0, so the block-2
    divergence visible in `per_repeat_error` (0.048 against a 0.013 median) could not be attributed
    to anything. References are now rendered in three blocks, and each block records the RNG seed it
    set, so a divergent repeat can be traced to a process.

The 256 spp rung is added so the HERO_SPP preset the run actually renders at is scored; 1024 is not,
because the exponent says it would not change the answer and it would cost more than the rest of the
ladder combined. `recommended_spp` and `converged_spp` are propagated into `results.json`, the review
report and the acceptance table, so a null result travels instead of being computed and dropped.

Last, the G1-17 gating pilot. A decimated candidate is rendered at 64 spp on the three held-out
cameras beside the full-resolution asset in one process, and the difference between them is compared
against the repeat noise measured in that same process. If a half-triangle asset moves the frame by
less than two renders of one asset move on their own, the render instrument cannot resolve a level of
detail and week 3's fidelity study needs a different measurement before it starts. That is the entry
condition, and it is cheap to answer now.
"""

from nbedit import Notebook

DOC = __doc__


def apply(nb: Notebook) -> None:
    _knobs(nb)
    _sweep_script(nb)
    _sweep_spec(nb)
    _analysis(nb)
    _lod_pilot(nb)
    _propagation(nb)


# --------------------------------------------------------------------------- knobs
def _knobs(nb: Notebook) -> None:
    nb.sub(
        'SWEEP_SPP_LIST = [int(x) for x in knob("SWEEP_SPP_LIST", moded("16,32,64,128", "8,16")).split(",")]',
        'SWEEP_SPP_LIST = [int(x) for x in knob("SWEEP_SPP_LIST", moded("16,32,64,128,256", "8,16"), source_note="the sample-count ladder. 256 is on it because HERO_SPP renders at 256 and a preset the run ships frames from has to be a measured point rather than an interpolation between two. 1024 is deliberately not: the measured error exponent across this ladder is about -0.18, so a further doubling buys around a tenth of the error it would need to change any verdict here, at a frame cost above the rest of the ladder put together, and the review\'s conclusion is that the metric rather than the ladder was the thing that needed fixing").split(",")]')

    nb.sub(
        'SWEEP_REFERENCE_BLOCK = knob("SWEEP_REFERENCE_BLOCK", 0, int, source_note="the block that saves one linear frame per sample count; every block saving references would multiply float image volume without adding a quality observation")',
        'SWEEP_REFERENCE_BLOCK = knob("SWEEP_REFERENCE_BLOCK", 0, int, source_note="the block that saves one linear frame per sample count and runs the subframe calibration; every block saving display companions would multiply float image volume without adding a quality observation. This is not the same thing as the block set that renders the quality reference, which is SWEEP_REFERENCE_BLOCKS below and is deliberately more than one")\n'
        'SWEEP_REFERENCE_BLOCKS = knob("SWEEP_REFERENCE_BLOCKS", moded(3, 1), int, units="blocks", source_note="how many of the independent block processes render quality reference repeats. It was effectively one, and the consequence is in the last run\'s record: the four repeats on held_out_b scored 0.018, 0.025, 0.048 and 0.013 against their own mean, a spread of nearly four to one that could not be attributed because every one of them came out of the same process. Spreading the repeats over blocks makes the reference\'s own error a between-process quantity, which is the same unit the rest of this study resamples in, and lets a divergent repeat be traced to the launch that produced it")')

    nb.sub(
        'SWEEP_QUALITY_REFERENCE_REPEATS = knob("SWEEP_QUALITY_REFERENCE_REPEATS", moded(4, 2), int, units="renders", source_note="independent renders averaged into the reference.',
        'SWEEP_QUALITY_REFERENCE_REPEATS = knob("SWEEP_QUALITY_REFERENCE_REPEATS", moded(2, 2), int, units="renders per reference block", source_note="independent renders of the reference in each of the SWEEP_REFERENCE_BLOCKS blocks that render one, so the scientific profile averages six frames drawn from three processes rather than four drawn from one.')

    nb.sub(
        'SWEEP_QUALITY_SSIM_FLOOR = knob("SWEEP_QUALITY_SSIM_FLOOR"',
        'SWEEP_QUALITY_HIGHLIGHT_TOL = knob("SWEEP_QUALITY_HIGHLIGHT_TOL", 0.02, float, units="log10 radiance ratio", source_note="largest accepted error in the highlight band, which is the band this phase reads its appearance, exposure and material conclusions off. It keeps the number the retired pooled bar carried, 0.02 in log10 or 4.7 percent in radiance, because that bar was always a statement about the bright specular pixels even while it was being averaged over a frame the shadow band dominates. The last run measured 0.021 here at 128 spp, so this is a bar the instrument is within sight of rather than one set where nothing can reach")\n'
        'SWEEP_QUALITY_SHADOW_TOL = knob("SWEEP_QUALITY_SHADOW_TOL", 0.10, float, units="log10 radiance ratio", source_note="largest accepted error in the shadow band, 26 percent in radiance. It is five times looser than the highlight bar and that is the point: no conclusion in this phase is read off the absolute radiance of a shadowed pixel to better than a quarter, so holding that band to a photometric bar it does not need to meet is what made the pooled verdict permanently negative. The band is still gated, because a band whose error does not fall at all is a renderer finding rather than a tolerance question, and this is the bar that distinguishes the two. The last run measured 0.161 at 128 spp, so a negative verdict here is a real one")\n'
        'SWEEP_QUALITY_SSIM_FLOOR = knob("SWEEP_QUALITY_SSIM_FLOOR"')

    nb.sub(
        'SWEEP_EXR_COLORSPACE = knob("SWEEP_EXR_COLORSPACE"',
        'SWEEP_DENOISER = knob("SWEEP_DENOISER", 1, int, valid="0|1", source_note="whether the OptiX denoiser runs on the benchmark and quality frames. It is a knob because it was a hidden constant: the previous revision left the build default on and did not name it anywhere in the design record, so 306 frames per profile were filtered and the study reported the filtered result as the renderer\'s convergence. A spatial denoiser flattens the sampling exponent by construction, which is the leading explanation for an error that fell as spp^-0.18 instead of the spp^-0.5 that path tracing predicts. The default stays on because that is what the run\'s delivered frames use, and the arm below measures what it costs the measurement")\n'
        'SWEEP_DENOISER_OFF_SPP = [int(_x) for _x in knob("SWEEP_DENOISER_OFF_SPP", moded("128,512", "16"), source_note="sample counts at which a denoiser-off arm is rendered beside the denoised ladder. 128 because it is the matched point where the on and off error can be compared against one reference, and 512 because it is the reference sample count, so the off repeats there form an undenoised reference of their own and the two noise floors can be compared like for like. Empty disables the arm").split(",") if _x.strip()]\n'
        'SWEEP_DENOISER_OFF_REPEATS = knob("SWEEP_DENOISER_OFF_REPEATS", moded(2, 1), int, units="renders", source_note="independent renders per camera per block in the denoiser-off arm. Two, because the arm has to carry its own spread to be comparable with the denoised repeats it is set against, and because at 512 spp each frame costs about eight seconds")\n'
        'SWEEP_EXR_COLORSPACE = knob("SWEEP_EXR_COLORSPACE"')

    nb.sub(
        'SWEEP_TIMEOUT_S = knob("SWEEP_TIMEOUT_S"',
        'SWEEP_LOD_PILOT = knob("SWEEP_LOD_PILOT", moded(1, 0), int, valid="0|1", source_note="whether the G1-17 entry pilot runs. It renders one decimated candidate beside the delivered asset on the held-out cameras and asks whether this render instrument can resolve the difference at all. The answer gates week 3: a fidelity-versus-compute curve measured with an instrument whose noise exceeds the effect it is measuring is a curve of noise")\n'
        'SWEEP_LOD_PILOT_SPP = knob("SWEEP_LOD_PILOT_SPP", moded(64, 16), int, units="samples per pixel", source_note="sample count both arms of the level-of-detail pilot render at. 64 rather than the hero count because the pilot is a difference between two assets measured against the repeat noise at the same setting, so the absolute convergence of either arm does not enter, and 64 costs a quarter of what 256 does")\n'
        'SWEEP_LOD_PILOT_REPEATS = knob("SWEEP_LOD_PILOT_REPEATS", moded(3, 2), int, units="renders", source_note="independent renders of each arm at each camera. This is the measurement the pilot turns on: the spread between these repeats is the noise floor, and the difference between the two arms has to clear it to be a detection rather than a coincidence")\n'
        'SWEEP_LOD_PILOT_KEEP_RATIO = knob("SWEEP_LOD_PILOT_KEEP_RATIO", 0.5, float, units="fraction of source triangles", source_note="triangle budget of the decimated candidate, as a share of the delivered asset\'s 493,785. Half is chosen because it is the coarsest reduction a reader would still call the same asset, which makes a null result meaningful: if halving the triangles does not move the frame more than the renderer\'s own noise, no gentler level of detail will either. The decimator solves for the cube size that lands on this ratio rather than taking a cube size and reporting what fell out, so the candidate is named by its level of detail instead of by this asset\'s dimensions")\n'
        'SWEEP_LOD_PILOT_RATIO_TOL = knob("SWEEP_LOD_PILOT_RATIO_TOL", 0.05, float, units="fraction of source triangles", source_note="how far the achieved triangle share may sit from the requested one before the pilot is called mis-specified. Vertex clustering moves in steps, since a cube either merges a pair of vertices or does not, so an exact hit is not available and a band is the honest form of the request")\n'
        'SWEEP_LOD_PILOT_DETECT_RATIO = knob("SWEEP_LOD_PILOT_DETECT_RATIO", 3.0, float, units="multiple of the repeat noise", source_note="how far above the within-arm repeat noise the between-arm difference must sit for the pilot to report that this instrument resolves the candidate. Three, because the repeat noise is estimated from a handful of frames and a factor that a doubling of the noise estimate would overturn is not a detection. A pilot that lands under this is the useful answer, not a failure: it says week 3 needs a lower-noise instrument before it can measure fidelity against compute")\n'
        'SWEEP_TIMEOUT_S = knob("SWEEP_TIMEOUT_S"')


# --------------------------------------------------------------------------- sweep script
SWEEP_CELL = "SWEEP_SCRIPT = '''"


def _sweep_script(nb: Notebook) -> None:
    nb.edit(SWEEP_CELL,
        '                 "ready_stable_frames", "ready_frame_time_tol", "quality_cameras", "quality_spp_list",\n'
        '                 "quality_reference_spp", "quality_reference_repeats", "quality_repeats", "quality_dir"):',
        '                 "ready_stable_frames", "ready_frame_time_tol", "quality_cameras", "quality_spp_list",\n'
        '                 "quality_reference_spp", "quality_reference_repeats", "quality_repeats", "quality_dir",\n'
        '                 "reference_blocks", "denoiser", "denoiser_off_spp", "denoiser_off_repeats"):')

    # The seed a block sets is the one thing that distinguishes two otherwise identical processes, so
    # it is derived per block and written into the record rather than being the same constant everywhere.
    nb.edit(SWEEP_CELL,
        'rep.set_global_seed(int(spec["seed"]))',
        'block_seed = int(spec["seed"]) + block * 1009\n'
        '# Each block seeds its own generator and records the value. Every block previously set the same\n'
        "# seed, so a reference repeat that landed far from its siblings could not be told apart from one\n"
        '# that started from the same state and diverged, and one did: the last run has a repeat at nearly\n'
        '# four times the error of its neighbours with nothing recorded that could explain it.\n'
        'rep.set_global_seed(block_seed)')

    nb.edit(SWEEP_CELL,
        '''def prime_for_path_tracing(annotator, restore, label):''',
        '''def apply_denoiser(enabled):
    """Turn the OptiX denoiser on or off and read the setting back.

    It has to be applied after apply_spp rather than once at startup, because the path-traced recipe
    rewrites the pathtracing settings branch and would restore the build default underneath a
    denoiser-off frame, which would silently turn the off arm into a second on arm.
    """
    settings.set(DENOISER_SETTING, bool(enabled))
    landed = bool(settings.get(DENOISER_SETTING))
    assert landed == bool(enabled), f"the OptiX denoiser was set to {bool(enabled)} at {DENOISER_SETTING} and reads back {landed}; an arm that cannot set the variable it is named after is not that arm"
    return landed

def prime_for_path_tracing(annotator, restore, label):''')

    nb.edit(SWEEP_CELL,
        'def apply_spp(spp):',
        '# The setting path the OptiX denoiser is behind on this build, taken from omni.rtx.settings.core\n'
        "# in the pinned container rather than from documentation. It is named once here so the off arm,\n"
        '# the readback and the record all refer to the same string.\n'
        'DENOISER_SETTING = "/rtx/pathtracing/optixDenoiser/enabled"\n'
        '\n'
        'def apply_spp(spp):')

    # Quality points: the reference now runs in several blocks, and the denoiser-off arm joins the list.
    nb.edit(SWEEP_CELL,
        'quality_points = [(int(s), int(spec["quality_repeats"]), "measured") for s in spec["quality_spp_list"]]\n'
        'if block == int(spec["reference_block"]):\n'
        '    quality_points.append((int(spec["quality_reference_spp"]), int(spec["quality_reference_repeats"]), "reference"))',
        'quality_points = [(int(s), int(spec["quality_repeats"]), "measured", True) for s in spec["quality_spp_list"]]\n'
        '# The reference is rendered by the first few blocks rather than by one, so its own error is a\n'
        '# spread over processes like every other interval in this study, and a divergent repeat carries\n'
        "# the block and seed that produced it.\n"
        'if block < int(spec["reference_blocks"]):\n'
        '    quality_points.append((int(spec["quality_reference_spp"]), int(spec["quality_reference_repeats"]), "reference", True))\n'
        '# The denoiser-off arm. At the matched measured count it says how much of the denoised error is\n'
        '# sampling and how much is filtering; at the reference count its repeats form an undenoised\n'
        '# reference, which is the only way the two noise floors can be compared without one of them\n'
        "# being the filtered version of the other.\n"
        'for _off_spp in spec["denoiser_off_spp"]:\n'
        '    quality_points.append((int(_off_spp), int(spec["denoiser_off_repeats"]), "denoiser_off", False))')

    nb.edit(SWEEP_CELL,
        '    for spp, repeats, role in quality_points:\n'
        '        for repeat in range(repeats):',
        '    for spp, repeats, role, denoiser_on in quality_points:\n'
        '        for repeat in range(repeats):')

    nb.edit(SWEEP_CELL,
        '            place_camera(float(camera["az_deg"]), float(camera["elev_deg"]))\n'
        '            t_quality = time.time()',
        '            place_camera(float(camera["az_deg"]), float(camera["elev_deg"]))\n'
        '            denoiser_landed = apply_denoiser(denoiser_on and int(spec["denoiser"]))\n'
        '            t_quality = time.time()')

    nb.edit(SWEEP_CELL,
        '                   "spp": int(spp), "repeat": repeat, "role": role, "block": block, "render_s": round(quality_s, 4),',
        '                   "spp": int(spp), "repeat": repeat, "role": role, "block": block, "render_s": round(quality_s, 4),\n'
        '                   "denoiser": bool(denoiser_landed), "block_seed": block_seed,')

    nb.edit(SWEEP_CELL,
        '            print(f"sweep block {block} quality frame {camera[\'name\']} {role} {spp} spp repeat {repeat + 1}/{repeats} in {quality_s:.2f}s, mean linear {float(luminance.mean()):.6f}", flush=True)',
        '            print(f"sweep block {block} quality frame {camera[\'name\']} {role} {spp} spp repeat {repeat + 1}/{repeats} denoiser {\'on\' if denoiser_landed else \'off\'} in {quality_s:.2f}s, mean linear {float(luminance.mean()):.6f}", flush=True)')

    # The timed series is a denoised series; it says so rather than inheriting the build default.
    nb.edit(SWEEP_CELL,
        'rt_subframes = int(spec["rt_subframes"])',
        'rt_subframes = int(spec["rt_subframes"])\n'
        'apply_denoiser(int(spec["denoiser"]))')

    nb.edit(SWEEP_CELL,
        '    "renderer": {"render_mode": settings.get("/rtx/rendermode"), "rt_subframes": rt_subframes,',
        '    "renderer": {"render_mode": settings.get("/rtx/rendermode"), "rt_subframes": rt_subframes,\n'
        '                 "optix_denoiser": bool(settings.get(DENOISER_SETTING)), "denoiser_setting": DENOISER_SETTING,\n'
        '                 "block_seed": block_seed, "seed_recipe": "spec seed + 1009 * block",')

    nb.edit(SWEEP_CELL,
        '                       "repeats_per_measured_point": int(spec["quality_repeats"]),',
        '                       "repeats_per_measured_point": int(spec["quality_repeats"]),\n'
        '                       "reference_blocks": int(spec["reference_blocks"]),\n'
        '                       "denoiser": bool(int(spec["denoiser"])), "denoiser_off_spp": list(spec["denoiser_off_spp"]),\n'
        '                       "denoiser_off_repeats": int(spec["denoiser_off_repeats"]),')


# --------------------------------------------------------------------------- spec
def _sweep_spec(nb: Notebook) -> None:
    nb.sub(
        '    "blocks": SWEEP_BLOCKS, "reference_block": SWEEP_REFERENCE_BLOCK, "ready_max_steps": RENDER_READY_MAX_STEPS,',
        '    "blocks": SWEEP_BLOCKS, "reference_block": SWEEP_REFERENCE_BLOCK, "reference_blocks": SWEEP_REFERENCE_BLOCKS,\n'
        '    "denoiser": SWEEP_DENOISER, "denoiser_off_spp": SWEEP_DENOISER_OFF_SPP, "denoiser_off_repeats": SWEEP_DENOISER_OFF_REPEATS,\n'
        '    "ready_max_steps": RENDER_READY_MAX_STEPS,')

    nb.sub(
        'note(f"spp quality study: an independent {SWEEP_QUALITY_REFERENCE_SPP} spp reference repeated {SWEEP_QUALITY_REFERENCE_REPEATS} time(s) above the measured ladder, scored on {len(SWEEP_QUALITY_CAMERA_LIST)} held-out camera(s) with {SWEEP_QUALITY_REPEATS} independent render(s) per measured point per block, so the quality axis carries a noise floor and a confidence interval instead of one peak-normalised number")',
        'note(f"spp quality study: an independent {SWEEP_QUALITY_REFERENCE_SPP} spp reference repeated {SWEEP_QUALITY_REFERENCE_REPEATS} time(s) in each of {SWEEP_REFERENCE_BLOCKS} block(s) above the measured ladder, scored on {len(SWEEP_QUALITY_CAMERA_LIST)} held-out camera(s) with {SWEEP_QUALITY_REPEATS} independent render(s) per measured point per block, so the quality axis carries a noise floor and a confidence interval instead of one peak-normalised number")\n'
        'note(f"spp denoiser arm: the OptiX denoiser is {\'on\' if SWEEP_DENOISER else \'off\'} for the ladder and is turned off for {SWEEP_DENOISER_OFF_REPEATS} render(s) per camera per block at {SWEEP_DENOISER_OFF_SPP or \'no\'} spp, which is what separates a sampling exponent from a filtering one" if SWEEP_DENOISER_OFF_SPP else "spp denoiser arm: disabled in this profile, so the ladder\'s error exponent cannot be attributed between sampling and filtering")')


# --------------------------------------------------------------------------- analysis
def _analysis(nb: Notebook) -> None:
    # The band memberships belong to the reference, so they are cut once and the reference measures
    # its own error inside them.
    nb.sub(
        '    ref_log = log_luminance(mean_frame)\n'
        '    per_repeat_error = [float(cp.sqrt(((log_luminance(stack[i]) - ref_log)[mask] ** 2).mean())) for i in range(stack.shape[0])]\n'
        '    self_error = float(np.mean(per_repeat_error))',
        '    ref_log = log_luminance(mean_frame)\n'
        '    # Which pixels are highlight and which are shadow is a property of the reference, so the two\n'
        '    # bands are cut once here and reused by every frame scored against this camera. They were\n'
        '    # recut per frame, which spent a percentile pass on each of several hundred frames to arrive\n'
        '    # at the same two masks, and left the reference with no measurement of its own error inside\n'
        '    # them, which is exactly what a per-band tolerance has to be derived from.\n'
        '    ref_masked = mean_frame[mask]\n'
        '    band_hi = ref_masked >= cp.percentile(ref_masked, float(SWEEP_QUALITY_HIGHLIGHT_PCT))\n'
        '    band_lo = ref_masked <= cp.percentile(ref_masked, float(SWEEP_QUALITY_SHADOW_PCT))\n'
        '    _repeat_errors = [(log_luminance(stack[i]) - ref_log)[mask] for i in range(stack.shape[0])]\n'
        '    per_repeat_error = [float(cp.sqrt((e ** 2).mean())) for e in _repeat_errors]\n'
        '    per_repeat_highlight = [float(cp.sqrt((e[band_hi] ** 2).mean())) for e in _repeat_errors]\n'
        '    per_repeat_shadow = [float(cp.sqrt((e[band_lo] ** 2).mean())) for e in _repeat_errors]\n'
        '    self_error = float(np.mean(per_repeat_error))')

    nb.sub(
        '        "per_repeat_error": [round(e, 5) for e in per_repeat_error],',
        '        "per_repeat_error": [round(e, 5) for e in per_repeat_error],\n'
        '        "per_repeat_block": [r["block_key"] for r in repeats], "per_repeat_seed": [r.get("block_seed") for r in repeats],\n'
        '        "blocks_contributing": len({r["block_key"] for r in repeats}),\n'
        '        "self_error_highlight_rmse": round(float(np.mean(per_repeat_highlight)), 5),\n'
        '        "self_error_shadow_rmse": round(float(np.mean(per_repeat_shadow)), 5),\n'
        '        "mean_error_highlight_rmse": round(float(np.mean(per_repeat_highlight)) / math.sqrt(len(repeats)), 5),\n'
        '        "mean_error_shadow_rmse": round(float(np.mean(per_repeat_shadow)) / math.sqrt(len(repeats)), 5),\n'
        '        "per_repeat_highlight": [round(e, 5) for e in per_repeat_highlight],\n'
        '        "per_repeat_shadow": [round(e, 5) for e in per_repeat_shadow],')

    nb.sub(
        '        "_mean": mean_frame, "_log": ref_log, "_mask": mask,',
        '        "_mean": mean_frame, "_log": ref_log, "_mask": mask, "_hi": band_hi, "_lo": band_lo,')

    nb.sub(
        '    error = (frame_log - ref_log)[mask]\n'
        '    ref_masked = ref_mean[mask]\n'
        '    hi = ref_masked >= cp.percentile(ref_masked, float(SWEEP_QUALITY_HIGHLIGHT_PCT))\n'
        '    lo = ref_masked <= cp.percentile(ref_masked, float(SWEEP_QUALITY_SHADOW_PCT))',
        '    error = (frame_log - ref_log)[mask]\n'
        '    hi, lo = reference["_hi"], reference["_lo"]')

    nb.sub(
        '        "camera": row["camera"], "spp": int(row["spp"]), "role": row["role"], "block_key": row["block_key"],\n'
        '        "device_name": row["device_name"], "repeat": int(row["repeat"]),',
        '        "camera": row["camera"], "spp": int(row["spp"]), "role": row["role"], "block_key": row["block_key"],\n'
        '        "device_name": row["device_name"], "repeat": int(row["repeat"]),\n'
        '        "denoiser": bool(row.get("denoiser", True)), "block_seed": row.get("block_seed"),')

    # Per-band tolerances, derived the same way the pooled one is.
    nb.sub(
        'sweep_loglum_tol = max(SWEEP_QUALITY_LOGLUM_TOL, _tol_from_reference)\n'
        'sweep_tol_source = "requested" if sweep_loglum_tol <= SWEEP_QUALITY_LOGLUM_TOL else "reference_limited"',
        'sweep_loglum_tol = max(SWEEP_QUALITY_LOGLUM_TOL, _tol_from_reference)\n'
        'sweep_tol_source = "requested" if sweep_loglum_tol <= SWEEP_QUALITY_LOGLUM_TOL else "reference_limited"\n'
        '\n'
        '# The same derivation, band by band. One pooled bar over two populations that differ by an order\n'
        '# of magnitude decides on the louder of them: the last run put the pooled error at 0.0945 at 128\n'
        '# spp with the highlights at 0.0211 and the shadows at 0.1613, so a 0.02 bar was a shadow-band\n'
        '# verdict wearing a whole-frame name, and the band this phase actually reads its conclusions off\n'
        '# had all but passed without anyone being told.\n'
        'def _band_tolerance(requested, reference_key, band):\n'
        '    """The coarser of the requested bar and what the reference can resolve in this band."""\n'
        '    floor = max(q[reference_key] for q in quality_reference.values())\n'
        '    supported = round(floor * SWEEP_TOL_REFERENCE_HEADROOM, 5)\n'
        '    tolerance = max(requested, supported)\n'
        '    return {"band": band, "tolerance": tolerance, "requested": requested, "reference_own_error": round(floor, 5),\n'
        '            "reference_supported": supported, "source": "requested" if tolerance <= requested else "reference_limited"}\n'
        '\n'
        'sweep_band_tolerances = {"highlight": _band_tolerance(SWEEP_QUALITY_HIGHLIGHT_TOL, "mean_error_highlight_rmse", "highlight"),\n'
        '                         "shadow": _band_tolerance(SWEEP_QUALITY_SHADOW_TOL, "mean_error_shadow_rmse", "shadow")}\n'
        'sweep_highlight_tol = sweep_band_tolerances["highlight"]["tolerance"]\n'
        'sweep_shadow_tol = sweep_band_tolerances["shadow"]["tolerance"]\n'
        'for _band, _t in sweep_band_tolerances.items():\n'
        '    print(f"sweep {_band} band tolerance {_t[\'tolerance\']} ({_t[\'source\']}): requested {_t[\'requested\']}, "\n'
        '          f"reference\'s own error in this band {_t[\'reference_own_error\']}, which supports {_t[\'reference_supported\']} "\n'
        '          f"at {SWEEP_TOL_REFERENCE_HEADROOM}x headroom")')

    nb.sub(
        '    stats["converged"] = bool(stats["loglum_rmse_ci_hi"] <= sweep_loglum_tol\n'
        '                              and stats["ssim_ci_lo"] >= SWEEP_QUALITY_SSIM_FLOOR\n'
        '                              and stats["edge_agreement_ci_lo"] >= SWEEP_QUALITY_EDGE_FLOOR)',
        '    # Five conditions, and the row records which of them failed rather than only that one did.\n'
        '    # A study whose verdict is a single boolean cannot tell a reader that the frame is one band\n'
        '    # away from converging, which is the actual state of this ladder.\n'
        '    stats["gates"] = {"pooled_loglum": bool(stats["loglum_rmse_ci_hi"] <= sweep_loglum_tol),\n'
        '                      "highlight": bool(stats["highlight_rmse_ci_hi"] <= sweep_highlight_tol),\n'
        '                      "shadow": bool(stats["shadow_rmse_ci_hi"] <= sweep_shadow_tol),\n'
        '                      "ssim": bool(stats["ssim_ci_lo"] >= SWEEP_QUALITY_SSIM_FLOOR),\n'
        '                      "edge_agreement": bool(stats["edge_agreement_ci_lo"] >= SWEEP_QUALITY_EDGE_FLOOR)}\n'
        '    stats["failed_gates"] = sorted(g for g, passed in stats["gates"].items() if not passed)\n'
        '    stats["converged"] = bool(not stats["failed_gates"])\n'
        '    # The band verdict on its own, because the phase\'s appearance conclusions are read off the\n'
        '    # highlights and a sample count that has converged there is a usable answer even while the\n'
        '    # shadow band is still moving.\n'
        '    stats["highlight_converged"] = bool(stats["gates"]["highlight"] and stats["gates"]["ssim"] and stats["gates"]["edge_agreement"])')

    nb.sub(
        'quality_by_spp = {r["spp"]: r for r in quality_spp_rows}\n'
        'converged_spp = [r["spp"] for r in quality_spp_rows if r["converged"]]\n'
        'recommended_spp = min(converged_spp) if converged_spp else None',
        'quality_by_spp = {r["spp"]: r for r in quality_spp_rows}\n'
        'converged_spp = [r["spp"] for r in quality_spp_rows if r["converged"]]\n'
        'recommended_spp = min(converged_spp) if converged_spp else None\n'
        'highlight_converged_spp = [r["spp"] for r in quality_spp_rows if r["highlight_converged"]]\n'
        'recommended_highlight_spp = min(highlight_converged_spp) if highlight_converged_spp else None\n'
        '\n'
        '# How the pooled error falls with the sample count, as a number rather than as an impression.\n'
        '# Independent path samples average a variance down as the inverse of their count, so an error\n'
        '# that is sampling noise falls as spp^-0.5; the last run measured -0.18, which is the observation\n'
        "# the denoiser arm below exists to explain. Reporting the exponent makes the ladder's own\n"
        '# adequacy a measured quantity instead of an argument about how many rungs to add.\n'
        '_ladder = [(r["spp"], r["loglum_rmse"]) for r in quality_spp_rows if r["loglum_rmse"] > 0]\n'
        'sweep_error_exponent = (round(float(np.polyfit(np.log([s for s, _ in _ladder]), np.log([e for _, e in _ladder]), 1)[0]), 4)\n'
        '                        if len(_ladder) >= 2 else float("nan"))\n'
        'sweep_exponent_note = ("path tracing averages independent samples, so an error made of sampling noise falls as spp^-0.5; "\n'
        '                       f"this ladder measures spp^{sweep_error_exponent}, and the gap is what the denoiser arm attributes")\n'
        '\n'
        '# The denoiser arm. At the matched sample count it says how much of the denoised error is\n'
        '# sampling and how much is filtering; at the reference count the off repeats form an undenoised\n'
        '# reference whose own spread is the honest noise floor of this renderer at that setting, which\n'
        '# is the number the denoised floor has to be read against.\n'
        'denoiser_arm = {"declared": bool(SWEEP_DENOISER), "setting": "/rtx/pathtracing/optixDenoiser/enabled",\n'
        '                "off_spp_requested": SWEEP_DENOISER_OFF_SPP, "per_spp": [], "measured": False}\n'
        '_off_rows = [r for r in quality_rows if not r["denoiser"]]\n'
        'for _spp in sorted({r["spp"] for r in _off_rows}):\n'
        '    _off = [r for r in _off_rows if r["spp"] == _spp]\n'
        '    _on = [r for r in quality_rows if r["denoiser"] and r["spp"] == _spp]\n'
        '    _entry = {"spp": int(_spp), "off_frames": len(_off), "on_frames": len(_on),\n'
        '              "off_loglum_rmse": round(float(np.median([r["loglum_rmse"] for r in _off])), 5),\n'
        '              "off_highlight_rmse": round(float(np.median([r["highlight_rmse"] for r in _off])), 5),\n'
        '              "off_shadow_rmse": round(float(np.median([r["shadow_rmse"] for r in _off])), 5),\n'
        '              "off_ssim": round(float(np.median([r["ssim"] for r in _off])), 5)}\n'
        '    if _on:\n'
        '        _entry.update({"on_loglum_rmse": round(float(np.median([r["loglum_rmse"] for r in _on])), 5),\n'
        '                       "on_highlight_rmse": round(float(np.median([r["highlight_rmse"] for r in _on])), 5),\n'
        '                       "on_shadow_rmse": round(float(np.median([r["shadow_rmse"] for r in _on])), 5)})\n'
        '        _entry["off_over_on"] = round(_entry["off_loglum_rmse"] / max(_entry["on_loglum_rmse"], 1e-9), 3)\n'
        '        _entry["note"] = ("both arms are scored against the same denoised reference, so this ratio is how much error the "\n'
        '                          "filter removes at a matched sample count, not how much closer to the truth it gets")\n'
        '    denoiser_arm["per_spp"].append(_entry)\n'
        '# The two noise floors at the reference sample count: how far one denoised repeat sits from the\n'
        '# denoised mean, against how far one undenoised repeat sits from the undenoised mean. A filter\n'
        '# that removes most of the disagreement between independent renders is a filter that removes most\n'
        "# of the sample count's visible effect, which is what a flat error exponent looks like.\n"
        '_off_reference = [r for r in quality_frame_rows if r["role"] == "denoiser_off" and int(r["spp"]) == reference_spp]\n'
        'if _off_reference:\n'
        '    _floors = {}\n'
        '    for camera in sorted({r["camera"] for r in _off_reference}):\n'
        '        _repeats = [r for r in _off_reference if r["camera"] == camera]\n'
        '        if len(_repeats) < 2:\n'
        '            continue\n'
        '        _stack = cp.stack([load_luminance(r["luminance"]) for r in _repeats])\n'
        '        _mask = quality_reference[camera]["_mask"]\n'
        '        _off_log = log_luminance(_stack.mean(axis=0))\n'
        '        _floors[camera] = round(float(np.mean([float(cp.sqrt((((log_luminance(_stack[i]) - _off_log)[_mask]) ** 2).mean()))\n'
        '                                               for i in range(_stack.shape[0])])), 5)\n'
        '    if _floors:\n'
        '        _denoised_floor = {c: q["self_error_loglum_rmse"] for c, q in quality_reference.items() if c in _floors}\n'
        '        denoiser_arm["noise_floor_at_reference"] = {\n'
        '            "spp": reference_spp, "undenoised_self_error": _floors, "denoised_self_error": _denoised_floor,\n'
        '            "suppression_factor": {c: round(_floors[c] / max(_denoised_floor[c], 1e-9), 2) for c in _floors},\n'
        '            "note": ("each arm is scored against its own mean, so this is a like-for-like comparison of how far one "\n'
        '                     "independent render sits from the average of its siblings with the filter on and off")}\n'
        'denoiser_arm["measured"] = bool(denoiser_arm["per_spp"])\n'
        'if denoiser_arm["measured"]:\n'
        '    for _e in denoiser_arm["per_spp"]:\n'
        '        print(f"  denoiser off at {_e[\'spp\']:>4} spp: pooled error {_e[\'off_loglum_rmse\']:.4f}"\n'
        '              + (f" against {_e[\'on_loglum_rmse\']:.4f} with it on, a factor of {_e[\'off_over_on\']}" if "on_over" not in _e and "on_loglum_rmse" in _e else "")\n'
        '              + f", highlights {_e[\'off_highlight_rmse\']:.4f}, shadows {_e[\'off_shadow_rmse\']:.4f} over {_e[\'off_frames\']} frame(s)")\n'
        '    if "noise_floor_at_reference" in denoiser_arm:\n'
        '        _nf = denoiser_arm["noise_floor_at_reference"]\n'
        '        print(f"  noise floor at {_nf[\'spp\']} spp: one undenoised repeat sits {_nf[\'undenoised_self_error\']} from its own mean "\n'
        '              f"against {_nf[\'denoised_self_error\']} denoised, a suppression of {_nf[\'suppression_factor\']}")\n'
        'else:\n'
        '    print("  denoiser arm: not measured in this profile, so the error exponent cannot be attributed between sampling and filtering")')

    nb.sub(
        'assert sweep_loglum_tol > _reference_floor,',
        'assert sweep_highlight_tol > 0.0 and sweep_shadow_tol > sweep_highlight_tol, (\n'
        '    f"the shadow tolerance {sweep_shadow_tol} is not looser than the highlight tolerance {sweep_highlight_tol}. The two bands "\n'
        '    "are separated precisely because the shadow band starts an order of magnitude further out, and a shadow bar at or under "\n'
        '    "the highlight bar would reintroduce the pooled verdict this split exists to replace")\n'
        'assert sweep_loglum_tol > _reference_floor,')

    nb.sub(
        '    "bars": {"loglum_rmse_max": sweep_loglum_tol, "loglum_rmse_max_requested": SWEEP_QUALITY_LOGLUM_TOL,',
        '    "bars": {"loglum_rmse_max": sweep_loglum_tol, "loglum_rmse_max_requested": SWEEP_QUALITY_LOGLUM_TOL,\n'
        '             "highlight_rmse_max": sweep_highlight_tol, "shadow_rmse_max": sweep_shadow_tol,\n'
        '             "band_tolerances": sweep_band_tolerances,')

    nb.sub(
        '    "exr_companions": quality_exr_rows, "converged_spp": converged_spp, "recommended_spp": recommended_spp,',
        '    "exr_companions": quality_exr_rows, "converged_spp": converged_spp, "recommended_spp": recommended_spp,\n'
        '    "highlight_converged_spp": highlight_converged_spp, "recommended_highlight_spp": recommended_highlight_spp,\n'
        '    "error_exponent": sweep_error_exponent, "error_exponent_note": sweep_exponent_note,\n'
        '    "denoiser_arm": denoiser_arm,')

    nb.sub(
        '                        "loglum_rmse": quality["loglum_rmse"] if quality else float("nan"),\n'
        '                        "loglum_rmse_ci_hi": quality["loglum_rmse_ci_hi"] if quality else float("nan"),',
        '                        "loglum_rmse": quality["loglum_rmse"] if quality else float("nan"),\n'
        '                        "loglum_rmse_ci_hi": quality["loglum_rmse_ci_hi"] if quality else float("nan"),\n'
        '                        "highlight_rmse": quality["highlight_rmse"] if quality else float("nan"),\n'
        '                        "shadow_rmse": quality["shadow_rmse"] if quality else float("nan"),\n'
        '                        "highlight_converged": bool(quality and quality["highlight_converged"]),',)

    nb.sub(
        '               "fixed_across_settings": ["camera", "stage", "sun and fill intensity", "exposure", "renderer settings", "rt_subframes", "resolution"],',
        '               "fixed_across_settings": ["camera", "stage", "sun and fill intensity", "exposure", "renderer settings", "rt_subframes", "resolution",\n'
        '                                         f"OptiX denoiser {\'on\' if SWEEP_DENOISER else \'off\'} at /rtx/pathtracing/optixDenoiser/enabled"],\n'
        '               "denoiser_note": ("the denoiser was held constant and undeclared in the previous revision, which mattered because a spatial "\n'
        '                                 "filter flattens the sampling exponent: the arm at " + (", ".join(str(s) for s in SWEEP_DENOISER_OFF_SPP) or "no")\n'
        '                                 + " spp turns it off so its effect on the measurement is measured rather than assumed"),')

    # The printed summary and the per-row line both carry the bands now.
    nb.sub(
        "    print(f\"  {_row['spp']:>4} spp: masked log-luminance error {_row['loglum_rmse']:.4f} [{_row['loglum_rmse_ci_lo']:.4f}, {_row['loglum_rmse_ci_hi']:.4f}] against a {sweep_loglum_tol} bar, highlights {_row['highlight_rmse']:.4f}, shadows {_row['shadow_rmse']:.4f}, structural similarity {_row['ssim']:.4f}, edge agreement {_row['edge_agreement']:.4f}, frame-to-frame noise {_row['temporal_relative_std']:.4f} of the signal, and the retired peak measure would have called it {_row['psnr_db']:.1f} dB: {'converged' if _row['converged'] else 'not converged'}\")",
        "    print(f\"  {_row['spp']:>4} spp: masked log-luminance error {_row['loglum_rmse']:.4f} [{_row['loglum_rmse_ci_lo']:.4f}, {_row['loglum_rmse_ci_hi']:.4f}] against a {sweep_loglum_tol} bar, highlights {_row['highlight_rmse']:.4f} against {sweep_highlight_tol}, shadows {_row['shadow_rmse']:.4f} against {sweep_shadow_tol}, structural similarity {_row['ssim']:.4f}, edge agreement {_row['edge_agreement']:.4f}, frame-to-frame noise {_row['temporal_relative_std']:.4f} of the signal, and the retired peak measure would have called it {_row['psnr_db']:.1f} dB: \" + ('converged' if _row['converged'] else 'not converged on ' + ', '.join(_row['failed_gates'])))")

    nb.sub(
        'print(f"recommended sample count: {recommended_spp if recommended_spp else \'none of the measured counts converged\'}"',
        'print(f"error against sample count falls as spp^{sweep_error_exponent}; independent sampling alone would give spp^-0.5, and the denoiser arm is what attributes the difference")\n'
        'print(f"recommended sample count on the highlight band alone: {recommended_highlight_spp if recommended_highlight_spp else \'none of the measured counts converged in the highlight band either\'}, "\n'
        '      f"which is the band this phase reads its appearance and exposure conclusions off")\n'
        'print(f"recommended sample count: {recommended_spp if recommended_spp else \'none of the measured counts converged\'}"')


# --------------------------------------------------------------------------- LOD pilot
def _lod_pilot(nb: Notebook) -> None:
    # The pilot reads the quality axis's masks and log transform, so it sits directly after it and the
    # figure section that used to hold this number moves down one.
    nb.sub('<a id="sec9-2-9"></a>\n### 9.2.9 Sweep Figures & Summary',
           '<a id="sec9-2-10"></a>\n### 9.2.10 Sweep Figures & Summary')
    nb.sub('    - [9.2.9 Sweep Figures & Summary](#sec9-2-9)',
           '    - [9.2.9 The Level-Of-Detail Noise Floor](#sec9-2-9)\n'
           '    - [9.2.10 Sweep Figures & Summary](#sec9-2-10)')
    # The exposure evidence is a subsection of the figures section and was numbered as a sibling of it,
    # which passed the uniqueness check only for as long as nothing else claimed 9.2.10. It follows the
    # convention 9.2.4.1 and 9.2.8.1 already use.
    nb.sub('<a id="sec9-2-10"></a>\n#### 9.2.10 Exposure Calibration Evidence',
           '<a id="sec9-2-10-1"></a>\n#### 9.2.10.1 Exposure Calibration Evidence')
    nb.insert_after(
        '"9.2.8 Quality Axis & Sweep Sidecar: "',
        [("markdown", _PILOT_MARKDOWN), ("code", _PILOT_SCRIPTS + _PILOT_DRIVER)])


_PILOT_MARKDOWN = """<a id="sec9-2-9"></a>
### 9.2.9 The Level-Of-Detail Noise Floor

G1-17 measures fidelity against compute over two or three decimated candidates in weeks 3 to 5. That
study is only worth running if the render instrument resolves the difference between candidates, and
nothing measured so far says it does: the quality axis above reports the difference between a frame
and a *reference of the same asset*, which is a different quantity from the difference between two
*different assets* rendered identically.

So this section asks the entry question directly. One decimated candidate is built by uniform-grid
vertex clustering at half the delivered asset's triangles, and one Kit process renders both arms at
the three held-out cameras, repeatedly, alternating nothing else. Two numbers come out:

* the **between-arm difference**, how far the decimated frame sits from the full-resolution frame, and
* the **within-arm repeat noise**, how far two renders of the *same* arm sit from each other.

If the first is not several times the second, this instrument cannot resolve a halving of the triangle
count, and a fidelity-versus-compute curve built on it in week 3 would be a curve of renderer noise.
That is a useful answer to have before the study starts rather than after."""


_PILOT_SCRIPTS = '''%%step_checkpoint render_sweep middle
# The G1-17 entry pilot: one decimated candidate, both arms in one process, difference against noise.
# The child renders nothing this notebook has not already configured for the benchmark: the three
# fragments marked below are sliced out of SWEEP_SCRIPT itself further down this cell, so the pilot
# cannot drift into a different sun, a different framing solve or a different sample-count recipe.
LOD_PILOT_PREAMBLE = """# Level-of-detail noise-floor pilot. One process renders both arms at one sample count on the held-out
# cameras, so the difference between two assets and the spread between repeats of one asset are measured
# under the same shader cache, the same thermal state and the same seed. Every render setting arrives
# from the benchmark's own source through the fragments marked below; this file states no render policy
# of its own, because a pilot that configured its renderer differently would be measuring that instead.
import hashlib
import json
import os
import time

T_PROCESS_START = time.time()
spec = json.loads(open(os.environ["LOD_PILOT_SPEC"]).read())
for required in ("arms", "spp", "repeats", "quality_cameras", "quality_dir", "out_dir", "sentinel", "denoiser",
                 "width", "height", "render_mode", "rt_subframes", "seed", "max_asset_load_s", "prime_max_steps",
                 "warmup_updates", "focal_mm", "h_aperture_mm", "frame_margin", "az_deg", "elev_deg",
                 "fill_intensity", "fill_angle_deg", "view_step_deg"):
    assert required in spec, f"pilot spec missing required key {required}; this script carries no fallback values"
assert len(spec["arms"]) == 2, f"the pilot compares two arms and was given {len(spec['arms'])}; a difference needs exactly two"

import pynvml
pynvml.nvmlInit()
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert visible.startswith("GPU-"), f"CUDA_VISIBLE_DEVICES must name the device by UUID so the pilot is attributed to the card that rendered, got {visible!r}"
nvml_handle = pynvml.nvmlDeviceGetHandleByUUID(visible.encode())
device = {"uuid": visible, "name": pynvml.nvmlDeviceGetName(nvml_handle)}
print(f"lod pilot on {device['name']} {device['uuid']}", flush=True)

import kit_app
sim, kit_report = kit_app.start({"width": int(spec["width"]), "height": int(spec["height"]),
                                 "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"])},
                                "lod_pilot")

import carb
import math
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdLux

settings = carb.settings.get_settings()
ctx = omni.usd.get_context()
rep.set_global_seed(int(spec["seed"]))
rep.orchestrator.set_capture_on_play(False)
settings.set("/exts/omni.replicator.core/maxAssetLoadingTime", float(spec["max_asset_load_s"]))

#<<<SWEEP_RENDER_SETTINGS>>>

#<<<SWEEP_QUALITY_PRODUCT>>>

def build_arm(stage_path):
    \\"\\"\\"Open one arm's stage and bring it to the state the benchmark renders from.

    The body below this line is the benchmark's own environment authoring, camera framing and render
    product creation, indented into a function so it can run once per arm. Both arms therefore get the
    same sun, the same dome, the same earthshine, the same optics and the same framing solve, and the
    only thing that differs between them is the topology in the stage that was opened.
    \\"\\"\\"
    assert ctx.open_stage(stage_path), f"could not open {stage_path}"
    stage = ctx.get_stage()
    #<<<SWEEP_STAGE_SETUP>>>
    return {"place_camera": place_camera, "render_product": rp, "environment": environment,
            "rt_subframes": rt_subframes, "radius": float(radius), "distance": float(distance)}
"""

LOD_PILOT_MAIN = """
frames, arm_records = [], []
for arm in spec["arms"]:
    arm_t0 = time.time()
    context = build_arm(arm["stage_path"])
    apply_denoiser(int(spec["denoiser"]))
    print(f"lod pilot arm {arm['name']}: stage open and framed at radius {context['radius']:.3f}, "
          f"environment {sorted(context['environment'])}, in {time.time() - arm_t0:.1f}s", flush=True)
    for camera in spec["quality_cameras"]:
        for repeat in range(int(spec["repeats"])):
            product, annotators = make_quality_product()
            prime_for_path_tracing(annotators["HdrColor"], lambda: apply_spp(int(spec["spp"])),
                                   f"pilot product for {arm['name']} at {camera['name']} repeat {repeat}")
            context["place_camera"](float(camera["az_deg"]), float(camera["elev_deg"]))
            apply_denoiser(int(spec["denoiser"]))
            t_frame = time.time()
            rep.orchestrator.step(rt_subframes=context["rt_subframes"], delta_time=0.0, wait_for_render=True)
            rep.orchestrator.wait_until_complete()
            render_s = time.time() - t_frame
            linear = np.asarray(annotators["HdrColor"].get_data())
            assert linear.size and float(linear.max()) > 0.0, f"the scene-linear buffer came back empty for {arm['name']} at {camera['name']} repeat {repeat}; a difference taken on a black frame would be meaningless"
            luminance = linear[..., :3].astype(np.float32).mean(axis=2)
            stem = f"{arm['name']}_{camera['name']}_r{repeat}"
            frames.append({"arm": arm["name"], "camera": camera["name"], "repeat": repeat,
                           "spp": int(spec["spp"]), "triangles": int(arm["triangles"]),
                           "render_s": round(render_s, 4),
                           "luminance": save_npy(os.path.join(spec["quality_dir"], f"lum_{stem}.npy"), luminance),
                           "digest": hashlib.sha256(luminance.tobytes()).hexdigest()[:16],
                           "linear_mean": float(luminance.mean()), "linear_max": float(luminance.max())})
            for annotator in annotators.values():
                annotator.detach()
            product.destroy()
            print(f"lod pilot {arm['name']} {camera['name']} repeat {repeat + 1}/{int(spec['repeats'])} in {render_s:.2f}s, mean linear {float(luminance.mean()):.6f}", flush=True)
    context["render_product"].destroy()
    arm_records.append({"name": arm["name"], "stage_path": arm["stage_path"], "triangles": int(arm["triangles"]),
                        "median_render_s": round(float(np.median([f["render_s"] for f in frames if f["arm"] == arm["name"]])), 4),
                        "elapsed_s": round(time.time() - arm_t0, 2)})

digests = [f["digest"] for f in frames]
assert len(set(digests)) == len(digests), f"{len(digests) - len(set(digests))} pilot frame(s) returned pixels already seen, so those repeats are not independent renders and the noise floor they feed would be zero by construction"

record = {"frames": frames, "arms": arm_records, "device": device, "spp": int(spec["spp"]),
          "repeats_per_arm": int(spec["repeats"]), "pid": os.getpid(),
          "process_start": round(T_PROCESS_START, 6), "process_end": round(time.time(), 6),
          "renderer": {"render_mode": settings.get("/rtx/rendermode"), "optix_denoiser": bool(settings.get(DENOISER_SETTING)),
                       "rt_subframes": int(spec["rt_subframes"]), "seed": int(spec["seed"]),
                       "note": "both arms rendered in this one process, in the order listed, with one render product created and destroyed per frame"}}
out_path = os.path.join(spec["out_dir"], "lod_pilot.json")
with open(out_path + ".tmp", "w") as handle:
    json.dump(record, handle, indent=2)
os.replace(out_path + ".tmp", out_path)
print(f"{spec['sentinel']} {len(frames)}", flush=True)
sim.close()
"""
'''


_PILOT_DRIVER = '''
TEL.set_phase("9.2.9 lod noise-floor pilot")
lod_pilot_stage_path = DIR_USD / "render_lod_pilot.usdc"
DIR_LOD_PILOT = DIR_CAPTURE / "lod_pilot"
DIR_LOD_PILOT.mkdir(parents=True, exist_ok=True)

# The pilot child needs the same environment authoring, camera framing, render product, priming and
# sample-count recipe the benchmark uses, because a difference between two assets is only readable if
# everything else about the two frames is identical. Rather than restating that code and letting the
# two copies drift, the pilot script is composed from the benchmark's own source: three contiguous
# fragments are sliced out by the lines that bound them, and the environment fragment is indented into
# a function so it can be run once per arm on a freshly opened stage. If a fragment's boundary ever
# moves, the slice raises here rather than shipping a pilot that measures something else.
def sweep_fragment(first_line, stop_line, indent=0):
    """One contiguous region of the benchmark script, named by the line that opens it and the line that ends it."""
    start = SWEEP_SCRIPT.index(first_line)
    stop = SWEEP_SCRIPT.index(stop_line, start + len(first_line))
    body = SWEEP_SCRIPT[start:stop].rstrip() + "\\n"
    return "".join((" " * indent + line if line.strip() else line) for line in body.splitlines(keepends=True))

LOD_PILOT_SCRIPT = LOD_PILOT_PREAMBLE.replace(
    "#<<<SWEEP_RENDER_SETTINGS>>>", sweep_fragment('DENOISER_SETTING = "/rtx/pathtracing/optixDenoiser/enabled"', "def fixed_view_render(az_deg):")
).replace(
    "#<<<SWEEP_QUALITY_PRODUCT>>>", sweep_fragment("def make_quality_product():", "quality_points = [")
).replace(
    "    #<<<SWEEP_STAGE_SETUP>>>", sweep_fragment("def aim_light(light_prim, travel_dir):", "apply_denoiser(int(spec[\\"denoiser\\"]))", indent=4)
) + LOD_PILOT_MAIN

if not SWEEP_LOD_PILOT:
    lod_pilot = {"ran": False, "why": "SWEEP_LOD_PILOT is off in this profile", "resolvable": None}
    note("level-of-detail pilot: disabled in this profile; the G1-17 entry question is unanswered and week 3 would start without knowing whether its instrument can see its effect")
else:
    # The candidate is built from the composed check stage, so prims this run deactivates (the origin
    # cube, the authoring camera and lights) cannot reach it, and the override layer it writes sublayers
    # that same stage: materials, transforms, semantics and lighting all still come from the governed
    # scene and only topology differs between the arms.
    # The decimator is a maintained module rather than a cell, because it is the one piece of this
    # section week 3 will import directly. It is copied into the run's own source tree first so the
    # bundle carries the code that built the candidate, the way every generated script here does.
    _decimator_src = P1_ROOT / "assets" / "lod_decimate.py"
    _decimator_path = DIR_SRC / "lod_decimate.py"
    atomic_write_text(_decimator_path, _decimator_src.read_text(), sources=[_decimator_src],
                      note="uniform-grid vertex-cluster decimator behind the level-of-detail pilot")
    _decimator_spec = importlib.util.spec_from_file_location("lod_decimate", _decimator_path)
    lod_decimate = importlib.util.module_from_spec(_decimator_spec)
    _decimator_spec.loader.exec_module(lod_decimate)
    _lod_t0 = time.time()
    lod_pilot_build = lod_decimate.decimate_stage(
        Usd.Stage.Open(str(CHECK_STAGES[SWEEP_STAGE])), float(SWEEP_LOD_PILOT_KEEP_RATIO),
        str(lod_pilot_stage_path), str(CHECK_STAGES[SWEEP_STAGE]), tolerance=float(SWEEP_LOD_PILOT_RATIO_TOL))
    lod_pilot_build["build_s"] = round(time.time() - _lod_t0, 2)
    _achieved = float(lod_pilot_build["achieved_kept_ratio"])
    assert abs(_achieved - float(SWEEP_LOD_PILOT_KEEP_RATIO)) <= float(SWEEP_LOD_PILOT_RATIO_TOL), (
        f"the decimator was asked for {float(SWEEP_LOD_PILOT_KEEP_RATIO):.0%} of the {lod_pilot_build['source_triangles']:,} source "
        f"triangles and landed on {_achieved:.1%}, outside the {float(SWEEP_LOD_PILOT_RATIO_TOL):.0%} band. A candidate whose level of "
        "detail is not the one requested cannot be compared against a noise floor measured for the requested one")
    record_artifact(lod_pilot_stage_path, sources=[CHECK_STAGES[SWEEP_STAGE]],
                    note=f"decimated level-of-detail candidate, {lod_pilot_build['kept_triangles']:,} of {lod_pilot_build['source_triangles']:,} triangles by uniform-grid vertex clustering at {lod_pilot_build['cell_size']:.4g} su cubes")
    print(f"level-of-detail candidate: {lod_pilot_build['kept_triangles']:,} of {lod_pilot_build['source_triangles']:,} triangles "
          f"({_achieved:.1%}) over {lod_pilot_build['meshes']:,} mesh(es) at {lod_pilot_build['cell_size']:.4g} su cubes "
          f"({lod_pilot_build['cell_size_frac_of_diagonal']:.2e} of the {lod_pilot_build['world_bbox_diagonal']:.1f} su bounding diagonal), "
          f"{lod_pilot_build['meshes_fully_collapsed']} mesh(es) too small to decimate and left at full resolution, in {lod_pilot_build['build_s']}s on {RUN_GPUS[0]['name']}")

    assert int(SWEEP_LOD_PILOT_SPP) in SWEEP_SPP_LIST, f"the pilot renders at {SWEEP_LOD_PILOT_SPP} spp and the ladder is {SWEEP_SPP_LIST}; the pilot's sample count is on the ladder so its repeat noise can be read against the convergence study's own numbers at the same setting"
    lod_pilot_spec = dict(sweep_spec)
    lod_pilot_spec.update({
        "arms": [{"name": "full", "stage_path": str(CHECK_STAGES[SWEEP_STAGE]), "triangles": lod_pilot_build["source_triangles"]},
                 {"name": "decimated", "stage_path": str(lod_pilot_stage_path), "triangles": lod_pilot_build["kept_triangles"]}],
        "spp": int(SWEEP_LOD_PILOT_SPP), "repeats": int(SWEEP_LOD_PILOT_REPEATS),
        "quality_dir": str(DIR_LOD_PILOT), "out_dir": str(DIR_LOD_PILOT), "sentinel": "lod_pilot_complete",
    })
    lod_pilot_spec_path = DIR_LOD_PILOT / "lod_pilot_spec.json"
    atomic_write_text(lod_pilot_spec_path, json.dumps(lod_pilot_spec, indent=2))
    lod_pilot_script_path = DIR_SRC / "lod_pilot.py"
    atomic_write_text(lod_pilot_script_path, LOD_PILOT_SCRIPT, note="in-container level-of-detail noise-floor pilot, both arms in one process, composed from the benchmark's own render setup")

    _mounts = render_mounts(OV_CACHE_ROOT / "lod_pilot")
    _cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, SWEEP_TIME_LIMIT, _mounts, "LOD_PILOT_SPEC,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y",
                        f'/isaac-sim/python.sh "{lod_pilot_script_path}"', container_image=CAPTURE_CONTAINER)
    _env = dict(os.environ)
    _env["LOD_PILOT_SPEC"] = str(lod_pilot_spec_path)
    note(f"level-of-detail pilot: one contained Kit child renders both arms at {SWEEP_LOD_PILOT_SPP} spp on {len(SWEEP_QUALITY_CAMERA_LIST)} held-out camera(s), {SWEEP_LOD_PILOT_REPEATS} repeat(s) each, in one process so the difference between the assets and the spread between repeats are measured under the same shader cache and the same thermal state")
    _code, _lines, _timed_out = run_streamed(_cmd, SWEEP_TIMEOUT_S, env=_env, label="lod_pilot",
                                             on_line=lambda line: step_progress("render_sweep", line.strip()[:120]) if "lod pilot" in line else None)
    assert not _timed_out and _code == 0, f"the level-of-detail pilot exited {_code} (timed out: {_timed_out}); last output:\\n" + "\\n".join(_lines[-25:])
    # The framework catches an in-script assertion and shuts down reporting success, so the exit code
    # alone cannot clear this child any more than it can clear a benchmark block.
    assert any("lod_pilot_complete" in ln for ln in _lines), "the pilot process exited zero without announcing completion, which is what an assertion inside the application framework looks like from out here; last output:\\n" + "\\n".join(_lines[-25:])
    lod_pilot_record = json.loads((DIR_LOD_PILOT / "lod_pilot.json").read_text())

    # Both arms are scored the same way the convergence study scores a frame: masked log-luminance
    # against the same target mask, so the pilot's numbers are in the units the rest of section 9.2
    # already reads, and the noise floor it measures is directly comparable with the repeat spread
    # the convergence ladder reports at this sample count.
    lod_pilot_rows = []
    for camera in sorted({f["camera"] for f in lod_pilot_record["frames"]}):
        _mask = quality_reference[camera]["_mask"]
        _arm_logs = {}
        _within = {}
        for arm in ("full", "decimated"):
            _frames = [f for f in lod_pilot_record["frames"] if f["camera"] == camera and f["arm"] == arm]
            assert len(_frames) >= 2, f"arm {arm} on camera {camera} returned {len(_frames)} frame(s); a noise floor needs at least two"
            _stack = cp.stack([load_luminance(f["luminance"]) for f in _frames])
            _arm_logs[arm] = log_luminance(_stack.mean(axis=0))
            # How far one render of this arm sits from the average of its own repeats: the instrument's
            # own noise at this sample count, on this camera, in this process.
            _within[arm] = float(np.mean([float(cp.sqrt((((log_luminance(_stack[i]) - _arm_logs[arm])[_mask]) ** 2).mean()))
                                          for i in range(_stack.shape[0])]))
        _between = float(cp.sqrt((((_arm_logs["decimated"] - _arm_logs["full"])[_mask]) ** 2).mean()))
        _noise = float(np.mean([_within["full"], _within["decimated"]]))
        lod_pilot_rows.append({
            "camera": camera, "spp": int(SWEEP_LOD_PILOT_SPP),
            "between_arm_rmse": round(_between, 5), "repeat_noise_rmse": round(_noise, 5),
            "full_repeat_noise": round(_within["full"], 5), "decimated_repeat_noise": round(_within["decimated"], 5),
            "detection_ratio": round(_between / max(_noise, 1e-9), 2),
            "resolvable": bool(_between >= float(SWEEP_LOD_PILOT_DETECT_RATIO) * _noise)})
    lod_pilot_df = dframe("lod pilot", lod_pilot_rows)
    _resolvable = [r for r in lod_pilot_rows if r["resolvable"]]
    lod_pilot = {
        "ran": True, "candidate": lod_pilot_build, "spp": int(SWEEP_LOD_PILOT_SPP),
        "repeats_per_arm": int(SWEEP_LOD_PILOT_REPEATS), "detect_ratio_bar": float(SWEEP_LOD_PILOT_DETECT_RATIO),
        "per_camera": lod_pilot_rows, "cameras_resolving": len(_resolvable), "cameras": len(lod_pilot_rows),
        "median_detection_ratio": round(float(np.median([r["detection_ratio"] for r in lod_pilot_rows])), 2),
        "resolvable": bool(len(_resolvable) == len(lod_pilot_rows)),
        "renderer": lod_pilot_record.get("renderer", {}),
        "question": ("whether this render instrument resolves a halving of the triangle count against its own repeat noise, "
                     "which is the entry condition for the G1-17 fidelity-versus-compute study"),
        "reading": ("the difference between the arms and the spread between repeats of one arm are both masked log-luminance "
                    "root mean squared errors on the same pixels, so their ratio is dimensionless and is the signal-to-noise "
                    "of a level-of-detail measurement made this way"),
    }
    for _row in lod_pilot_rows:
        print(f"  {_row['camera']}: decimated against full {_row['between_arm_rmse']:.4f}, repeat noise {_row['repeat_noise_rmse']:.4f}, "
              f"a ratio of {_row['detection_ratio']} against a bar of {float(SWEEP_LOD_PILOT_DETECT_RATIO)}: "
              + ("resolvable" if _row["resolvable"] else "below the noise this instrument leaves behind"))
    print(f"level-of-detail pilot: this instrument resolves a {1.0 - float(lod_pilot_build['achieved_kept_ratio']):.0%} triangle reduction on "
          f"{len(_resolvable)} of {len(lod_pilot_rows)} held-out camera(s) at {SWEEP_LOD_PILOT_SPP} spp, median ratio {lod_pilot['median_detection_ratio']}. "
          + ("G1-17 can measure fidelity against compute with this instrument as it stands."
             if lod_pilot["resolvable"] else
             "G1-17 needs a lower-noise instrument before it starts: more repeats, a higher sample count, or a metric that "
             "integrates over the frame rather than reading it per pixel. That is the entry condition this pilot exists to test."))
    display(lod_pilot_df.to_pandas())

atomic_write_text(DIR_REPORTS / "lod_noise_floor_pilot.json", json.dumps(lod_pilot, indent=2, default=str))
print("9.2.9 LOD Noise-Floor Pilot: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ["lod_pilot"]))
'''


# --------------------------------------------------------------------------- propagation
def _propagation(nb: Notebook) -> None:
    """The null result has to leave section 9.2, which is the one thing the last run did not do.

    `recommended_spp` was computed, printed and written into the sweep sidecar, and then nothing
    downstream read it: `results.json` carried timing statistics with no verdict, the review report
    quoted a frame time and no sample count, and the acceptance row for the render baseline said the
    sweep had run without saying what it concluded. A recommendation that stops at the section that
    made it is a recommendation nobody acts on, and "none of the measured counts converged" is exactly
    the kind of answer that needs to travel.
    """
    nb.sub(
        '    "quality": quality_study, "retired_quality_axis": {',
        '    "recommended_spp": recommended_spp, "converged_spp": converged_spp,\n'
        '    "recommended_highlight_spp": recommended_highlight_spp, "error_exponent": sweep_error_exponent,\n'
        '    "quality": quality_study, "retired_quality_axis": {')

    nb.sub(
        '               "startup_overhead_frames": startup_overhead_x, "sweep_stats": sweep_stat_rows, "content_ok": content_ok, "gates_ok": baseline_gates_ok},',
        '               "startup_overhead_frames": startup_overhead_x, "sweep_stats": sweep_stat_rows, "content_ok": content_ok, "gates_ok": baseline_gates_ok,\n'
        '               "convergence": {"recommended_spp": recommended_spp, "converged_spp": converged_spp,\n'
        '                               "recommended_highlight_spp": recommended_highlight_spp,\n'
        '                               "highlight_converged_spp": highlight_converged_spp,\n'
        '                               "rendered_at_spp": RENDER_SPP, "ladder": sorted(quality_by_spp),\n'
        '                               "error_exponent": sweep_error_exponent,\n'
        '                               "bars": {"pooled": sweep_loglum_tol, "highlight": sweep_highlight_tol, "shadow": sweep_shadow_tol,\n'
        '                                        "band_tolerances": sweep_band_tolerances},\n'
        '                               "failed_gates_by_spp": {r["spp"]: r["failed_gates"] for r in quality_spp_rows},\n'
        '                               "denoiser": {"on": bool(SWEEP_DENOISER), "arm_measured": denoiser_arm["measured"],\n'
        '                                            "per_spp": denoiser_arm["per_spp"],\n'
        '                                            "noise_floor_at_reference": denoiser_arm.get("noise_floor_at_reference")},\n'
        '                               "lod_pilot": {k: v for k, v in lod_pilot.items() if k != "candidate"},\n'
        '                               "note": ("a null recommendation is a result and is carried as one: it says the ladder this run "\n'
        '                                        "measured does not reach the bars in force, and the failed gate per rung says which "\n'
        '                                        "band is responsible")},},')

    # The report quoted a frame time per rung and stopped, so a reader learned what the ladder cost
    # not what it concluded. These are the paragraphs the recommendation, the band verdicts, the
    # denoiser arm and the pilot travel in.
    nb.sub(
        '{sweep_lines}\n\n{report_figure("persistent_render_sweep.png")}',
        '{sweep_lines}\n\n{report_figure("persistent_render_sweep.png")}\n\n{convergence_lines}')

    nb.sub(
        'sweep_lines = "\\n".join(',
        '# What the ladder concluded, in the report a reader actually opens. The recommendation, the two\n'
        '# band verdicts, the denoiser attribution and the level-of-detail entry answer all stopped inside\n'
        "# section 9.2 in the previous revision, which is how a study that returned no recommendation at all\n"
        '# reached a release review without anyone noticing that it had not.\n'
        '_recommendation = (f"The study recommends **{recommended_spp} spp**" if recommended_spp\n'
        '                   else "**No measured sample count converged.** The gate each rung failed is recorded per rung in `results.json`")\n'
        '_highlight_recommendation = (f"**{recommended_highlight_spp} spp**" if recommended_highlight_spp else "no measured count")\n'
        '_matched = next((e for e in denoiser_arm["per_spp"] if "off_over_on" in e), None)\n'
        '_denoiser_sentence = (f" At a matched {_matched[\'spp\']} spp the undenoised error is {_matched[\'off_over_on\']} times the denoised one."\n'
        '                      if _matched else " The arm was not measured in this profile, so the exponent is unattributed.")\n'
        'if lod_pilot.get("ran"):\n'
        '    _pilot_sentence = (f"**Level-of-detail noise floor (G1-17 entry).** A candidate at {lod_pilot[\'candidate\'][\'achieved_kept_ratio\']:.0%} of the "\n'
        '                       f"{lod_pilot[\'candidate\'][\'source_triangles\']:,} delivered triangles was rendered beside the delivered asset in one process at "\n'
        '                       f"{lod_pilot[\'spp\']} spp on {lod_pilot[\'cameras\']} held-out camera(s). The difference between the arms sits at a median "\n'
        '                       f"{lod_pilot[\'median_detection_ratio\']}x the repeat noise within an arm, against a bar of {lod_pilot[\'detect_ratio_bar\']}x. "\n'
        '                       + ("This instrument resolves the candidate, so G1-17 can measure fidelity against compute with it as it stands."\n'
        '                          if lod_pilot["resolvable"] else\n'
        '                          "This instrument does **not** resolve the candidate. G1-17 needs a lower-noise measurement before it starts: more "\n'
        '                          "repeats, a higher sample count, or a metric that integrates over the frame rather than reading it per pixel."))\n'
        'else:\n'
        '    _pilot_sentence = "**Level-of-detail noise floor (G1-17 entry).** Not measured in this profile."\n'
        'convergence_lines = "\\n\\n".join([\n'
        '    f"**Convergence.** Over the measured ladder {sorted(quality_by_spp)} the masked log-luminance error falls as "\n'
        '    f"spp^{sweep_error_exponent}; independent sampling alone would give spp^-0.5, and the arm that turns the OptiX denoiser off "\n'
        '    f"at " + (", ".join(str(s) for s in SWEEP_DENOISER_OFF_SPP) or "no") + f" spp is what attributes the difference.{_denoiser_sentence}",\n'
        '    f"The two bands are gated separately, at {sweep_highlight_tol} for highlights ({sweep_band_tolerances[\'highlight\'][\'source\']}) and "\n'
        '    f"{sweep_shadow_tol} for shadows ({sweep_band_tolerances[\'shadow\'][\'source\']}), because one pooled bar over two populations an order of "\n'
        '    f"magnitude apart returns the louder of them. {_recommendation}, and {_highlight_recommendation} on the highlight band alone, which is the "\n'
        '    f"band this phase reads its appearance and exposure conclusions off. This run renders at {RENDER_SPP} spp.",\n'
        '    _pilot_sentence,\n'
        '])\n'
        'sweep_lines = "\\n".join(')

    # The convergence verdict now crosses out of the sweep region, so a resumed run has to restore it.
    # These are the names sections 11.3 and 14.2 read; without them a resume would rebuild the report
    # from a checkpoint that no longer carries what the report says.
    nb.sub(
        '    "render_sweep": [\n'
        '        "sweep_rows",\n'
        '        "sweep_stat_rows",\n'
        '        "closest_spp",\n'
        '        "sweep_median_at_render_spp"\n'
        '    ],',
        '    "render_sweep": [\n'
        '        "sweep_rows",\n'
        '        "sweep_stat_rows",\n'
        '        "closest_spp",\n'
        '        "sweep_median_at_render_spp",\n'
        '        "quality_by_spp",\n'
        '        "quality_spp_rows",\n'
        '        "converged_spp",\n'
        '        "recommended_spp",\n'
        '        "highlight_converged_spp",\n'
        '        "recommended_highlight_spp",\n'
        '        "sweep_loglum_tol",\n'
        '        "sweep_highlight_tol",\n'
        '        "sweep_shadow_tol",\n'
        '        "sweep_band_tolerances",\n'
        '        "sweep_error_exponent",\n'
        '        "denoiser_arm",\n'
        '        "lod_pilot"\n'
        '    ],')

    nb.sub(
        '"evidence": "render_baseline_sidecar.json, persistent_render_sweep.json, MLflow child run"',
        '"evidence": "render_baseline_sidecar.json, persistent_render_sweep.json, lod_noise_floor_pilot.json, MLflow child run"')
    nb.sub(
        "{sweep_median_at_render_spp:.3f}s per frame (isolated methodology), content ",
        "{sweep_median_at_render_spp:.3f}s per frame (isolated methodology), "
        "convergence recommends {str(recommended_spp) + ' spp' if recommended_spp else 'no measured sample count, with the error falling as spp^' + str(sweep_error_exponent) + ' and the failed gate recorded per rung'}"
        " and {str(recommended_highlight_spp) + ' spp' if recommended_highlight_spp else 'no measured count'} on the highlight band alone, content ")
