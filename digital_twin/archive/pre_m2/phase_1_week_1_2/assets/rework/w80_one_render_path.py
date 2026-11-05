"""The command members type and the instrument this study measures with are made the same renderer.

The previous full run measured its renders with a hash-pinned Kit experience, a Horizons-derived sun, an
authored dome and earthshine, a solved exposure and a hero camera, and then ran `jwst-gui render` as a
deployment check. That command reached a different application through a different script, authored a
hard-coded sun at 1,200 nominal units, added no dome, applied no exposure, framed a bounding box, and wrote a
frame at 6.58 percent saturation and 20.57 mean against the governed 0.00 percent and 1.40. The run asserted
two things about it: that it exited zero and that the file was not empty. Its 162 error records and five
tracebacks were reported and excluded from the clean-start bar, on the stated grounds that the notebook does
not choose that application's configuration.

This workstream removes the second renderer rather than reconciling it. The tool is pointed at a published
render specification, and the helper inside the container hands the stage to this run's own probe, so what the
member path runs is this run's bytes, from this run's experience, under this run's calibration. Once that is
true the launch emits a startup report like every other, which makes it governed by the definition the
clean-start bar already uses, and the exemption has nothing left to exempt. What the check then asserts is what
a deployment check should: the frame passes the same content and quality gates, it agrees with the governed
render of the same stage to within what two independent path-traced accumulations differ by, and the launch
emitted no error record or traceback of its own.
"""
from __future__ import annotations

from nbedit import Notebook

OLD_CHECK = r'''# The deployment path check: one launch of the member-facing command on the first stage, kept as evidence and excluded from every renderer statistic.
tool_row = None
if RENDER_TOOL_PATH_CHECK:
    tool_env = dict(os.environ)
    tool_env.update({"RENDER_W": str(RENDER_W), "RENDER_H": str(RENDER_H), "RENDER_SPP": str(RENDER_SPP), "RENDER_STEPS": str(RENDER_STEPS), "RENDER_ZOOM": str(RENDER_ZOOM), "RENDER_SUN": str(SUN_INTENSITY_PHYSICAL)})
    # The tool is a deployed command this notebook does not configure, so the scope is stated in the environment
    # it is handed rather than assumed from the parent's. It inherits the kernel's scope today, and an inherited
    # scope is one submission away from being the wrong one.
    tool_env["CUDA_VISIBLE_DEVICES"] = RUN_GPUS[0]["uuid"]
    tool_png = DIR_RENDERS / f"baseline_{stage_list[0]}_tool_launch.png"
    tool_code, tool_wall_s, tool_text = run_render_job(CHECK_STAGES[stage_list[0]], tool_png, tool_env, TOOL_RENDER_TIMEOUT_S)
    assert tool_code == 0, f"the member-facing render command failed on {stage_list[0]} (exit {tool_code}): {tool_text[-500:]}"
    assert tool_png.exists() and tool_png.stat().st_size > 0, f"jwst-gui render reported success but wrote no file at {tool_png}"
    record_artifact(tool_png, sources=[CHECK_STAGES[stage_list[0]]], note="deployment path reference render from the member-facing command")
    tool_row = {"stage": stage_list[0], "kind": "tool_launch", "wall_s": round(tool_wall_s, 1)}
    print(f"deployment path check: jwst-gui render on {stage_list[0]} completed in {tool_wall_s:.1f}s and wrote {tool_png.name}")'''

NEW_CHECK = r'''# The deployment path check: one launch of the member-facing command on the first stage, rendered from this run's
# own published specification, so what it exercises is the deployment of this instrument rather than a second
# renderer that happens to draw the same file.
tool_row = None
if RENDER_TOOL_PATH_CHECK:
    tool_stage = stage_list[0]
    tool_spec, tool_spec_path, tool_png, tool_repeat_png, tool_record_path = probe_spec(tool_stage, "tool_launch", timed_frames=RENDER_TOOL_FRAMES)
    # The pointer is the whole interface between this run and the deployed command: which stages this
    # specification governs, which contract names the application, which script renders, and where the
    # specification is. The helper inside the container reads it, overrides the stage and the output path with
    # what the member typed, and hands the rest to the probe unchanged. A stage this run does not name keeps the
    # tool's uncalibrated quick-look, because rendering an unrelated asset under this asset's exposure solve
    # would be a different way of publishing a picture nobody calibrated.
    render_spec_index = {
        "run_id": RUN_ID, "generated_utc": utc_now(), "plan_revision": PLAN_REVISION,
        "stages": [str(p) for p in CHECK_STAGES.values()], "kit_contract": str(KIT_CONTRACT_PATH),
        "script": str(LATENCY_PROBE_PATH), "spec": str(tool_spec_path),
        "note": ("a stage named here is rendered by this run's probe from this run's Kit experience and calibration; "
                 "a stage that is not named keeps the tool's uncalibrated quick-look"),
    }
    render_spec_index_path = DIR_INTERFACE / "render_spec_index.json"
    atomic_write_text(render_spec_index_path, json.dumps(render_spec_index, indent=2),
                      sources=[tool_spec_path, KIT_CONTRACT_PATH, LATENCY_PROBE_PATH],
                      note="what the member-facing render command reads so it renders this run's stages the way this run renders them")
    tool_env = dict(os.environ)
    tool_env["DT_P1_RENDER_SPEC"] = str(render_spec_index_path)
    # The tool is a deployed command this notebook does not configure, so the scope is stated in the environment
    # it is handed rather than assumed from the parent's. It inherits the kernel's scope today, and an inherited
    # scope is one submission away from being the wrong one.
    tool_env["CUDA_VISIBLE_DEVICES"] = RUN_GPUS[0]["uuid"]
    tool_code, tool_wall_s, tool_text = run_render_job(CHECK_STAGES[tool_stage], tool_png, tool_env, TOOL_RENDER_TIMEOUT_S)
    assert tool_code == 0, f"the member-facing render command failed on {tool_stage} (exit {tool_code}): {tool_text[-500:]}"
    assert tool_png.exists() and tool_png.stat().st_size > 0, f"jwst-gui render reported success but wrote no file at {tool_png}"
    assert "governed render: run " in tool_text, (
        f"the member-facing command rendered {tool_stage} without reading the specification at {render_spec_index_path}, "
        f"so the frame it wrote came from the tool's own uncalibrated quick-look and is evidence about that instead. "
        f"Last output:\n{tool_text[-800:]}")
    assert tool_record_path.exists(), (
        f"the tool launch wrote a picture but no probe record at {tool_record_path}; the governed probe writes one "
        f"before it exits, so this frame did not come from it")
    tool_record = json.loads(tool_record_path.read_text())

    # The gates every governed frame passes, on the frame the member-facing command produced.
    tool_content = image_content_metrics(tool_png)
    tool_linear_npy = Path(str(tool_png) + ".linear.npy")
    tool_silhouette_npy = Path(str(tool_png) + ".silhouette.npy")
    assert tool_linear_npy.exists() and tool_silhouette_npy.exists(), (
        f"the tool launch wrote {tool_png.name} without its scene-linear buffer and silhouette; the gates decide lit "
        f"pixels in physical units and subject pixels from segmentation, and neither can be recovered from a PNG")
    tool_gates = image_quality_gates(tool_png, tool_linear_npy, target_mask=np.load(tool_silhouette_npy), view="latency_baseline")
    assert tool_content["content_ok"], (
        f"the member-facing render failed the content floors every governed frame passes: non-background "
        f"{tool_content['nonbg_frac']:.4f} against {BASELINE_NONBG_MIN}, saturation {tool_content['sat_frac']:.4f} "
        f"against {BASELINE_SAT_MAX}, edge clipping {tool_content['edge_clip_frac']:.4f} against {BASELINE_EDGE_MAX}")
    assert tool_gates["gates_ok"], (
        "the member-facing render failed the image quality gates every governed frame passes: "
        + ", ".join(k for k, v in tool_gates.items() if k.endswith("_ok") and v is False))

    # Agreement against the governed render of the same stage, in units of what two governed launches of that stage
    # differ by. A third independent accumulation of one scene differs from them by the same sampling noise; a
    # different sun, exposure or camera does not.
    _gov = {k: probe_records[(tool_stage, k)] for k in LATENCY_LAUNCH_KINDS if (tool_stage, k) in probe_records}
    assert len(_gov) == len(LATENCY_LAUNCH_KINDS), (
        f"the tool launch on {tool_stage} has no governed pair to be compared against; this is only a check because "
        f"the same stage was rendered by this run's own probe")
    _warm = _gov[LATENCY_LAUNCH_KINDS[-1]]
    _linears = {k: np.load(str(Path(r["out_png"]) + ".linear.npy")) for k, r in _gov.items()}
    _tool_linear = np.load(str(tool_linear_npy))
    _agree_mask = np.load(str(tool_silhouette_npy)) & np.load(str(Path(_warm["out_png"]) + ".silhouette.npy"))
    assert _agree_mask.any(), (
        f"the tool frame and the governed frame of {tool_stage} share no subject pixel, which is itself the finding: "
        f"they are not looking at the same thing")
    _luminance = lambda buffer: np.asarray(buffer, dtype=np.float64)[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    _tool_log_eps = max(float(np.median(_luminance(_linears[LATENCY_LAUNCH_KINDS[-1]])[_agree_mask])) * float(SWEEP_QUALITY_LOG_FLOOR_FRAC), 1e-12)
    _tool_loglum = lambda buffer: np.log10(np.clip(_luminance(buffer), _tool_log_eps, None) / _tool_log_eps)
    _rms = lambda a, b: float(np.sqrt((((_tool_loglum(a) - _tool_loglum(b))[_agree_mask]) ** 2).mean()))
    tool_agreement = {
        "stage": tool_stage, "mask_pixels": int(_agree_mask.sum()), "log_floor": _tool_log_eps,
        "governed_pair_difference": round(_rms(_linears[LATENCY_LAUNCH_KINDS[0]], _linears[LATENCY_LAUNCH_KINDS[-1]]), 5),
        "tool_to_governed_difference": round(_rms(_tool_linear, _linears[LATENCY_LAUNCH_KINDS[-1]]), 5),
        "noise_multiple_allowed": float(RENDER_TOOL_AGREE_NOISE_X), "floor": float(RENDER_TOOL_AGREE_FLOOR),
        "what": "masked log-luminance root mean square difference over the shared subject silhouette",
    }
    tool_agreement["bar"] = round(max(RENDER_TOOL_AGREE_NOISE_X * tool_agreement["governed_pair_difference"], RENDER_TOOL_AGREE_FLOOR), 5)
    tool_agreement["agrees"] = bool(tool_agreement["tool_to_governed_difference"] <= tool_agreement["bar"])
    assert tool_agreement["agrees"], (
        f"the member-facing command and this run's own probe do not render {tool_stage} the same way: they differ by "
        f"{tool_agreement['tool_to_governed_difference']:.5f} decades of log radiance over {tool_agreement['mask_pixels']} "
        f"shared subject pixel(s) against {tool_agreement['bar']:.5f} allowed, which is {RENDER_TOOL_AGREE_NOISE_X:g} times "
        f"the {tool_agreement['governed_pair_difference']:.5f} the two governed launches of that stage differ from each "
        f"other by. Two renders of one scene under one calibration differ by their sampling noise and by nothing else, so "
        f"this is a difference in what was rendered rather than in how it was sampled")

    # The launch's own record, written like every governed frame's, so the deployment path is readable from the
    # artifact rather than from this cell.
    tool_linear_report = write_linear_exr(tool_linear_npy, tool_png.with_name(tool_png.stem + "_linear.exr"), [CHECK_STAGES[tool_stage]], RENDER_SPP, "PathTracing")
    atomic_write_text(Path(str(tool_png) + ".sidecar.json"), json.dumps({
        "figure": tool_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH,
        "view": "latency_baseline", "launch_kind": "tool_launch", "renderer": tool_record["renderer"],
        "camera": tool_record["camera"], "device": tool_record["device"], "command": "jwst-gui render",
        "specification": str(render_spec_index_path),
        "data": {**tool_content, "quality_gates": tool_gates, "gates_ok": tool_gates["gates_ok"],
                 "agreement": tool_agreement, "linear": tool_linear_report}}, indent=2, default=str))
    record_artifact(tool_png, sources=[CHECK_STAGES[tool_stage]], note="the frame the member-facing command produced, rendered from this run's published specification and gated exactly as the governed frames are")
    record_artifact(tool_linear_npy, producer="9.1 render baseline", sources=[CHECK_STAGES[tool_stage]], note="scene-linear buffer behind the deployment path frame")
    record_artifact(tool_record_path, sources=[LATENCY_PROBE_PATH], note="probe record from the member-facing command")
    tool_row = {"stage": tool_stage, "kind": "tool_launch", "wall_s": round(tool_wall_s, 1),
                "nonbg_frac": round(tool_content["nonbg_frac"], 3), "sat_frac": round(tool_content["sat_frac"], 4),
                "edge_clip_frac": round(tool_content["edge_clip_frac"], 4), "pixel_mean": round(tool_content["mean"], 1),
                "content_ok": tool_content["content_ok"], "gates_ok": tool_gates["gates_ok"],
                "specification": str(render_spec_index_path), "agreement": tool_agreement}
    print(f"deployment path check: jwst-gui render on {tool_stage} completed in {tool_wall_s:.1f}s from this run's "
          f"specification, passed the content floors and the image gates, and sits "
          f"{tool_agreement['tool_to_governed_difference']:.5f} decades from the governed frame against "
          f"{tool_agreement['bar']:.5f} allowed, where the two governed launches sit "
          f"{tool_agreement['governed_pair_difference']:.5f} apart")'''

OLD_SPEC_HEAD = r'''def run_probe(stage_name, kind, device_index, cache_dir):
    """Launch one probe step for one stage and launch kind, follow its milestone announcements live, attribute GPU memory to it through its own environment token, and return the parsed record.

    The camera is the capture suite's hero camera and the framing margin is the capture suite's margin, not a
    second framing of the benchmark's own. Two instruments that time the same renderer are only allowed to be
    required to agree if they are pointing at the same thing, and the agreement between this probe and the
    isolated samples-per-pixel sweep is a bar in this run."""
    record_path = DIR_REPORTS / f"latency_{stage_name}_{kind}.json"
    out_png = DIR_RENDERS / f"baseline_{stage_name}_{kind}.png"
    repeat_png = DIR_RENDERS / f"baseline_{stage_name}_{kind}_repeat.png"
    spec = {'''

NEW_SPEC_HEAD = r'''def probe_spec(stage_name, kind, timed_frames=None):
    """The whole description of one governed render: stage, renderer, lighting, camera, exposure and readiness.

    The camera is the capture suite's hero camera and the framing margin is the capture suite's margin, not a
    second framing of the benchmark's own. Two instruments that time the same renderer are only allowed to be
    required to agree if they are pointing at the same thing, and the agreement between this probe and the
    isolated samples-per-pixel sweep is a bar in this run.

    It is a function rather than a literal inside the probe runner because the member-facing render command
    renders from it too. A second description of the same render, kept in step by hand, is how the deployed path
    came to differ from the measured one in nine dimensions at once."""
    record_path = DIR_REPORTS / f"latency_{stage_name}_{kind}.json"
    out_png = DIR_RENDERS / f"baseline_{stage_name}_{kind}.png"
    repeat_png = DIR_RENDERS / f"baseline_{stage_name}_{kind}_repeat.png"
    spec = {'''

OLD_SPEC_TAIL = r'''        "require_distinct_frames": RENDER_FRAME_DISTINCT, "milestones": LATENCY_MILESTONES,
    }
    spec_path = DIR_CAPTURE / f"latency_spec_{stage_name}_{kind}.json"
    atomic_write_text(spec_path, json.dumps(spec, indent=2))
'''

NEW_SPEC_TAIL = r'''        "require_distinct_frames": RENDER_FRAME_DISTINCT, "milestones": LATENCY_MILESTONES,
    }
    if timed_frames is not None:
        spec["timed_frames"] = int(timed_frames)
    spec_path = DIR_CAPTURE / f"latency_spec_{stage_name}_{kind}.json"
    atomic_write_text(spec_path, json.dumps(spec, indent=2))
    return spec, spec_path, out_png, repeat_png, record_path

def run_probe(stage_name, kind, device_index, cache_dir):
    """Launch one probe step for one stage and launch kind, follow its milestone announcements live, attribute GPU memory to it through its own environment token, and return the parsed record."""
    spec, spec_path, out_png, repeat_png, record_path = probe_spec(stage_name, kind)
'''

OLD_GOVERNED_ROWS = r'''kit_governed_rows = [r for r in kit_launch_rows if r["governed"]]
kit_tool_rows = [r for r in kit_launch_rows if not r["governed"] and (r["error_records"] or r["tracebacks"])]
'''

NEW_GOVERNED_ROWS = r'''kit_governed_rows = [r for r in kit_launch_rows if r["governed"]]
# Every Kit launch in this run goes through src/kit_app.py, the member-facing render command included, which is
# what removed the exemption that used to sit in this report rather than a decision to stop reporting it. A launch
# that emitted no startup report either never reached the contract or is a second application nobody chose, and
# both of those are findings rather than context.
kit_ungoverned_rows = [r for r in kit_launch_rows if not r["governed"]]
assert not kit_ungoverned_rows, (
    f"{len(kit_ungoverned_rows)} Kit launch(es) started without going through the experience contract: "
    + "; ".join(f"{r['label']} (exit {r['exit_code']}, {r['error_records']} error record(s), {r['tracebacks']} traceback(s))"
                for r in kit_ungoverned_rows[:5])
    + ". Every launch this run makes is configured by that contract, so an unreported one is an application whose "
      "extension set, render settings and error policy nobody chose, and its frames are not comparable with the rest")
'''

OLD_EXEMPTION = r'''    "ungoverned_launches_with_records": [{"label": r["label"], "error_records": r["error_records"], "tracebacks": r["tracebacks"],
                                          "note": "an external tool's own Kit process; this notebook does not choose its application configuration, so its records are reported and not gated"}
                                         for r in kit_tool_rows],
'''

NEW_EXEMPTION = r'''    "ungoverned_launches": {"count": len(kit_ungoverned_rows),
                            "note": ("every Kit launch of this run, the member-facing render command included, starts from the "
                                     "experience contract above and is judged by the bars above. The previous revision carried an "
                                     "exemption here for the tool's own application; the tool now runs this run's renderer, so "
                                     "there is no configuration this notebook does not own and nothing left to exempt")},
'''


def _knobs(nb: Notebook) -> None:
    """The tool check stops being a smoke test, so it gains the bars a measurement needs."""
    nb.sub(
        'RENDER_TOOL_PATH_CHECK = knob("RENDER_TOOL_PATH_CHECK", "1", as_bool, source_note="one jwst-gui render on the first stage, kept because the tool is the command members actually type and its wall clock is the only evidence the deployed path still works; it is excluded from the per-stage renderer medians")',
        'RENDER_TOOL_PATH_CHECK = knob("RENDER_TOOL_PATH_CHECK", "1", as_bool, source_note="one jwst-gui render on the first stage. The command members type is now pointed at this run\'s published render specification, so it starts the same Kit experience and runs the same probe as every governed launch, and the check is evidence that the deployed path produces this study\'s picture rather than evidence that some picture appeared. Its wall clock stays out of the per-stage renderer medians, because it carries the wrapper\'s own preflight and scheduling as well as the render")\n'
        'RENDER_TOOL_FRAMES = knob("RENDER_TOOL_FRAMES", 4, int, units="frames", source_note="timed frames the tool launch holds its renderer for. The governed probes take LATENCY_PERSISTENT_FRAMES because they are the timing instrument; this launch is a path check and needs only enough resident frames for the readiness gate to have something to settle on. Four keeps it near the 44 to 46s the tool launch has historically taken, so a hang is still what the deadline catches rather than a longer render")\n'
        'RENDER_TOOL_AGREE_NOISE_X = knob("RENDER_TOOL_AGREE_NOISE_X", 2.0, float, units="multiples of the governed pair\'s own difference", source_note="how far the tool\'s frame may sit from the governed frame of the same stage, in units of how far the two governed launches of that stage sit from each other. Two independent path-traced accumulations of one scene differ by their own sampling noise, and that difference is measured in this run rather than assumed, so the bar follows the sample count instead of being a level someone picked. Twice it passes a genuine repeat and fails anything that moved the lighting, the exposure or the camera: the previous revision\'s tool frame differed from the governed one by 6.58 percentage points of saturation and a factor of 14 in mean, which is orders above any sampling difference")\n'
        'RENDER_TOOL_AGREE_FLOOR = knob("RENDER_TOOL_AGREE_FLOOR", 0.01, float, units="decades of log10 radiance", source_note="the smallest tool-to-governed difference this bar will fail on. Without a floor, two governed launches that happened to agree unusually closely would set an unreachable bar for a third render of the same scene, and the check would then be measuring the luck of one pair rather than the deployment path")')


def _spec_builder(nb: Notebook) -> None:
    """The specification the tool renders from is built by the function that builds the governed one."""
    nb.sub(OLD_SPEC_HEAD, NEW_SPEC_HEAD)
    nb.sub(OLD_SPEC_TAIL, NEW_SPEC_TAIL)
    nb.sub('print("8.3.5 Probe & Render Job Runners: defined run_probe, run_render_job")',
           'print("8.3.5 Probe & Render Job Runners: defined probe_spec, run_probe, run_render_job")')


def _deployment_check(nb: Notebook) -> None:
    """Two assertions about a different renderer become this renderer's own gates."""
    nb.sub(OLD_CHECK, NEW_CHECK)


def _clean_start(nb: Notebook) -> None:
    """With one renderer there is no ungoverned launch to exempt, so the exemption goes and its absence is asserted."""
    nb.sub(
        "# external render tool starts its own Kit process from its own experience; its records are reported separately\n"
        "# rather than folded into a bar over configuration this notebook does not own.",
        "# member-facing render command starts the same application from the same contract, so its launch is governed\n"
        "# like every other and there is no longer a category of launch this bar declines to judge.")
    nb.sub(OLD_GOVERNED_ROWS, NEW_GOVERNED_ROWS)
    nb.sub(OLD_EXEMPTION, NEW_EXEMPTION)
    nb.sub(
        '    + (f"{len(kit_tool_rows)} launch(es) outside this configuration (the external render tool\'s own Kit process) carried "\n'
        '       f"{sum(r[\'error_records\'] for r in kit_tool_rows)} error-severity record(s); they are reported in `kit_start.json` and do not feed the bar, "\n'
        '       "because this notebook does not choose that process\'s extensions. " if kit_tool_rows else "")',
        '    + ("Every launch in the journal is one of these, the member-facing render command included: it renders from this "\n'
        '       "run\'s published specification and so starts from this same contract, which is why the exemption the previous "\n'
        '       "revision reported here for an external process\'s own Kit application has nothing left to cover. ")')


def apply(nb: Notebook) -> None:
    _knobs(nb)
    _spec_builder(nb)
    _deployment_check(nb)
    _clean_start(nb)
