#!/usr/bin/env python3
"""W4: renderer benchmark validity, in-container NVTX, a widened Nsight trace, and a real GPU health baseline.

Closes P0-04, P1-03 and P1-04. The benchmark's readiness gate used to be "the colour buffer is not black",
which admits a frame whose materials are still compiling and whose assets are still streaming; the launch
regimes were pooled into one median across stages and devices; the reported lane count was the configured
lane count rather than a measured concurrency; the NVTX evidence came from Kit alone with no frame identity
in it; the Nsight trace carried two API domains; and the health diagnostic ran at its lowest level with its
device scoping silently ignored. Each of those is replaced by something measured here.
"""
TITLE = "residency readiness, unpooled launch regimes, measured concurrency, frame-identified NVTX, widened trace, level-3 health"


# ---------------------------------------------------------------------------------------------- knobs
BENCH_KNOBS = '''
# G1-06 renderer benchmark validity knobs. The old readiness condition was a non-black frame, which a stage
# whose materials are still compiling satisfies immediately; these are the conditions that say the renderer is
# resident, plus the tolerances the launch regimes have to agree inside before any of them is called a render cost.
RENDER_READY_STABLE_FRAMES = knob("RENDER_READY_STABLE_FRAMES", 2, int, units="frames", source_note="consecutive frames that must come back identical at a held view before timing starts. Measured on this build: once a stage is resident a repeated step at an unchanged view re-presents the finished accumulation byte for byte, so an unchanged digest is evidence that nothing is still streaming or compiling into the frame, and a changed one is evidence that something is")
RENDER_READY_FRAME_TIME_TOL = knob("RENDER_READY_FRAME_TIME_TOL", 0.15, float, source_note="largest accepted improvement, window median against window median, before the advancing-view warmup is declared steady. Warming is a trend and not a spread: a first compile or a still-filling texture cache makes each window of frames cheaper than the one before it, while a settled renderer scatters symmetrically around its cost, so the condition is that the trailing window is no more than this fraction faster than the window before it. Measured at 16 spp on this build, consecutive single frames scatter by 60 percent, so a spread test over two frames would never terminate and would have been testing the noise rather than the warming")
RENDER_READY_ASSERT_MATERIAL_SETTINGS = knob("RENDER_READY_ASSERT_MATERIAL_SETTINGS", "1", as_bool, source_note="read back the settings that decide whether material loading is synchronous with the frame and whether any material is being skipped. A benchmark that renders with materials skipped is fast and meaningless, and the two skip controls are regular settings that any config layer can set")
RENDER_REGIMES = knob("RENDER_REGIMES", "cold_launch,cache_warm_launch,steady_state", source_note="the three timing regimes reported separately and never pooled: the first accumulation of a launch against an empty shader cache, the first accumulation of a launch against a filled one, and the frames of an already-resident renderer").split(",")
RENDER_COLD_WARM_AGREE_TOL = knob("RENDER_COLD_WARM_AGREE_TOL", 0.10, float, source_note="largest accepted relative difference between the steady-state frame time measured after a cold launch and after a cache-warm launch on the same stage and device. The shader cache changes what startup costs, not what a resident renderer costs, so a difference above this band means one of the two series was still warming and its frames are not steady-state")
PROBE_SWEEP_AGREE_TOL = knob("PROBE_SWEEP_AGREE_TOL", 0.10, float, source_note="largest accepted relative difference between the probe's steady frame time and the isolated sweep's frame time at the same stage, camera, resolution, renderer settings and sample count. Until the two instruments agree inside this band the sweep is the timing source of record and the probe's number is provisional, which is stated in the report rather than left to the reader")
RENDER_NVTX = knob("RENDER_NVTX", "1", as_bool, source_note="push NVTX ranges from inside the container process. Nsight profiles that process and not this notebook, so a range pushed here is the only way a trace can be aligned to a named stage of the render loop; measured on this build, enabling Carbonite's nvtx profiler backend also forwards Kit's own zones, which is where the shader-compilation and pipeline-creation evidence comes from")
RENDER_NVTX_ZONES = knob("RENDER_NVTX_ZONES", "stage_open,asset_ready,shader_ready,accumulation,annotator_readback,file_write", source_note="the render-loop stages each given their own NVTX range inside the container; every per-frame range carries the frame id and the sample count in its name so a range in the trace identifies which recorded frame it is").split(",")
RENDER_NVTX_BACKEND = knob("RENDER_NVTX_BACKEND", "nvtx", source_note="Carbonite profiler backend the probe starts with; the plugin that forwards carb profiler zones to NVTX ships in this container and was verified to land both its own ranges and Kit's internal zones in an Nsight capture")
'''

NSYS_DCGM_KNOBS = '''
# Widened Nsight trace and a real health baseline. The trace used to carry two API domains, which cannot show
# where a path-traced frame's time goes on a Vulkan-backed renderer, and the diagnostic ran at its lowest level
# with a device scope the tool announced it was ignoring.
NSYS_GPU_METRICS = knob("NSYS_GPU_METRICS", "cuda-visible", source_note="devices Nsight samples hardware counters on. Scoped to the visible device rather than all, so the sampler never touches a card this run was not granted")
NSYS_GPU_METRICS_HZ = knob("NSYS_GPU_METRICS_HZ", 10000, int, units="Hz", source_note="hardware counter sampling rate; the default, kept explicit because it decides the time resolution the trace can attribute a frame at")
NSYS_NVTX_CORRELATE = knob("NSYS_NVTX_CORRELATE", "1", as_bool, source_note="correlate the accumulation ranges recovered from the trace against the frame rows of the profiled probe's own record. Without this the trace is an artifact nobody checked; with it, a frame in the sidecar maps to a named range in GPU execution and the two durations are compared")
NSYS_CORRELATE_TOL = knob("NSYS_CORRELATE_TOL", 0.35, float, source_note="largest accepted relative difference between an accumulation range's duration in the trace and the same frame's recorded step time. The band is wide on purpose: the profiled launch carries instrumentation overhead the timed launches do not, so this checks that the trace describes the same frames, not that a profiled frame costs the same as an unprofiled one")
DCGM_DMON = knob("DCGM_DMON", "1", as_bool, source_note="stream device health counters for the duration of the samples-per-pixel benchmark. The diagnostic is a point in time before the benchmark; a thermal or clock excursion during it would otherwise leave no trace at all")
DCGM_DMON_FIELDS = knob("DCGM_DMON_FIELDS", "203,204,155,150,100,101,252,1001,1002", source_note="dcgm field ids streamed during the benchmark: gpu and memory utilisation, power draw, gpu temperature, sm and memory clocks, memory temperature, and the graphics and sm activity ratios. Clock and power together are what distinguish a slow frame from a throttled device")
DCGM_DMON_INTERVAL_MS = knob("DCGM_DMON_INTERVAL_MS", 1000, int, units="ms", source_note="sampling interval of the health stream during the benchmark")
DCGM_SEPARATE_STEP = knob("DCGM_SEPARATE_STEP", "1", as_bool, source_note="run the diagnostic as its own Slurm step rather than from the notebook process, so its cost is accounted against a step of its own and the record can show it did not overlap any benchmark block")
'''


def _knobs(nbk):
    nbk.sub("# Image-content floors applied to every rendered frame; 8-bit saturation and black levels are knobs.",
            BENCH_KNOBS.strip("\n") + "\n\n# Image-content floors applied to every rendered frame; 8-bit saturation and black levels are knobs.")
    nbk.sub('DCGM_TIMEOUT_S = knob("DCGM_TIMEOUT_S", 300.0, float, units="s")',
            'DCGM_TIMEOUT_S = knob("DCGM_TIMEOUT_S", moded(2400.0, 2400.0), float, units="s", source_note="host deadline for one device\'s diagnostic. Level 3 runs the hardware and stress suites rather than the software checks alone, and it is minutes rather than seconds; the ceiling is sized for that and is not reduced in the quick mode, because a diagnostic that is cut short is not a health baseline")'
            + NSYS_DCGM_KNOBS.rstrip("\n"))
    nbk.sub('DCGM_DIAG_LEVEL = knob("DCGM_DIAG_LEVEL", 1, int, valid="1|2|3", source_note="dcgmi -r level; 1 is the quick software and basic health pass")',
            'DCGM_DIAG_LEVEL = knob("DCGM_DIAG_LEVEL", 3, int, valid="1|2|3", source_note="dcgmi -r level. Level 1 is the software and basic-health pass and was what this notebook ran; it exercises none of the hardware the benchmark then measures, so a device with a memory or a power-delivery fault passes it. Level 3 adds the hardware and stress suites, which is the level at which a pass is evidence about the device the timings came from")')
    nbk.sub('NSYS_TRACE = knob("NSYS_TRACE", "cuda,nvtx"',
            'NSYS_TRACE = knob("NSYS_TRACE", "cuda,cuda-hw,nvtx,vulkan,vulkan-annotations,opengl"')
    # The sweep's stage was a literal in the middle of its spec, which is the one field the probe-versus-sweep
    # agreement has to be able to name from both sides.
    nbk.sub('SWEEP_SPP_LIST = [int(x) for x in knob("SWEEP_SPP_LIST"',
            'SWEEP_STAGE = knob("SWEEP_STAGE", "scene_check_model_a", source_note="stage the samples-per-pixel benchmark runs on. Named rather than inlined because the persistent-renderer probe is required to agree with this benchmark at a matched configuration, and a comparison whose stage is a literal buried in one of the two specs cannot be asserted to match")\nSWEEP_SPP_LIST = [int(x) for x in knob("SWEEP_SPP_LIST"')
    nbk.sub('    "stage_path": str(CHECK_STAGES["scene_check_model_a"]), "width": RENDER_W, "height": RENDER_H,',
            '    "stage_path": str(CHECK_STAGES[SWEEP_STAGE]), "width": RENDER_W, "height": RENDER_H,')
    nbk.sub('import re                                          # text parsing for usda normalization and log scraping',
            'import re                                          # text parsing for usda normalization and log scraping\nimport csv                                         # reading the Nsight range summary back for the frame-to-trace correlation')
    nbk.sub('source_note="documented deviation from the review\'s osrt request:',
            'source_note="the renderer is Vulkan-backed and its ray tracing runs through OptiX on top of CUDA, so cuda alone shows the compute launches and none of the graphics submission that a path-traced frame actually spends its time in; cuda-hw adds the hardware work behind those launches and the vulkan and opengl domains add the submission and present path, with vulkan-annotations picking up the debug labels the renderer attaches to its own passes. This build exposes no OptiX trace domain, so OptiX work appears as the CUDA and hardware activity it is dispatched as. OS-runtime tracing remains a documented deviation from the review\'s request:')


# ---------------------------------------------------------------------------------------------- probe
NVTX_HELPERS = '''
NVTX_ZONES = spec["nvtx_zones"]
_nvtx_log = []

class zone:
    """One named NVTX range around a stage of the render loop, recorded on the host side as well.

    Nsight profiles the container process, not the notebook, so a range has to be pushed from in here to appear
    in a trace at all. The range name carries the frame id and the sample count, because a trace full of
    identically named accumulation ranges cannot be aligned to the rows of a render sidecar; with the id in the
    name, a frame in the record maps to one range in GPU execution. The same open and close times are appended
    to the record, which is what the notebook correlates the trace against."""

    def __init__(self, name, **tags):
        assert name in NVTX_ZONES, f"NVTX zone {name!r} is not one of the declared zones {NVTX_ZONES}; the trace and the record would disagree about what was instrumented"
        self.label = name + "".join(f" {k}={v}" for k, v in sorted(tags.items()))
        self.tags = dict(tags, zone=name)

    def __enter__(self):
        self.t0 = time.time()
        if NVTX_ENABLED:
            carb.profiler.begin(1, self.label)
        return self

    def __exit__(self, *exc):
        if NVTX_ENABLED:
            carb.profiler.end(1)
        _nvtx_log.append({**self.tags, "label": self.label, "start": round(self.t0, 6), "end": round(time.time(), 6)})
        return False

'''

READINESS_HELPERS = '''
def renderer_readback():
    """Read back the two renderer settings a timing claim depends on. The settings layer accepts an unknown
    render-mode token silently and leaves the previous mode running, and opening a stage re-applies the
    /rtx-defaults branch over /rtx, so neither of these is safe to set once and assume."""
    return {"rendermode": settings.get("/rtx/rendermode"), "totalSpp": settings.get("/rtx/pathtracing/totalSpp")}

def assert_renderer(where):
    """Fail with the frame identified rather than let a frame rendered under different settings into the series."""
    back = renderer_readback()
    assert back["rendermode"] == spec["render_mode"] and back["totalSpp"] == int(spec["spp"]), f"at {where} the renderer reads back {back} against the requested mode {spec['render_mode']} at {spec['spp']} spp; this frame was not rendered under the settings the measurement claims"
    return back

def material_loading_state():
    """The settings that decide whether the frame this benchmark times contains its materials at all.

    Two of these are skip controls: a config layer or a command line can tell the renderer to load no materials
    or only those matching a pattern, and the result renders fast, looks plausible in a thumbnail, and is not the
    asset. The other two say material loading is synchronous with the hydra sync, which is what makes a delivered
    frame evidence that its materials finished compiling."""
    return {"skip_material_loading": bool(settings.get("/app/renderer/skipMaterialLoading")),
            "skip_material_loading_regex": settings.get("/app/renderer/skipMaterialLoadingRegex") or "",
            "allow_material_loading_regex": settings.get("/app/renderer/allowMaterialLoadingRegex") or "",
            "material_sync_loads": bool(settings.get("/rtx/hydra/materialSyncLoads")),
            "per_material_sync_loads": bool(settings.get("/rtx/hydra/perMaterialSyncLoads")),
            "mdl_material_warmup": bool(settings.get("/rtx/hydra/mdlMaterialWarmup")),
            "progressive_scene_load": bool(settings.get("/rtx/hydra/progressiveSceneLoad"))}

def stage_load_state():
    """Kit's own asset-streaming counters, which are the explicit form of the question the old non-black frame
    test was asking badly. get_stage_loading_status reports what the stage is still fetching and
    get_stage_streaming_status reports what the renderer is still streaming in behind it."""
    message, loaded, total = ctx.get_stage_loading_status()
    streaming = ctx.get_stage_streaming_status()
    return {"message": str(message), "files_loaded": int(loaded), "files_total": int(total),
            "streaming": [int(v) for v in streaming] if isinstance(streaming, (list, tuple)) else streaming,
            "assets_idle": int(loaded) == 0 and int(total) == 0}

def wait_for_residency():
    """Hold the view still until the renderer is resident, then hold nothing still and wait until it is steady.

    Two different questions, and the old gate asked neither. The first is whether the frame is complete: assets
    finished streaming, materials finished compiling, and the pixels stopped changing. At a fixed view this build
    re-presents the finished accumulation instead of re-rendering it, so once the content has settled consecutive
    frames are identical byte for byte, and a frame that still differs from its predecessor is a frame something
    was still loading into. The second is whether the cost has stopped falling: the first accumulations of a
    launch carry first-compile and first-upload work, so the warmup advances the view exactly as the timed series
    will and ends only when a window of frames is no cheaper than the window before it. Warming is a trend and
    not a spread, which is what this compares; at low sample counts consecutive single frames scatter by more
    than any warming trend, so a spread test would be measuring the noise."""
    detail = {"materials": material_loading_state()}
    if spec["assert_material_settings"]:
        m = detail["materials"]
        assert not m["skip_material_loading"], "the renderer is configured to skip material loading, so the frames this benchmark would time do not contain the asset's materials"
        assert not m["skip_material_loading_regex"], f"a material-loading skip pattern is active ({m['skip_material_loading_regex']!r}); some of this asset's materials would be absent from every timed frame"
        assert not m["allow_material_loading_regex"], f"a material-loading allow pattern is active ({m['allow_material_loading_regex']!r}), so only the materials it matches would be present in a timed frame"
        assert m["material_sync_loads"], "material loading is not synchronous with the hydra sync on this build, so a delivered frame is not evidence that its materials finished compiling and the readiness gate below would be measuring nothing"

    identical, last_digest, settle_rows = 0, None, []
    for attempt in range(1, int(spec["ready_max_steps"]) + 1):
        step_s, annot_s, frame, digest = render_frame(base_az_deg)
        loads = stage_load_state()
        lit = bool(frame.size) and int(frame[..., :3].max()) > 0
        identical = identical + 1 if (digest == last_digest and lit and loads["assets_idle"]) else 0
        last_digest = digest
        settle_rows.append({"attempt": attempt, "step_s": round(step_s, 4), "digest": digest, "lit": lit,
                            "assets_idle": loads["assets_idle"], "files_total": loads["files_total"],
                            "consecutive_identical": identical})
        print(f"probe residency attempt {attempt}: {step_s:.3f}s, digest {digest}, assets idle {loads['assets_idle']}, {identical} consecutive identical frame(s)", flush=True)
        if identical >= int(spec["ready_stable_frames"]) - 1:
            break
    assert identical >= int(spec["ready_stable_frames"]) - 1, f"the frame never stopped changing at a held view: {int(spec['ready_stable_frames'])} consecutive identical frames were required and the longest run in {len(settle_rows)} attempt(s) was {max(r['consecutive_identical'] for r in settle_rows) + 1}, with the last asset-streaming state {stage_load_state()}. Something is still loading into every frame, so none of them is a render measurement"
    detail["residency"] = settle_rows
    detail["assets"] = stage_load_state()

    az, steady_rows, window_n, improvement = base_az_deg, [], int(spec["ready_stable_frames"]), None
    for attempt in range(1, int(spec["ready_max_steps"]) + 1):
        az += view_step_deg
        step_s, annot_s, _, digest = render_frame(az)
        steady_rows.append({"attempt": attempt, "az_deg": round(az, 3), "frame_s": round(step_s + annot_s, 5), "digest": digest})
        times = [r["frame_s"] for r in steady_rows]
        if len(times) >= 2 * window_n:
            recent = float(np.median(times[-window_n:]))
            earlier = float(np.median(times[-2 * window_n:-window_n]))
            improvement = (earlier - recent) / max(earlier, 1e-9)
            steady_rows[-1]["window_improvement"] = round(improvement, 4)
        print(f"probe steady attempt {attempt}: {step_s + annot_s:.3f}s at azimuth {az:.1f} deg" + (f", trailing window {improvement * 100:+.0f} percent against the one before it" if improvement is not None else ", collecting the first two windows"), flush=True)
        if improvement is not None and improvement <= float(spec["ready_frame_time_tol"]):
            break
    assert improvement is not None and improvement <= float(spec["ready_frame_time_tol"]), f"the frame cost never stopped falling: after {len(steady_rows)} advancing-view frame(s) the trailing {window_n}-frame window was still {improvement if improvement is None else improvement * 100:.0f} percent cheaper than the window before it against a {float(spec['ready_frame_time_tol']) * 100:.0f} percent band, so the renderer was still warming when timing would have started. Frame costs so far: {[r['frame_s'] for r in steady_rows]}"
    detail["steady"] = steady_rows
    detail["steady_criterion"] = {"window_frames": window_n, "final_window_improvement": improvement,
                                  "tolerance": float(spec["ready_frame_time_tol"]),
                                  "note": "the warmup ends when a window of frames is no more than the tolerance cheaper than the window before it; warming is a downward trend and a settled renderer scatters symmetrically, so the comparison is between window medians rather than between single frames"}
    return az, detail

'''

PRODUCT_HELPERS = '''
def make_products():
    """Create the render product and its annotators, and return them with a token identifying this instance.

    Products are destroyed and recreated between the regimes rather than reused. An annotator holds the buffer it
    last read and a product holds the accumulation it last finished, so a regime that inherits both can be handed
    a finished frame at a cost that belongs to the regime before it. Recreating them is the explicit reset."""
    global _product_generation
    _product_generation += 1
    product = rep.create.render_product("/World/_ProbeCam", (int(spec["width"]), int(spec["height"])))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
    hdr.attach([product])
    print(f"probe render product generation {_product_generation} created at {spec['width']}x{spec['height']}", flush=True)
    return product, rgb, hdr

def drop_products(product, annotators):
    """Detach the annotators and destroy the product, so nothing of this regime's accumulation survives into the next."""
    for annotator in annotators:
        annotator.detach()
    product.destroy()
    print(f"probe render product generation {_product_generation} destroyed", flush=True)

'''


def _probe(nbk):
    # The probe grows three things: NVTX ranges pushed from the process nsys actually profiles, a readiness gate
    # made of explicit conditions, and a product lifecycle that does not let one regime inherit another's frame.
    nbk.sub('''                 "focal_mm", "h_aperture_mm", "frame_margin", "warmup_updates", "max_asset_load_s", "warmup_frames", "timed_frames", "seed",
                 "out_png", "repeat_png", "record_path", "ready_max_steps", "view_step_deg", "require_distinct_frames", "elev_deg", "milestones"):''',
            '''                 "focal_mm", "h_aperture_mm", "frame_margin", "warmup_updates", "max_asset_load_s", "warmup_frames", "timed_frames", "seed",
                 "out_png", "repeat_png", "record_path", "ready_max_steps", "view_step_deg", "require_distinct_frames", "elev_deg", "milestones",
                 "nvtx", "nvtx_zones", "nvtx_backend", "ready_stable_frames", "ready_frame_time_tol", "assert_material_settings"):''')

    nbk.sub('''sim = SimulationApp({"headless": True, "width": int(spec["width"]), "height": int(spec["height"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"])})
mark("kit_initialized")''',
            '''# The profiler backend is chosen here and nowhere later: it is read once at Carbonite startup, so a backend
# set after the application exists is set for nothing. With the nvtx backend selected, Kit's own zones reach the
# trace as well as this script's, which is where the shader-compilation and pipeline-creation evidence comes from.
NVTX_ENABLED = bool(spec["nvtx"])
sim = SimulationApp({"headless": True, "width": int(spec["width"]), "height": int(spec["height"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"]),
                     **({"profiler_backend": spec["nvtx_backend"]} if NVTX_ENABLED else {})})
mark("kit_initialized")''')

    nbk.sub('''import carb
import math
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux
''',
            '''import carb
import carb.profiler
import math
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux
''' + NVTX_HELPERS)

    nbk.sub('''assert ctx.open_stage(spec["stage_path"]), f"could not open {spec['stage_path']}"
stage = ctx.get_stage()
mark("stage_opened")''',
            '''with zone("stage_open", stage=spec["stage"]):
    assert ctx.open_stage(spec["stage_path"]), f"could not open {spec['stage_path']}"
stage = ctx.get_stage()
mark("stage_opened")''')

    # The readiness and product helpers need render_frame and the camera, so they are defined where those are.
    nbk.sub('''settings.set("/exts/omni.replicator.core/maxAssetLoadingTime", float(spec["max_asset_load_s"]))
for _ in range(int(spec["warmup_updates"])):
    sim.update()
rp = rep.create.render_product("/World/_ProbeCam", (int(spec["width"]), int(spec["height"])))
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach([rp])
hdr_annot = rep.AnnotatorRegistry.get_annotator("HdrColor")
hdr_annot.attach([rp])
rt_subframes = int(spec["rt_subframes"])
renderer_readback = apply_renderer()
print(f"probe renderer confirmed {renderer_readback}", flush=True)
''',
            READINESS_HELPERS + PRODUCT_HELPERS + '''settings.set("/exts/omni.replicator.core/maxAssetLoadingTime", float(spec["max_asset_load_s"]))
for _ in range(int(spec["warmup_updates"])):
    sim.update()
_product_generation = 0
rt_subframes = int(spec["rt_subframes"])
rp, rgb_annot, hdr_annot = make_products()
renderer_confirmed = apply_renderer()
print(f"probe renderer confirmed {renderer_confirmed}", flush=True)
''')

    # One readback path for the whole script: apply the recipe, then verify it through the same assertion every
    # frame uses, so a settings revert cannot be caught in one place and missed in the other.
    nbk.sub('''    rep.settings.set_render_pathtraced(samples_per_pixel=int(spec["spp"]))
    readback = {"rendermode": settings.get("/rtx/rendermode"), "totalSpp": settings.get("/rtx/pathtracing/totalSpp")}
    assert readback["rendermode"] == spec["render_mode"], f"render mode {spec['render_mode']} was rejected by this build, the renderer is still {readback['rendermode']}"
    assert readback["totalSpp"] == int(spec["spp"]), f"sample count {spec['spp']} did not take: {readback}"
    return readback''',
            '''    rep.settings.set_render_pathtraced(samples_per_pixel=int(spec["spp"]))
    return assert_renderer("the path-traced recipe was just applied")''')

    nbk.sub('''def render_frame(az_deg):
    """Advance the view, render one frame, and return its wall clock with the digest of the pixels that came back. The path tracer stops once it reaches the configured total, so a step at an unchanged view re-presents the finished buffer instead of rendering; the digest is what proves which of the two happened."""
    place_camera(az_deg)
    t_frame = time.time()
    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    step_s = time.time() - t_frame
    t_annot = time.time()
    data = np.asarray(rgb_annot.get_data())
    return step_s, time.time() - t_annot, data, hashlib.sha256(data.tobytes()).hexdigest()[:16] if data.size else "empty"
''',
            '''_frame_counter = itertools.count()
frame_readbacks = []

def render_frame(az_deg, phase="untimed"):
    """Advance the view, render one frame, and return its wall clock with the digest of the pixels that came back. The path tracer stops once it reaches the configured total, so a step at an unchanged view re-presents the finished buffer instead of rendering; the digest is what proves which of the two happened. The renderer settings are read back on every frame rather than once per launch, because a stage open or a settings layer can revert them between frames and a series that averaged over such a revert would report a sample count it never rendered at."""
    frame_id = next(_frame_counter)
    place_camera(az_deg)
    t_frame = time.time()
    with zone("accumulation", frame=frame_id, spp=int(spec["spp"]), phase=phase):
        rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
    step_s = time.time() - t_frame
    t_annot = time.time()
    with zone("annotator_readback", frame=frame_id, spp=int(spec["spp"])):
        data = np.asarray(rgb_annot.get_data())
    frame_readbacks.append({"frame": frame_id, "phase": phase, **assert_renderer(f"frame {frame_id} ({phase})")})
    return step_s, time.time() - t_annot, data, hashlib.sha256(data.tobytes()).hexdigest()[:16] if data.size else "empty"
''')

    nbk.sub('''import hashlib
import json
import os
import subprocess
import time

T = {"container_ready": time.time()}''',
            '''import hashlib
import itertools
import json
import os
import subprocess
import time

T = {"container_ready": time.time()}''')

    # Residency replaces the non-black gate, and the regimes get their own products.
    nbk.sub('''# Initialisation carries orchestrator startup, the asset-load wait, and first shader compilation, and it is deliberately taken before the first_render_begins mark: at the extension default asset-loading ceiling this work landed inside the first timed frame and made a 330s asset load look like render cost. It ends when the colour buffer first carries signal rather than after a fixed step count, because a renderer with geometry still streaming returns an all-black frame and no error, and a black frame is not a render measurement.
t_init = time.time()
ready_steps, ready_max = 0, int(spec["ready_max_steps"])
ready_frame = np.zeros(0)
while ready_steps < ready_max:
    _, _, ready_frame, _ = render_frame(base_az_deg + ready_steps * view_step_deg)
    ready_steps += 1
    if ready_frame.size and int(ready_frame[..., :3].max()) > 0:
        break
init_step_s = time.time() - t_init
assert ready_frame.size and int(ready_frame[..., :3].max()) > 0, f"the colour buffer was still black after {ready_steps} readiness step(s) over {init_step_s:.1f}s; the scene never finished loading"
assert init_step_s < float(spec["max_asset_load_s"]), f"initialisation took {init_step_s:.1f}s against a {spec['max_asset_load_s']}s asset-load ceiling; assets were still loading when timing began"
print(f"probe initialisation {init_step_s:.1f}s over {ready_steps} readiness step(s), colour peak {int(ready_frame[..., :3].max())}, against a {spec['max_asset_load_s']}s asset-load ceiling", flush=True)

mark("first_render_begins")
waterfall_az = base_az_deg + ready_steps * view_step_deg
_, _, first_frame, first_digest = render_frame(waterfall_az)
mark("renderer_completes")
mark("annotators_complete")
first_linear = np.asarray(hdr_annot.get_data())
Image.fromarray(encode_display(first_linear, spec)).save(spec["out_png"])
np.save(spec["out_png"] + ".linear.npy", first_linear)
first_hdr_stats = measure_hdr(first_linear, spec["sun_dir"], spec)
print(f"probe frame radiometry {first_hdr_stats}", flush=True)
mark("file_write_completes")
''',
            '''# Initialisation carries orchestrator startup, the asset-load wait, and first shader compilation, and it is deliberately taken before the first_render_begins mark: at the extension default asset-loading ceiling this work landed inside the first timed frame and made a 330s asset load look like render cost. What ends it is the residency gate, which is a set of stated conditions rather than the presence of light: assets reported idle by Kit's own streaming counters, material loading confirmed synchronous and unskipped, the frame identical to its predecessor at a held view, and a window of advancing-view frames no cheaper than the window before it.
t_init = time.time()
with zone("asset_ready", stage=spec["stage"]):
    ready_az, residency = wait_for_residency()
init_step_s = time.time() - t_init
ready_steps = len(residency["residency"]) + len(residency["steady"])
assert init_step_s < float(spec["max_asset_load_s"]), f"initialisation took {init_step_s:.1f}s against a {spec['max_asset_load_s']}s asset-load ceiling; assets were still loading when timing began"
print(f"probe residency reached in {init_step_s:.1f}s over {len(residency['residency'])} held-view and {len(residency['steady'])} advancing-view frame(s), the cost of the last window {residency['steady_criterion']['final_window_improvement'] * 100:+.0f} percent against the window before it, all inside a {spec['max_asset_load_s']}s asset-load ceiling", flush=True)

# Shaders are compiled by the frames above, so this is where that is true rather than assumed; the mark closes
# the range Kit's own compilation zones sit inside, which is what the trace is correlated against.
with zone("shader_ready", stage=spec["stage"]):
    sim.update()

# Every regime gets its own render product. The frame below is the first accumulation of a launch, which is the
# cold or the cache-warm number depending on which launch this is, and it must not be handed a finished
# accumulation that the residency gate already paid for.
drop_products(rp, (rgb_annot, hdr_annot))
rp, rgb_annot, hdr_annot = make_products()
launch_product_generation = _product_generation
apply_renderer()
mark("first_render_begins")
waterfall_az = ready_az + view_step_deg
launch_step_s, launch_annot_s, first_frame, first_digest = render_frame(waterfall_az, phase="launch_first_accumulation")
mark("renderer_completes")
mark("annotators_complete")
first_linear = np.asarray(hdr_annot.get_data())
with zone("file_write", frame="launch_first_accumulation"):
    Image.fromarray(encode_display(first_linear, spec)).save(spec["out_png"])
    np.save(spec["out_png"] + ".linear.npy", first_linear)
first_hdr_stats = measure_hdr(first_linear, spec["sun_dir"], spec)
print(f"probe frame radiometry {first_hdr_stats}", flush=True)
mark("file_write_completes")
''')

    nbk.sub('''# Persistent renderer: the process, the stage, the camera, and the render product are all already resident, so what is timed here is the renderer and nothing else. Each frame advances the camera azimuth, because this build stops accumulating once it reaches the configured sample count and a step at an unchanged view then re-presents the finished buffer in a fraction of the render time. The turntable capture jobs move the camera every frame for the same reason, so nothing artificial is introduced here.
view_az = waterfall_az
for w in range(int(spec["warmup_frames"])):
    view_az += view_step_deg
    render_frame(view_az)
    print(f"probe warmup {spec['stage']} {spec['kind']} frame {w + 1}/{spec['warmup_frames']} discarded", flush=True)
''',
            '''# Steady state: the process, the stage, the camera, and a freshly created render product are all resident, so
# what is timed here is the renderer and nothing else. This regime is reported separately from the launch frame
# above on every stage and device, because the two are different quantities and a median over both is neither.
# Each frame advances the camera azimuth, because this build stops accumulating once it reaches the configured
# sample count and a step at an unchanged view then re-presents the finished buffer in a fraction of the render
# time. The turntable capture jobs move the camera every frame for the same reason.
drop_products(rp, (rgb_annot, hdr_annot))
rp, rgb_annot, hdr_annot = make_products()
apply_renderer()
view_az = waterfall_az
for w in range(int(spec["warmup_frames"])):
    view_az += view_step_deg
    render_frame(view_az, phase="steady_warmup")
    print(f"probe warmup {spec['stage']} {spec['kind']} frame {w + 1}/{spec['warmup_frames']} discarded", flush=True)
''')

    nbk.sub('''    step_s, annot_s, last_frame, digest = render_frame(view_az)
    digests.append(digest)''',
            '''    step_s, annot_s, last_frame, digest = render_frame(view_az, phase="steady_state")
    digests.append(digest)''')

    nbk.sub('_, _, repeat_frame, repeat_digest = render_frame(waterfall_az)',
            '_, _, repeat_frame, repeat_digest = render_frame(waterfall_az, phase="determinism_pair")')

    nbk.sub('''    "init_step_s": round(init_step_s, 3), "ready_steps": ready_steps,''',
            '''    "init_step_s": round(init_step_s, 3), "ready_steps": ready_steps,
    "residency": residency, "ready_stable_frames": int(spec["ready_stable_frames"]),
    "ready_frame_time_tol": float(spec["ready_frame_time_tol"]),
    "launch_first_accumulation": {"step_s": round(launch_step_s, 5), "annotator_s": round(launch_annot_s, 5),
                                  "frame_s": round(launch_step_s + launch_annot_s, 5), "digest": first_digest,
                                  "product_generation": launch_product_generation,
                                  "note": "the first accumulation after this launch reached residency, on a render product created for it; this is the cold or the cache-warm number for this launch kind and it is never pooled with the steady-state frames"},
    "frame_settings_readback": frame_readbacks,
    "nvtx": {"enabled": NVTX_ENABLED, "backend": spec["nvtx_backend"] if NVTX_ENABLED else None,
             "zones": NVTX_ZONES, "ranges": _nvtx_log,
             "note": "ranges pushed from inside the container process, which is the process a profiler attaches to; every per-frame range carries the frame id and the sample count so a trace range maps to one row of frames"},
    "render_products": {"generations": _product_generation,
                        "note": "the render product and its annotators are destroyed and recreated between the readiness gate, the launch accumulation and the steady series, so no regime inherits a finished accumulation from the one before it"},
    "material_loading": residency["materials"], "asset_streaming": residency["assets"],''')


# ---------------------------------------------------------------------------------------------- analysis
REGIME_ANALYSIS = '''
# Three regimes, reported per stage and per device and never pooled. The launch accumulation of a cold-cache
# launch, the launch accumulation of a warm-cache launch, and the frames of an already-resident renderer are
# three different quantities; the previous sidecar reported one median over the last of them across every stage
# and both devices, which described neither device and no stage.
regime_rows = []
for (stage_name, kind), record in sorted(probe_records.items()):
    device_uuid, device_name = record["device"]["uuid"], record["device"]["name"]
    launch = record["launch_first_accumulation"]
    regime_rows.append({"stage": stage_name, "regime": kind, "device_uuid": device_uuid, "device_name": device_name,
                        "frames": 1, "median_s": launch["frame_s"], "min_s": launch["frame_s"], "max_s": launch["frame_s"],
                        "p95_s": launch["frame_s"], "cv": float("nan"), "spp": RENDER_SPP,
                        "what": "first accumulation after this launch reached residency"})
    steady = [f["frame_s"] for f in record["frames"]]
    _s = cp.asarray(steady)
    regime_rows.append({"stage": stage_name, "regime": f"steady_state_after_{kind}", "device_uuid": device_uuid,
                        "device_name": device_name, "frames": len(steady), "median_s": round(float(cp.median(_s)), 4),
                        "min_s": round(float(_s.min()), 4), "max_s": round(float(_s.max()), 4),
                        "p95_s": round(float(cp.percentile(_s, 95)), 4),
                        "cv": round(float(_s.std() / _s.mean()), 4) if _s.size > 1 else float("nan"),
                        "spp": RENDER_SPP, "what": "resident renderer, freshly created render product, advancing view"})
regime_df = cudf.DataFrame(regime_rows)

# The shader cache decides what a launch costs, not what a resident renderer costs. If the steady series taken
# after a cold launch and after a warm launch disagree by more than the declared band, one of them was still
# warming and calling it steady state would be wrong.
cold_kind, warm_kind_name = LATENCY_LAUNCH_KINDS[0], LATENCY_LAUNCH_KINDS[-1]
agreement_rows = []
for stage_name in sorted({s for s, _ in probe_records}):
    pair = {k: probe_records.get((stage_name, k)) for k in (cold_kind, warm_kind_name)}
    if not all(pair.values()):
        continue
    med = {k: float(np.median([f["frame_s"] for f in r["frames"]])) for k, r in pair.items()}
    rel = abs(med[cold_kind] - med[warm_kind_name]) / max(min(med.values()), 1e-9)
    agreement_rows.append({"stage": stage_name, f"steady_after_{cold_kind}_s": round(med[cold_kind], 4),
                           f"steady_after_{warm_kind_name}_s": round(med[warm_kind_name], 4),
                           "relative_difference": round(rel, 4), "tolerance": RENDER_COLD_WARM_AGREE_TOL,
                           "agree": bool(rel <= RENDER_COLD_WARM_AGREE_TOL),
                           "cold_device": pair[cold_kind]["device"]["name"], "warm_device": pair[warm_kind_name]["device"]["name"]})
cold_warm_agree = all(r["agree"] for r in agreement_rows) if agreement_rows else False
assert agreement_rows, f"no stage produced both a {cold_kind} and a {warm_kind_name} launch, so the steady-state agreement between them could not be measured"
_bad = [r for r in agreement_rows if not r["agree"]]
assert not _bad, "the steady-state frame time does not agree between the cold-cache and warm-cache launches on " + ", ".join(f"{r['stage']} ({r[f'steady_after_{cold_kind}_s']:.3f}s against {r[f'steady_after_{warm_kind_name}_s']:.3f}s, {r['relative_difference'] * 100:.0f} percent apart against a {RENDER_COLD_WARM_AGREE_TOL * 100:.0f} percent band)" for r in _bad) + "; a resident renderer should not care which shader cache it started from, so at least one of these series was still warming and is not a steady-state measurement"

# Concurrency is measured from the probe process intervals, exactly as the samples-per-pixel benchmark measures
# it from its block intervals, rather than reported as the lane count that was configured. A lane that never
# overlapped another is a sequential baseline and naming it parallel would invent a speedup that never happened.
_intervals = sorted((r["submitted_at"], r["submitted_at"] + r["wall_s"], r["device"]["uuid"]) for r in probe_records.values())
_edges = sorted({t for iv in _intervals for t in iv[:2]})
_samples = [sum(1 for s, e, _ in _intervals if s <= t < e) for t in _edges[:-1]]
baseline_concurrency = {
    "configured_gpu_lanes": GPU_LANES, "lane_threads_started": len(lane_threads),
    "measured_max_concurrency": max(_samples) if _samples else 0,
    "distinct_physical_gpu_uuids": sorted({iv[2] for iv in _intervals}),
    "physical_device_count": len({iv[2] for iv in _intervals}),
    "overlap_s": round(sum(_edges[i + 1] - _edges[i] for i, c in enumerate(_samples) if c > 1), 1),
    "probe_process_serial_sum_s": round(sum(e - s for s, e, _ in _intervals), 1),
    "wall_span_s": round((max(e for _, e, _ in _intervals) - min(s for s, _, _ in _intervals)) if _intervals else 0.0, 1),
    "method": "interval overlap over the probe process submit and exit timestamps, the same method the samples-per-pixel benchmark uses over its block intervals",
}
baseline_concurrency["regime"] = "concurrent_multi_device" if baseline_concurrency["measured_max_concurrency"] > 1 else "sequential_single_device_baseline"
if baseline_concurrency["measured_max_concurrency"] > 1:
    baseline_concurrency["speedup"] = round(baseline_concurrency["probe_process_serial_sum_s"] / max(baseline_concurrency["wall_span_s"], 1e-9), 2)
    baseline_concurrency["parallel_efficiency"] = round(baseline_concurrency["speedup"] / baseline_concurrency["measured_max_concurrency"], 3)
else:
    baseline_concurrency["speedup_note"] = "no two probe processes overlapped in time, so no speedup or parallel efficiency is reported; this is a sequential baseline over the launch series"

# Every timed frame read its own renderer settings back. A single readback per launch cannot see a stage open or
# a settings layer reverting the mode or the sample count between frames, and a series that averaged over such a
# revert would be reporting a sample count it never rendered at.
readback_rows = [{"stage": s, "kind": k, "frames_checked": len(r["frame_settings_readback"]),
                  "distinct_modes": sorted({f["rendermode"] for f in r["frame_settings_readback"]}),
                  "distinct_spp": sorted({f["totalSpp"] for f in r["frame_settings_readback"]})}
                 for (s, k), r in sorted(probe_records.items())]
_drifted = [r for r in readback_rows if r["distinct_modes"] != [RENDER_PT_MODE] or r["distinct_spp"] != [RENDER_SPP]]
assert not _drifted, f"the renderer settings changed between frames on {_drifted}; every frame is read back individually for exactly this reason"
print(f"per-frame settings readback: {sum(r['frames_checked'] for r in readback_rows)} frame(s) across {len(readback_rows)} launch(es), all at {RENDER_PT_MODE} and {RENDER_SPP} spp")
'''


def _analysis(nbk):
    nbk.sub('''truncated = [f"{s} {k}" for (s, k), r in sorted(probe_records.items()) if r["asset_load_wait_truncated"]]''',
            REGIME_ANALYSIS.strip("\n") + '''

truncated = [f"{s} {k}" for (s, k), r in sorted(probe_records.items()) if r["asset_load_wait_truncated"]]''')

    # Retired: lanes was the configured lane count, which says what was asked for and not what happened.
    nbk.sub('''    "lane_parallelism": {"lanes": len(lane_threads), "wall_s": round(baseline_wall_s, 1), "sequential_sum_s": round(sum(r["wall_s"] for r in baseline_rows), 1)},''',
            '''    "concurrency": {**baseline_concurrency, "wall_s": round(baseline_wall_s, 1)},
    "regimes": regime_rows, "cold_warm_steady_agreement": agreement_rows,
    "frame_settings_readback": readback_rows,''')

    # The pooled cold and warm medians stay as launch-latency summaries, which is what they are, but the
    # renderer number they are compared against becomes a per-stage-and-device quantity.
    nbk.sub('''    "persistent_stats_per_stage_device": persistent_stats_rows,''',
            '''    "persistent_stats_per_stage_device": persistent_stats_rows,
    "pooling_note": "median_wall_s in launch_stats is pooled across stages on purpose: it summarises launch latency, which is a property of the launch and the cache rather than of the scene. Every renderer cost is reported per stage, per device and per regime in regimes, and nothing pools those",''')

    nbk.sub('''    "timing_note": "wall_s is end-to-end launch latency''',
            '''    "timing_source_note": "the isolated samples-per-pixel sweep is the timing source of record until it and this probe agree at a matched configuration. That comparison needs both instruments to have reported, so it is made in the sweep summary, which writes timing_source.json",
    "timing_note": "wall_s is end-to-end launch latency''')

    nbk.sub('''    "knobs": {"width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP, "rt_subframes": RENDER_RT_SUBFRAMES, "zoom": RENDER_ZOOM,''',
            '''    "knobs": {"width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP, "rt_subframes": RENDER_RT_SUBFRAMES, "zoom": RENDER_ZOOM,
              "readiness": {"stable_frames": RENDER_READY_STABLE_FRAMES, "frame_time_tolerance": RENDER_READY_FRAME_TIME_TOL,
                            "material_settings_asserted": RENDER_READY_ASSERT_MATERIAL_SETTINGS, "max_steps": RENDER_READY_MAX_STEPS},
              "cold_warm_agreement_tolerance": RENDER_COLD_WARM_AGREE_TOL, "probe_sweep_agreement_tolerance": PROBE_SWEEP_AGREE_TOL,''')


# ---------------------------------------------------------------------------------------------- probe spec
def _spec(nbk):
    # The probe and the sweep have to be comparable before they can be required to agree, so the probe adopts the
    # sweep's camera on the shared stage rather than keeping a second framing of its own.
    nbk.sub('''        "focal_mm": CAM_FOCAL_MM, "h_aperture_mm": CAM_H_APERTURE_MM, "frame_margin": BASELINE_FRAME_MARGIN,
        "az_deg": CAPTURE_DEFAULT_AZ_DEG, "elev_deg": CAPTURE_DEFAULT_ELEV_DEG,''',
            '''        "focal_mm": CAM_FOCAL_MM, "h_aperture_mm": CAM_H_APERTURE_MM, "frame_margin": FRAME_MARGIN,
        "az_deg": HERO_AZ_DEG, "elev_deg": HERO_ELEV_DEG,
        "nvtx": RENDER_NVTX, "nvtx_zones": RENDER_NVTX_ZONES, "nvtx_backend": RENDER_NVTX_BACKEND,
        "ready_stable_frames": RENDER_READY_STABLE_FRAMES, "ready_frame_time_tol": RENDER_READY_FRAME_TIME_TOL,
        "assert_material_settings": RENDER_READY_ASSERT_MATERIAL_SETTINGS,''')
    nbk.sub('''def run_probe(stage_name, kind, device_index, cache_dir):
    """Launch one probe step for one stage and launch kind, follow its milestone announcements live, attribute GPU memory to it through its own environment token, and return the parsed record."""''',
            '''def run_probe(stage_name, kind, device_index, cache_dir):
    """Launch one probe step for one stage and launch kind, follow its milestone announcements live, attribute GPU memory to it through its own environment token, and return the parsed record.

    The camera is the capture suite's hero camera and the framing margin is the capture suite's margin, not a
    second framing of the benchmark's own. Two instruments that time the same renderer are only allowed to be
    required to agree if they are pointing at the same thing, and the agreement between this probe and the
    isolated samples-per-pixel sweep is a bar in this run."""''')
    nbk.sub('''        m = re.search(r"probe (milestone (\\S+)|persistent \\S+ \\S+ frame (\\d+/\\d+))", line)''',
            '''        m = re.search(r"probe (milestone (\\S+)|persistent \\S+ \\S+ frame (\\d+/\\d+)|(residency|steady) attempt \\d+)", line)''')
    nbk.sub('''                _lane_progress[f"{stage_name} {kind}"] = m.group(2) or m.group(3)''',
            '''                _lane_progress[f"{stage_name} {kind}"] = m.group(2) or m.group(3) or m.group(1)''')


# ---------------------------------------------------------------------------------------------- retirements
def _retire(nbk):
    nbk.sub('''BASELINE_FRAME_MARGIN = knob("BASELINE_FRAME_MARGIN"''',
            '''# Retired: the baseline now frames with the capture suite's hero camera and margin so the probe and the
# isolated sweep are the same view, which is what lets the run require the two timings to agree.
BASELINE_FRAME_MARGIN = knob("BASELINE_FRAME_MARGIN"''')


# ---------------------------------------------------------------------------------------------- markdown
BENCH_MD = """<a id="sec8-3-8"></a>
#### 8.3.8 What The Benchmark Now Measures

Three properties of the previous benchmark made its numbers unsafe to quote, and each is replaced by something the run measures.

The readiness condition was that the colour buffer was not black. A stage whose materials are still compiling and whose textures are still streaming satisfies that on its first frame, so the first timed frame could contain first-compile work and the frame could not contain the asset. It is replaced by four stated conditions: Kit's own asset-streaming counters report nothing outstanding; the renderer confirms that material loading is synchronous with the frame and that neither of its two material-skip controls is set, because a renderer told to skip materials is fast and is not rendering the asset; consecutive frames at a held view come back identical, which on this build means the accumulation is finished and nothing is still loading into it; and a window of advancing-view frames is no cheaper than the window before it, which is the condition that the cost has stopped falling. That last one compares window medians rather than single frames on purpose: warming is a downward trend, a settled renderer scatters symmetrically around its cost, and at the sample counts this run uses the scatter between two consecutive frames is larger than any warming trend, so a spread test would have been measuring the noise. Every attempt is recorded with its digest and its cost, so the gate is inspectable rather than asserted.

The regimes were pooled. A cold-cache launch, a warm-cache launch and a resident renderer are three different quantities, and the sidecar reported one median over the last of them across every stage and both devices, which describes neither device and no stage. All three are now reported per stage and per device, with the render product and its annotators destroyed and recreated between them so no regime is handed a finished accumulation that the regime before it paid for. The steady-state series taken after a cold launch and after a warm launch are then required to agree: the shader cache decides what a launch costs, not what a resident renderer costs, so a difference between them means one series was still warming.

The reported concurrency was the configured lane count. It is now measured by interval overlap over the probe process timestamps, the same method the samples-per-pixel benchmark already applied to its blocks, and a run whose lanes never overlapped is reported as the sequential baseline it is. Alongside it, the probe's steady frame time is compared against the isolated sweep's frame time at the same stage, camera, resolution, renderer settings and sample count; the sweep remains the timing source of record until the two agree inside the declared band, and which of those is the case is stated in the report.

Finally, the renderer settings are read back on every frame rather than once per launch. Opening a stage re-applies the renderer defaults over the current settings, and the settings layer accepts an unknown render-mode token silently, so a series that read the mode once could average over a revert and report a sample count it never rendered at.
"""

NSYS_MD = """<a id="sec9-1b-1"></a>
#### 9.1b.1 What The Trace Can Now Show

The trace carried CUDA and NVTX. This renderer is Vulkan-backed and its ray tracing is dispatched through OptiX on top of CUDA, so those two domains showed the compute launches and none of the graphics submission a path-traced frame spends its time in. The trace now adds the CUDA hardware activity behind the launches, the Vulkan and OpenGL submission and present path, the debug labels the renderer attaches to its own passes, and hardware counters sampled on the visible device only. This build exposes no OptiX trace domain, so OptiX work appears as the CUDA and hardware activity it is dispatched as. OS-runtime tracing remains excluded by measurement rather than by preference, for the reason recorded on the knob.

The NVTX ranges are pushed from inside the container process, which is the only process a profiler attached to this launch can see; ranges pushed from the notebook would not appear at all. Each range around an accumulation or an annotator readback carries its frame id and its sample count, because a trace containing many identically named accumulation ranges cannot be aligned to the rows of a render sidecar. With the identity in the name, the run closes the loop: every timed frame of the profiled launch is looked up in the trace, and its duration there is compared against its recorded step time. The band for that comparison is deliberately wide, because the profiled launch carries instrumentation the timed launches do not; what is being checked is that the trace describes the same frames, not that a profiled frame costs what an unprofiled one does.

Enabling Carbonite's NVTX profiler backend also forwards Kit's own zones into the trace. That is where the shader-compilation and pipeline-creation evidence comes from, and it is what makes the readiness gate above auditable from the trace rather than only from the probe's own log.
"""

DCGM_MD = """<a id="sec9-2a-1"></a>
#### 9.2a.1 A Health Baseline That Exercises The Hardware

The diagnostic ran at level 1, which is the software and basic-health pass: it checks that the driver, the persistence mode and the inforom are sane and exercises none of the hardware the benchmark then measures. A card with a memory fault or a power-delivery problem passes it. It now runs at level 3, which adds the hardware and stress suites, so a pass is evidence about the device the timings came from.

Two other defects went with it. The tool announced on every previous run that it was ignoring the device scope it had been given, because scoping by `CUDA_VISIBLE_DEVICES` applies to the host engine and not to the client; the client environment is now clean and the scope is passed as the device list it belongs in, so the diagnostic runs on the allocated card and says so. And the diagnostic was a single point in time before a benchmark that runs for hours: device health counters are now streamed for the duration of the benchmark at a fixed cadence, so a thermal or clock excursion during it leaves a record instead of nothing. The stream is summarised beside the sweep's own per-block temperature and clock readings, and the two are independent measurements of the same device.
"""


def _markdown(nbk):
    nbk.insert_after('print("8.3.7 Latency Waterfall & Sidecar: "', [("markdown", BENCH_MD)])
    nbk.insert_before('%%step_checkpoint nsys_profile only', [("markdown", NSYS_MD)])
    nbk.insert_before('%%step_checkpoint dcgm_diag only', [("markdown", DCGM_MD)])


# ---------------------------------------------------------------------------------------------- nsys
NSYS_CORRELATION = '''
    # A trace nobody checked is an artifact, not evidence. The accumulation ranges carry frame ids, so every
    # timed frame of the profiled launch is looked up in the trace and its duration there compared against the
    # step time the probe recorded for it. The band is wide because the profiled launch carries instrumentation
    # the timed launches do not; what is checked is that the trace describes these frames.
    nsys_correlation = {"enabled": bool(NSYS_NVTX_CORRELATE)}
    if NSYS_NVTX_CORRELATE:
        trace_csv = subprocess.run([str(host_nsys_root / "target-linux-x64/nsys"), "stats", "--report", "nvtx_sum",
                                    "--format", "csv", str(rep_path)], capture_output=True, text=True)
        assert trace_csv.returncode == 0, f"nsys stats could not summarise {rep_path.name} for correlation: {trace_csv.stderr[-300:]}"
        trace_ranges = {}
        for row in csv.DictReader(io.StringIO("\\n".join(l for l in trace_csv.stdout.splitlines() if l.startswith(("Time", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"))))):
            label = (row.get("Range") or "").lstrip(":").replace(" (Python)", "").strip()
            if label.startswith("accumulation "):
                trace_ranges[label] = float(row["Total Time (ns)"]) / 1e9 / max(int(row["Instances"]), 1)
        profiled = json.loads(Path(nsys_spec["record_path"]).read_text())
        recorded = {r["label"].replace(" (Python)", ""): r for r in profiled["nvtx"]["ranges"] if r["zone"] == "accumulation"}
        assert recorded, "the profiled probe recorded no accumulation ranges, so there is nothing in the trace to correlate against"
        matched, rows = [], []
        for label, host in sorted(recorded.items()):
            host_s = host["end"] - host["start"]
            trace_s = trace_ranges.get(label)
            rel = abs(trace_s - host_s) / max(host_s, 1e-9) if trace_s is not None else float("nan")
            rows.append({"range": label, "phase": host.get("phase", ""), "frame": host.get("frame", ""),
                         "spp": host.get("spp", ""), "host_s": round(host_s, 4),
                         "trace_s": round(trace_s, 4) if trace_s is not None else None,
                         "relative_difference": round(rel, 4) if trace_s is not None else None,
                         "in_trace": trace_s is not None})
            if trace_s is not None:
                matched.append(rel)
        nsys_correlation.update({"ranges_recorded": len(recorded), "ranges_in_trace": len(matched),
                                 "worst_relative_difference": round(max(matched), 4) if matched else None,
                                 "tolerance": NSYS_CORRELATE_TOL, "rows": rows,
                                 "kit_zones_in_trace": sorted(l for l in trace_ranges if not l.startswith("accumulation "))[:12]})
        assert matched, f"none of the {len(recorded)} accumulation range(s) the profiled probe pushed appear in the trace; the NVTX domain is being traced but nothing this script emitted reached it, so the trace cannot be aligned to any recorded frame"
        assert max(matched) <= NSYS_CORRELATE_TOL, f"the trace and the probe record disagree about how long a frame took by up to {max(matched) * 100:.0f} percent against a {NSYS_CORRELATE_TOL * 100:.0f} percent band: {[r for r in rows if r['relative_difference'] and r['relative_difference'] > NSYS_CORRELATE_TOL][:3]}; these ranges are not the frames they are named after"
        print(f"nsys correlation: {len(matched)} of {len(recorded)} accumulation range(s) found in the trace, worst frame-duration difference {max(matched) * 100:.0f} percent against the {NSYS_CORRELATE_TOL * 100:.0f} percent band; Kit's own zones present include {', '.join(nsys_correlation['kit_zones_in_trace'][:4])}")
    atomic_write_text(nsys_dir / "nsys_nvtx_correlation.json", json.dumps(nsys_correlation, indent=2, default=str), producer="9.1b nsys", note="every timed frame of the profiled launch matched to its NVTX range in the trace")
'''


def _nsys(nbk):
    nbk.sub("--trace={NSYS_TRACE} --sample=none",
            "--trace={NSYS_TRACE} --gpu-metrics-devices={NSYS_GPU_METRICS} --gpu-metrics-frequency={NSYS_GPU_METRICS_HZ} --sample=none")
    nbk.sub('''    for probe_artifact in ("nsys_profile_frame.png", "nsys_profile_frame.png.linear.npy", "nsys_profile_frame_repeat.png", "nsys_profile_record.json"):''',
            NSYS_CORRELATION.strip("\n") + '''
    for probe_artifact in ("nsys_profile_frame.png", "nsys_profile_frame.png.linear.npy", "nsys_profile_frame_repeat.png", "nsys_profile_record.json"):''')
    nbk.sub('''    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1), target_exit=code_p, window_s=NSYS_DURATION_S)''',
            '''    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1), target_exit=code_p, window_s=NSYS_DURATION_S,
              correlated_ranges=nsys_correlation.get("ranges_in_trace", 0))''')
    nbk.sub('''    note(f"nsys profile: bounded {NSYS_DURATION_S}s Nsight Systems capture''',
            '''    note(f"nsys trace domains {NSYS_TRACE} with hardware counters on {NSYS_GPU_METRICS} at {NSYS_GPU_METRICS_HZ} Hz")
    note(f"nsys profile: bounded {NSYS_DURATION_S}s Nsight Systems capture''')


# ---------------------------------------------------------------------------------------------- dcgm
DCGM_STEP = '''
# The client environment the diagnostic and the health stream both run under. CUDA_VISIBLE_DEVICES is removed
# from it because the tool announced on every previous run that it ignores that variable: it scopes the host
# engine, not the client, and a scope the tool says it is ignoring is not a scope. The device list is where the
# scope belongs, and the assertion below turns the tool's own warning into a failure rather than a log line.
_dcgm_env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}

def dcgm_diag_cmd(dcgm_id):
    """The diagnostic command, run as its own Slurm step so its cost is accounted separately from the benchmark's.

    A level 3 diagnostic runs the hardware and stress suites for minutes rather than the software checks for
    seconds. Running that from the notebook process would leave it accounted against the notebook and would put
    it inside the same step the benchmark later measures in; as its own step it is scheduled, accounted and
    bounded on its own, and the record carries the window it occupied so the benchmark blocks can be shown not
    to overlap it."""
    inner = ["dcgmi", "diag", "-r", str(DCGM_DIAG_LEVEL), "--gpuList", str(dcgm_id)]
    if not DCGM_SEPARATE_STEP:
        return inner
    resources = ["--overlap", "--exact"] if SLURM_PARENT_JOB else ["-p", SLURM_STEP_PARTITION, f"--qos={SLURM_STEP_QOS}", f"--gres={STANDALONE_GRES}"]
    return ["srun", *resources, "--ntasks=1", "--cpus-per-task=2", "--mem=8G", "--time", VALIDATOR_TIME_LIMIT, *inner]
'''

DCGM_DMON = '''
# The diagnostic is one point in time; the benchmark is hours. Health counters are streamed for its duration so a
# thermal or clock excursion during the measurement leaves a record, and the stream is an independent reading of
# the same device the sweep reports its own per-block temperature and clock from.
dmon_state = {"enabled": bool(DCGM_DMON), "path": None, "rows": 0}
_dmon_proc = _dmon_handle = None
if DCGM_DMON:
    dmon_path = DIR_REPORTS / "dcgm_dmon.txt"
    _dmon_cmd = ["dcgmi", "dmon", "-e", DCGM_DMON_FIELDS, "-d", str(DCGM_DMON_INTERVAL_MS)] + (["-i", ",".join(dcgm_gpu_ids)] if dcgm_gpu_ids else [])
    _dmon_handle = open(dmon_path, "w")
    _dmon_proc = subprocess.Popen(_dmon_cmd, stdout=_dmon_handle, stderr=subprocess.STDOUT, env=_dcgm_env)
    dmon_state.update({"path": str(dmon_path), "command": " ".join(_dmon_cmd), "pid": _dmon_proc.pid,
                       "fields": DCGM_DMON_FIELDS, "interval_ms": DCGM_DMON_INTERVAL_MS,
                       "gpu_ids": list(dcgm_gpu_ids), "started_utc": utc_now(), "started_at": time.time()})
    note(f"dcgm health stream started at {DCGM_DMON_INTERVAL_MS} ms on gpu id(s) {dcgm_gpu_ids or 'every visible device'}, fields {DCGM_DMON_FIELDS}, into {dmon_path.name}")
else:
    print("dcgm health stream disabled by knob; a thermal or clock excursion during the benchmark would leave no record")
'''

DCGM_DMON_STOP = '''
# Close the health stream and summarise it, so the benchmark's timings are quotable against a device state that
# was observed for their whole duration rather than sampled once before them.
if _dmon_proc is not None:
    _dmon_proc.terminate()
    try:
        _dmon_proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        _dmon_proc.kill()
    _dmon_handle.close()
    _dmon_lines = [l for l in Path(dmon_state["path"]).read_text().splitlines() if l.strip()]
    _dmon_data = [l.split() for l in _dmon_lines if l.startswith("GPU")]
    dmon_state.update({"rows": len(_dmon_data), "stopped_utc": utc_now(), "exit": _dmon_proc.returncode})
    record_artifact(Path(dmon_state["path"]), producer="9.2 spp benchmark", note=f"device health counters streamed at {DCGM_DMON_INTERVAL_MS} ms for the duration of the samples-per-pixel benchmark")
    assert dmon_state["rows"] > 0, f"the device health stream wrote {len(_dmon_lines)} line(s) and no sample rows over the whole benchmark, so nothing was observed: " + " | ".join(_dmon_lines[:3])
    note(f"dcgm health stream closed after {dmon_state['rows']} sample row(s) over the benchmark")
'''


def _dcgm(nbk):
    nbk.sub('''TEL.set_phase("9.2a dcgm diagnostic")''',
            '''TEL.set_phase("9.2a dcgm diagnostic")''' + DCGM_STEP.rstrip("\n"))
    nbk.sub('''    dcgm_lines, dcgm_failures = [], []
    for dcgm_id in dcgm_gpu_ids:
        code, lines, timed_out = run_streamed(["dcgmi", "diag", "-r", str(DCGM_DIAG_LEVEL), "--gpuList", dcgm_id], DCGM_TIMEOUT_S, label=f"dcgmi_diag_gpu{dcgm_id}")
        dcgm_lines += [f"===== dcgmi diag -r {DCGM_DIAG_LEVEL} --gpuList {dcgm_id} exit={code} timed_out={timed_out} ====="] + lines + [""]
        if timed_out or code != 0:
            dcgm_failures.append({"gpu": dcgm_id, "exit": code, "timed_out": timed_out, "tail": " | ".join(lines[-4:])})''',
            '''    dcgm_lines, dcgm_failures, dcgm_windows = [], [], []
    for dcgm_id in dcgm_gpu_ids:
        cmd = dcgm_diag_cmd(dcgm_id)
        t_diag = time.time()
        code, lines, timed_out = run_streamed(cmd, DCGM_TIMEOUT_S, env=_dcgm_env, label=f"dcgmi_diag_gpu{dcgm_id}")
        dcgm_windows.append({"gpu": dcgm_id, "started": t_diag, "ended": time.time(), "own_slurm_step": bool(DCGM_SEPARATE_STEP)})
        _ignored = [l for l in lines if "CUDA_VISIBLE_DEVICES" in l]
        assert not _ignored, "the diagnostic reported that it is ignoring a device scope it was given: " + " | ".join(l.strip()[:160] for l in _ignored[:2]) + f"; the scope belongs in the device list, which is where --gpuList {dcgm_id} puts it, and the client environment must not carry CUDA_VISIBLE_DEVICES"
        dcgm_lines += [f"===== {' '.join(cmd)} exit={code} timed_out={timed_out} ====="] + lines + [""]
        if timed_out or code != 0:
            dcgm_failures.append({"gpu": dcgm_id, "exit": code, "timed_out": timed_out, "tail": " | ".join(lines[-4:])})''')
    nbk.sub('''    step_done("dcgm_diag", level=DCGM_DIAG_LEVEL, gpus=len(dcgm_gpu_ids), exit=0)
    print(f"dcgm diagnostic level {DCGM_DIAG_LEVEL} passed on {len(dcgm_gpu_ids)} GPU(s) before the benchmark ({len(dcgm_lines)} report lines archived)")''',
            '''    atomic_write_text(DIR_REPORTS / "dcgm_diag_windows.json", json.dumps({"level": DCGM_DIAG_LEVEL, "windows": dcgm_windows,
        "note": "each diagnostic ran in its own Slurm step before the benchmark; the benchmark block intervals are compared against these windows in the sweep summary so no diagnostic overlapped a timed block"}, indent=2), producer="9.2a dcgm", note="diagnostic time windows for the non-overlap check against the benchmark blocks")
    step_done("dcgm_diag", level=DCGM_DIAG_LEVEL, gpus=len(dcgm_gpu_ids), exit=0)
    print(f"dcgm diagnostic level {DCGM_DIAG_LEVEL} passed on {len(dcgm_gpu_ids)} GPU(s) in {'its own Slurm step' if DCGM_SEPARATE_STEP else 'the notebook process'} before the benchmark ({len(dcgm_lines)} report lines archived over {sum(w['ended'] - w['started'] for w in dcgm_windows):.0f}s)")''')
    nbk.sub('''else:
    step_done("dcgm_diag", skipped="DT_P1_DCGM_DIAG=0")
    print("dcgm diagnostic disabled by knob; the sweep runs without a health baseline")''',
            '''    dcgm_diag_windows = dcgm_windows
else:
    dcgm_gpu_ids, dcgm_diag_windows = [], []
    step_done("dcgm_diag", skipped="DT_P1_DCGM_DIAG=0")
    print("dcgm diagnostic disabled by knob; the sweep runs without a health baseline")''' + DCGM_DMON)


def _dmon_close(nbk):
    nbk.sub('''# Concurrency is measured from the block process timestamps, not assumed from the lane count: a configured lane that never overlapped another is a sequential baseline, and calling it parallel would invent a speedup.''',
            DCGM_DMON_STOP.strip("\n") + '''

# Concurrency is measured from the block process timestamps, not assumed from the lane count: a configured lane that never overlapped another is a sequential baseline, and calling it parallel would invent a speedup.''')


# ---------------------------------------------------------------------------------------------- agreement
AGREEMENT = '''
# The two instruments that time this renderer, and whether they agree. The probe holds one process open and times
# frames inside it; the sweep runs an independent thermally settled process per block. They are pointed at the
# same stage, the same camera, the same resolution, the same renderer settings and the same sample count, which
# is asserted field by field below rather than assumed, and then they are required to agree inside a declared
# band. Until they do, the sweep is the timing source of record and the probe's number is provisional; which of
# those holds is stated here and carried into the report rather than left to the reader.
assert SWEEP_STAGE in [s.strip() for s in RENDER_STAGES if s.strip()], f"the samples-per-pixel benchmark runs on {SWEEP_STAGE} and the latency probe covers {RENDER_STAGES}, which does not include it; there is no stage on which the two instruments could be compared"
_probe_spec = json.loads((DIR_CAPTURE / f"latency_spec_{SWEEP_STAGE}_{LATENCY_LAUNCH_KINDS[-1]}.json").read_text())
_matched_fields = ["stage_path", "width", "height", "render_mode", "rt_subframes", "focal_mm", "h_aperture_mm",
                   "frame_margin", "az_deg", "elev_deg", "view_step_deg"]
_mismatch = {f: (_probe_spec.get(f), sweep_spec.get(f)) for f in _matched_fields if _probe_spec.get(f) != sweep_spec.get(f)}
assert not _mismatch, f"the probe and the sweep are not measuring the same configuration, so requiring them to agree would be meaningless: {_mismatch}"
assert RENDER_SPP in SWEEP_SPP_LIST, f"the probe times {RENDER_SPP} spp and the sweep ladder is {SWEEP_SPP_LIST}, which does not contain it; there is no matched point at which the two instruments could be compared"

_probe_steady = [r for r in regime_rows if r["stage"] == SWEEP_STAGE and r["regime"].startswith("steady_state_after_")]
_sweep_matched = [r for r in sweep_stat_rows if int(r["spp"]) == int(RENDER_SPP)]
assert _probe_steady and _sweep_matched, f"no matched timing pair was produced: {len(_probe_steady)} probe steady series and {len(_sweep_matched)} sweep row(s) at {RENDER_SPP} spp"
_probe_median_s = float(np.median([r["median_s"] for r in _probe_steady]))
_sweep_median_s = float(np.median([r["median_s"] for r in _sweep_matched]))
_agree_rel = abs(_probe_median_s - _sweep_median_s) / max(min(_probe_median_s, _sweep_median_s), 1e-9)
timing_source = {
    "stage": SWEEP_STAGE, "spp": int(RENDER_SPP), "matched_fields": _matched_fields,
    "probe_steady_median_s": round(_probe_median_s, 4), "probe_series": len(_probe_steady),
    "sweep_median_s": round(_sweep_median_s, 4), "sweep_rows": len(_sweep_matched),
    "relative_difference": round(_agree_rel, 4), "tolerance": PROBE_SWEEP_AGREE_TOL,
    "agree": bool(_agree_rel <= PROBE_SWEEP_AGREE_TOL),
}
timing_source["source_of_record"] = "either instrument; the two agree inside the declared band" if timing_source["agree"] else "the isolated samples-per-pixel sweep; the persistent-renderer probe stays provisional until the two agree"
note(f"probe against sweep at {RENDER_SPP} spp on {SWEEP_STAGE}: {_probe_median_s:.3f}s and {_sweep_median_s:.3f}s per frame, {_agree_rel * 100:.1f} percent apart against a {PROBE_SWEEP_AGREE_TOL * 100:.0f} percent band; timing source of record is {timing_source['source_of_record']}")
atomic_write_text(DIR_REPORTS / "timing_source.json", json.dumps(timing_source, indent=2), producer="9.2 spp benchmark", note="the matched comparison that decides which instrument is the timing source of record")
'''


def _agreement(nbk):
    # The comparison can only be made once both instruments have reported, so it lands at the end of the sweep
    # summary cell, after the per-device statistics the sweep side of it reads.
    nbk.sub('''sweep_agg = cudf.DataFrame(sweep_stat_rows).sort_values(["device_name", "spp"])''',
            '''sweep_agg = cudf.DataFrame(sweep_stat_rows).sort_values(["device_name", "spp"])
''' + AGREEMENT.strip("\n"))
    nbk.sub('''print("9.2.7 Concurrency & Block Bootstrap: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['intervals', 'boundaries', 'concurrency_samples', 'measured_max_concurrency']) + " (and 8 more binding(s))")''',
            '''print("9.2.7 Concurrency & Block Bootstrap: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['measured_max_concurrency', 'timing_source', 'dmon_state', 'sweep_agg']) + " (and 8 more binding(s))")''')


def _ckpt_provides(nbk):
    """Two guarded regions gain a name a later cell reads, so the checkpoint contract has to carry them or a resumed
    run would fail on the first reference. Derived by assets/rework/ckpt_provides.py."""
    nbk.sub('''        "kit_startups"
    ],''',
            '''        "kit_startups",
        "regime_rows",
        "probe_records"
    ],''')
    nbk.sub('''    "dcgm_diag": [],''',
            '''    "dcgm_diag": [
        "dmon_state"
    ],''')


def apply(nbk):
    _ckpt_provides(nbk)
    _knobs(nbk)
    _retire(nbk)
    _probe(nbk)
    _spec(nbk)
    _analysis(nbk)
    _nsys(nbk)
    _dcgm(nbk)
    _dmon_close(nbk)
    _agreement(nbk)
    _markdown(nbk)
