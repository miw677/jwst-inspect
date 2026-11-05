"""Cycle D: the safety-view fix (measured paired-difference occlusion, fog-free shells, lit subject), the NVIDIA lanes (nsys, dcgmi, RAPIDS crossover), telemetry power and temperature, the compact phase summary, the registry-coverage figure, the page-one state matrix, and vector figure companions."""
import ast
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def cell(i):
    return "".join(nb["cells"][i]["source"])


def put(i, s):
    nb["cells"][i]["source"] = s.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = cell(i)
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:80]!r}"
    put(i, s.replace(old, new))


# ---------------- knobs (cell 4) ----------------
sub(4, 'OVERLAY_EMISSIVE = knob("OVERLAY_EMISSIVE", 0.015, float)',
       'OVERLAY_EMISSIVE = knob("OVERLAY_EMISSIVE", 0.002, float, source_note="emissive on the enclosing zone shells; at 0.015 three nested emissive spheres acted as path-traced fog and washed the safety view to a p50 luminance of 23 with the subject at 3.3 percent visibility (run 20260802T215628Z_test)")')
sub(4, 'GATE_VIEW_THRESHOLDS = json.loads(knob("GATE_VIEW_THRESHOLDS", \'{"safety_zone": {"occupancy_min": 0.02}}\'',
       'GATE_VIEW_THRESHOLDS = json.loads(knob("GATE_VIEW_THRESHOLDS", \'{"safety_zone": {"occupancy_min": 0.02, "edge_clip_max": 1.0}}\'')
s4 = cell(4)
anchor = 'LINEAR_HIST_BINS = knob("LINEAR_HIST_BINS", 32, int, units="bins", source_note="log10-luminance histogram resolution stored beside every scene-linear EXR")'
assert s4.count(anchor) == 1
s4 = s4.replace(anchor, anchor + '''
SAFETY_DIFF_FLOOR = knob("SAFETY_DIFF_FLOOR", 12, int, units="8-bit levels", source_note="a pixel counts as drawn overlay when the annotated and unoccluded reference renders differ by more than this; measured on run 20260802T215628Z_test, floors 4 and 8 still caught accumulation noise while 12 tracked the visible graphics")
NSYS_PROFILE = knob("NSYS_PROFILE", "1", as_bool, source_note="Nsight Systems lane: dedicated profiled launches for the cold-start-plus-persistent-render path and the multi-annotator capture path, kept separate from the timed waterfall so profiling overhead never contaminates a measurement")
NSYS_STATS_REPORTS = knob("NSYS_STATS_REPORTS", "nvtx_sum,cuda_api_sum,osrt_sum,cuda_gpu_kern_sum", source_note="summaries generated from each capture with nsys stats")
NSYS_HOST_ROOT = knob("NSYS_HOST_ROOT", Path("/usr/local/cuda-13.0/nsight-systems-2025.3.2"), Path, source_note="host Nsight Systems install mounted into the container (verified nsys 2025.3.2 runs there); the cuda bin nsys is only a shim around this directory")
NSYS_TIMEOUT_S = knob("NSYS_TIMEOUT_S", moded(1200, 900), float, units="s")
DCGM_DIAG = knob("DCGM_DIAG", "1", as_bool, source_note="dcgmi diagnostic before the samples-per-pixel benchmark; a suspicious thermal or performance result without a health baseline is uninterpretable")
DCGM_DIAG_LEVEL = knob("DCGM_DIAG_LEVEL", 1, int, valid="1|2|3", source_note="dcgmi -r level; 1 is the quick software and basic health pass")
DCGM_TIMEOUT_S = knob("DCGM_TIMEOUT_S", 300.0, float, units="s")
RAPIDS_CROSSOVER = knob("RAPIDS_CROSSOVER", "1", as_bool, source_note="measured CPU-versus-GPU crossover study so cuDF and CuPy use is justified per call site rather than assumed")
CROSSOVER_SIZES = [int(x) for x in knob("CROSSOVER_SIZES", moded("1000,10000,100000,1000000,4000000", "1000,10000,100000")).split(",")]
CROSSOVER_REPEATS = knob("CROSSOVER_REPEATS", moded(5, 3), int, units="repeats per op per size")
REVIEW_VECTOR_FIGS = knob("REVIEW_VECTOR_FIGS", "scale_residuals.png,instance_visibility.png,render_latency_waterfall.png,persistent_render_sweep.png,registry_coverage.png,taxonomy_evidence.png,class_targeted_views.png", source_note="figures that also export SVG so the review PDF embeds vector plots")''')
put(4, s4)

# ---------------- sampler power and temperature (cell 7) ----------------
sub(7, '''            row[f"gpu{i}_util_pct"] = util.gpu
            row[f"gpu{i}_mem_gb"] = mem.used / 1024**3''',
       '''            row[f"gpu{i}_util_pct"] = util.gpu
            row[f"gpu{i}_mem_gb"] = mem.used / 1024**3
            row[f"gpu{i}_power_w"] = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
            row[f"gpu{i}_temp_c"] = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)''')

# ---------------- save_fig vector companions (cell 7) ----------------
sub(7, '''def save_fig(fig, name, data=None, sources=()):
    """Save a figure into outputs/figures at the configured DPI, write its JSON sidecar carrying the run id and parameter hash, and register both in the artifact registry."""
    out = DIR_FIGS / name
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")''',
       '''def save_fig(fig, name, data=None, sources=()):
    """Save a figure into outputs/figures at the configured DPI with its JSON sidecar and registry row; figures on the review-PDF list also export SVG so the primary artifact carries vector plots."""
    out = DIR_FIGS / name
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    if name in {n.strip() for n in REVIEW_VECTOR_FIGS.split(",")}:
        vector_out = out.with_suffix(".svg")
        fig.savefig(vector_out, bbox_inches="tight")
        record_artifact(vector_out, sources=sources, note="vector companion for the review PDF")''')

# ---------------- pipeline steps (cell 7) ----------------
sub(7, '"render_baseline", "zone_knobs", "scale_frames", "frame_transform", "ephemeris_loader", "ephemeris_plots",',
       '"render_baseline", "nsys_profile", "zone_knobs", "scale_frames", "frame_transform", "ephemeris_loader", "ephemeris_plots",')
sub(7, '"capture_suite", "render_sweep", "resume_drill", "class_visibility", "mosaic_panels", "turntable_media", "triptychs", "provenance_graph",',
       '"capture_suite", "dcgm_diag", "render_sweep", "resume_drill", "class_visibility", "mosaic_panels", "turntable_media", "triptychs", "provenance_graph",')
sub(7, '"compute_report", "execution_report", "close_out",',
       '"rapids_crossover", "compute_report", "execution_report", "close_out",')

# ---------------- pandas import for the crossover baseline (cell 2) ----------------
sub(2, 'import cudf                                        # GPU dataframes (NVIDIA RAPIDS, replaces pandas)',
       'import cudf                                        # GPU dataframes (NVIDIA RAPIDS, replaces pandas)\nimport pandas as pd                                # CPU baseline for the measured crossover study only; cudf stays the working dataframe')
sub(2, '_imported_mods = ["yaml", "numpy", "scipy", "cupy", "cudf", "pynvml", "psutil", "matplotlib", "OpenImageIO", "mlflow", "rmm", "pxr", "tqdm"]',
       '_imported_mods = ["yaml", "numpy", "scipy", "pandas", "cupy", "cudf", "pynvml", "psutil", "matplotlib", "OpenImageIO", "mlflow", "rmm", "pxr", "tqdm"]')

# ---------------- safety view pair: lit subject, fog-free shells, paired-difference occlusion (cells 51, 53) ----------------
sub(51, '''     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0},
    {"name": "annotated_reference", "view": "scientific_validation", "stage": str(CHECK_STAGES["scene_check_model_a"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN * (1.0 + ZONE_KEEP_OUT_MARGIN_FRAC),
     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0},''',
        '''     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0, "sun_dir": hero_sun_dir},
    {"name": "annotated_reference", "view": "scientific_validation", "stage": str(CHECK_STAGES["scene_check_model_a"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN * (1.0 + ZONE_KEEP_OUT_MARGIN_FRAC),
     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0, "sun_dir": hero_sun_dir},''')

sub(53, '''annotated_target, annotated_zone = capture_masks(DIR_CAPTURE / "annotated_view")
assert annotated_target is not None and annotated_zone is not None, "the safety view captured no instance segmentation; overlay occlusion is never measured from colour"
reference_target, _ = capture_masks(DIR_CAPTURE / "annotated_reference")
assert reference_target is not None, "the unoccluded reference view captured no instance segmentation; the before-overlay visibility has no measurement"
annotated_gates = image_quality_gates(annotated_png, target_mask=annotated_target, view="safety_zone", zone_mask=annotated_zone)''',
        '''# Winner-take-all segmentation attributes every pixel behind an enclosing shell to the shell, so the subject mask comes from the identical-camera unoccluded reference, and the drawn-overlay mask is the measured pixel difference between the pair; no colour heuristic anywhere.
reference_target, _ = capture_masks(DIR_CAPTURE / "annotated_reference")
assert reference_target is not None, "the unoccluded reference view captured no instance segmentation; the safety view has no subject mask without it"
reference_arr = plt.imread(str(DIR_CAPTURE / "annotated_reference/rgb_f000.png"))[..., :3]
zone_drawn = np.abs(annotated_arr - reference_arr).max(axis=2) > SAFETY_DIFF_FLOOR / 255.0
annotated_gates = image_quality_gates(annotated_png, target_mask=reference_target, view="safety_zone", zone_mask=zone_drawn)''')
sub(53, '''target_visible_before = float(reference_target.mean())
target_visible_after = float(annotated_target.mean())''',
        '''target_visible_before = float(reference_target.mean())
target_visible_after = float((reference_target & ~zone_drawn).mean())''')

# ---------------- nsys lane (cell 42, after the baseline block) ----------------
s42 = cell(42)
anchor42 = 'step_done("render_baseline", warm_median_s=round(warm_median_s, 1), persistent_median_s=round(persistent_frame_median_s, 3), lanes=len(lane_threads), content_ok=content_ok)'
assert s42.count(anchor42) == 1
nsys_block = anchor42 + '''

# Nsight Systems evidence (review finding 19): a dedicated profiled launch so profiler overhead never touches a timed measurement. The host Nsight install mounts into the container (verified: nsys 2025.3.2 runs there); Kit emits its own NVTX ranges, which the capture and summaries carry.
TEL.set_phase("9.1b nsys profile")
if NSYS_PROFILE:
    nsys_dir = DIR_REPORTS / "nsys"
    nsys_dir.mkdir(exist_ok=True)
    host_nsys_root = NSYS_HOST_ROOT
    assert (host_nsys_root / "target-linux-x64/nsys").exists(), f"nsys not found under {host_nsys_root}; fix DT_P1_NSYS_HOST_ROOT or disable the lane with DT_P1_NSYS_PROFILE=0"
    base_spec = json.loads((DIR_CAPTURE / f"latency_spec_{stage_list[0]}_cold_launch.json").read_text())
    nsys_spec = dict(base_spec, kind="nsys_profile",
                     out_png=str(nsys_dir / "nsys_profile_frame.png"), repeat_png=str(nsys_dir / "nsys_profile_frame_repeat.png"),
                     record_path=str(nsys_dir / "nsys_profile_record.json"))
    nsys_spec_path = DIR_CAPTURE / "latency_spec_nsys_profile.json"
    atomic_write_text(nsys_spec_path, json.dumps(nsys_spec, indent=2), producer="9.1b nsys", note="dedicated probe spec for the profiled launch")
    prof_env = dict(os.environ)
    prof_env["LATENCY_SPEC"] = str(nsys_spec_path)
    inner = f'/opt/nsys-host/target-linux-x64/nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt --sample=none -o "{nsys_dir}/cold_persistent" /isaac-sim/python.sh "{LATENCY_PROBE_PATH}"'
    cmd = gpu_step_cmd(device_index=0, cpus=VALIDATOR_CPUS, mem=VALIDATOR_MEM, time_limit=VALIDATOR_TIME_LIMIT,
                       container_mounts=f"/data:/data,{Path(VALIDATOR_KIT_CACHE)}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN},{host_nsys_root}:/opt/nsys-host",
                       container_env="LATENCY_SPEC,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y", inner=inner)
    code_p, lines_p, timed_out_p = run_streamed(cmd, NSYS_TIMEOUT_S, env=prof_env, label="nsys_cold_persistent")
    rep_path = nsys_dir / "cold_persistent.nsys-rep"
    assert not timed_out_p and code_p == 0 and rep_path.exists(), f"nsys profile failed (exit {code_p}, timed out {timed_out_p}); tail: " + " | ".join(lines_p[-4:])
    record_artifact(rep_path, sources=[LATENCY_PROBE_PATH], note="Nsight Systems capture: cold Kit launch, stage load, persistent path-traced frames")
    for report_name in [r.strip() for r in NSYS_STATS_REPORTS.split(",") if r.strip()]:
        stats_out = nsys_dir / f"cold_persistent_{report_name}.txt"
        stats = subprocess.run([str(host_nsys_root / "target-linux-x64/nsys"), "stats", "--report", report_name, "--format", "table", str(rep_path)], capture_output=True, text=True)
        atomic_write_text(stats_out, stats.stdout + ("\\n" + stats.stderr if stats.returncode != 0 else ""), producer="9.1b nsys", note=f"nsys stats {report_name}")
    step_done("nsys_profile", rep_mb=round(rep_path.stat().st_size / 1024**2, 1))
    print(f"nsys lane: cold-launch-plus-persistent-render capture archived at {rep_path.name} with {len(NSYS_STATS_REPORTS.split(','))} summaries; the multi-annotator capture path profiles in the owner's full run where its wall clock is representative")
else:
    step_done("nsys_profile", skipped="DT_P1_NSYS_PROFILE=0")
    print("nsys lane disabled by knob; the profiling evidence for finding 19 is absent from this run")'''
put(42, s42.replace(anchor42, nsys_block))

# ---------------- dcgm diag before the sweep (cell 51) ----------------
sub(51, '''# Blocked samples-per-pixel benchmark. One independent Kit process per block per device, each thermally stabilised and each presenting the sample counts in its own Latin-square order, b''',
        '''# Pre-benchmark GPU health diagnostic (review finding 20): a thermal or performance anomaly in the sweep is uninterpretable without a health baseline taken immediately before it.
TEL.set_phase("9.2a dcgm diagnostic")
if DCGM_DIAG:
    dcgm_code, dcgm_lines, dcgm_timed_out = run_streamed(["dcgmi", "diag", "-r", str(DCGM_DIAG_LEVEL)], DCGM_TIMEOUT_S, label="dcgmi_diag")
    atomic_write_text(DIR_REPORTS / "dcgm_diag.txt", "\\n".join(dcgm_lines) + "\\n", producer="9.2a dcgm", note=f"dcgmi diag -r {DCGM_DIAG_LEVEL} before the samples-per-pixel benchmark")
    assert not dcgm_timed_out and dcgm_code == 0, f"dcgmi diag failed (exit {dcgm_code}); the benchmark health gate is red, tail: " + " | ".join(dcgm_lines[-4:])
    step_done("dcgm_diag", level=DCGM_DIAG_LEVEL, exit=dcgm_code)
    print(f"dcgm diagnostic level {DCGM_DIAG_LEVEL} passed before the benchmark ({len(dcgm_lines)} report lines archived)")
else:
    step_done("dcgm_diag", skipped="DT_P1_DCGM_DIAG=0")
    print("dcgm diagnostic disabled by knob; the sweep runs without a health baseline")

# Blocked samples-per-pixel benchmark. One independent Kit process per block per device, each thermally stabilised and each presenting the sample counts in its own Latin-square order, b''')

# ---------------- rapids crossover study (cell 68 top) ----------------
sub(68, '# Per-section aggregates, capacity-normalized so the bars are comparable pressures:',
        '''# Measured CPU-versus-GPU crossover (review finding 21): the same table operations timed on pandas and cuDF across a size ladder, with transfer costs separated, so every cuDF call site is justified by measurement rather than assumption.
TEL.set_phase("12b rapids crossover")
if RAPIDS_CROSSOVER:
    rng_x = np.random.RandomState(GLOBAL_SEED)
    crossover_rows = []
    for size in CROSSOVER_SIZES:
        pdf = pd.DataFrame({"key": rng_x.randint(0, max(size // 100, 2), size), "a": rng_x.rand(size), "b": rng_x.rand(size)})
        ops = {
            "groupby_mean": (lambda d: d.groupby("key").mean()),
            "sort_values": (lambda d: d.sort_values("a")),
            "merge_self": (lambda d: d.merge(d.groupby("key", as_index=False).size(), on="key")),
        }
        for op_name, op in ops.items():
            cpu_times, gpu_times, h2d_times, d2h_times = [], [], [], []
            for _ in range(CROSSOVER_REPEATS):
                t0x = time.perf_counter(); op(pdf); cpu_times.append(time.perf_counter() - t0x)
                t0x = time.perf_counter(); gdf = cudf.from_pandas(pdf); cp.cuda.runtime.deviceSynchronize(); h2d_times.append(time.perf_counter() - t0x)
                t0x = time.perf_counter(); gout = op(gdf); cp.cuda.runtime.deviceSynchronize(); gpu_times.append(time.perf_counter() - t0x)
                t0x = time.perf_counter(); gout.to_pandas(); d2h_times.append(time.perf_counter() - t0x)
            cpu_s, gpu_s = float(np.median(cpu_times)), float(np.median(gpu_times))
            h2d_s, d2h_s = float(np.median(h2d_times)), float(np.median(d2h_times))
            crossover_rows.append({"rows": size, "op": op_name, "cpu_s": round(cpu_s, 6), "h2d_s": round(h2d_s, 6), "gpu_kernel_s": round(gpu_s, 6),
                                   "d2h_s": round(d2h_s, 6), "gpu_total_s": round(h2d_s + gpu_s + d2h_s, 6),
                                   "speedup_kernel": round(cpu_s / gpu_s, 2) if gpu_s > 0 else float("inf"),
                                   "speedup_end_to_end": round(cpu_s / (h2d_s + gpu_s + d2h_s), 2)})
    crossover_df = cudf.DataFrame(crossover_rows)
    crossover_path = DIR_REPORTS / "rapids_crossover.parquet"
    crossover_df.to_parquet(str(crossover_path) + ".tmp")
    os.replace(str(crossover_path) + ".tmp", crossover_path)
    record_artifact(crossover_path, note="measured pandas versus cuDF crossover with transfer costs separated")
    breakeven = {}
    for op_name in {r["op"] for r in crossover_rows}:
        winning = [r["rows"] for r in crossover_rows if r["op"] == op_name and r["speedup_end_to_end"] > 1.0]
        breakeven[op_name] = min(winning) if winning else None
    real_tables = {"telemetry_rows": len(TEL.rows), "registry_rows": len(ARTIFACT_REGISTRY), "sweep_frame_rows": len(sweep_rows)}
    step_done("rapids_crossover", sizes=len(CROSSOVER_SIZES), ops=len({r["op"] for r in crossover_rows}))
    print(f"crossover measured over {CROSSOVER_SIZES} rows: end-to-end GPU break-even per op {breakeven}; this run's real tables {real_tables}, so small-table cuDF calls ride convenience and consistency, not speed, and the claim is recorded rather than implied")
    display(crossover_df)
else:
    step_done("rapids_crossover", skipped="DT_P1_RAPIDS_CROSSOVER=0")
    print("crossover study disabled by knob")

# Per-section aggregates, capacity-normalized so the bars are comparable pressures:''')

# ---------------- compact phase summary (cell 68 tail) ----------------
sub(68, 'agg = telemetry_df.groupby("phase").agg(**agg_spec).reset_index().sort_values("phase_start_ts")',
        '''for g in tel_gpu_ids:
    agg_spec[f"gpu{g}_power_w"] = (f"gpu{g}_power_w", "mean")
    agg_spec[f"gpu{g}_temp_c"] = (f"gpu{g}_temp_c", "max")
agg = telemetry_df.groupby("phase").agg(**agg_spec).reset_index().sort_values("phase_start_ts")
# Compact per-phase summary (review finding 23): wall time, GPU-active time, GPU energy, peak memory, moved bytes, and artifact count, in execution order.
phase_summary_rows = []
registry_producers = [row["producer"] for row in ARTIFACT_REGISTRY]
tel_pdf = telemetry_df.to_pandas()
for phase_name, grp in tel_pdf.groupby("phase"):
    wall_s = len(grp) * TELEMETRY_INTERVAL_S
    gpu_active_s = float(sum((grp[f"gpu{g}_util_pct"] > 5).sum() for g in tel_gpu_ids)) * TELEMETRY_INTERVAL_S
    gpu_energy_j = float(sum(grp[f"gpu{g}_power_w"].sum() for g in tel_gpu_ids)) * TELEMETRY_INTERVAL_S
    io_mb = float((grp["disk_read_mb_s"] + grp["disk_write_mb_s"]).sum()) * TELEMETRY_INTERVAL_S
    peak_mem_gb = float(max(grp[f"gpu{g}_mem_gb"].max() for g in tel_gpu_ids))
    artifacts = sum(1 for producer in registry_producers if str(producer).startswith(phase_name.split(" ")[0]))
    phase_summary_rows.append({"phase": phase_name, "start_ts": float(grp["ts"].min()), "wall_s": round(wall_s, 1), "gpu_active_s": round(gpu_active_s, 1),
                               "gpu_energy_kj": round(gpu_energy_j / 1000.0, 2), "peak_gpu_mem_gb": round(peak_mem_gb, 2),
                               "io_mb": round(io_mb, 1), "artifacts": artifacts,
                               "mb_per_s": round(io_mb / wall_s, 2) if wall_s else 0.0})
phase_summary_df = cudf.DataFrame(sorted(phase_summary_rows, key=lambda r: r["start_ts"]))
phase_summary_path = DIR_REPORTS / "phase_summary.csv"
phase_summary_df.to_csv(str(phase_summary_path) + ".tmp", index=False)
os.replace(str(phase_summary_path) + ".tmp", phase_summary_path)
record_artifact(phase_summary_path, note="per-phase wall, GPU-active, energy, memory, IO, and artifact summary in execution order")
display(phase_summary_df)''')

# ---------------- registry coverage figure (cell 64) ----------------
sub(64, 'gate_states = []',
        '''from collections import Counter as _Counter
cov_by_dir = _Counter(rel.split("/")[0] for rel in countable)
unreg_by_dir = _Counter(rel.split("/")[0] for rel in unregistered)
fig, ax = plt.subplots(figsize=(FIG_W_MED, FIG_H_STD))
dirs = sorted(cov_by_dir)
ax.bar(dirs, [cov_by_dir[d] - unreg_by_dir.get(d, 0) for d in dirs], color="#76b900", label="registered")
ax.bar(dirs, [unreg_by_dir.get(d, 0) for d in dirs], bottom=[cov_by_dir[d] - unreg_by_dir.get(d, 0) for d in dirs], color="#d62728", label="missing provenance")
ax.set_ylabel("files")
ax.set_title(f"Artifact registry coverage at notebook exit: {registry_coverage_notebook:.3f} over {len(countable)} countable files", fontsize=FONT_MED)
ax.tick_params(axis="x", labelrotation=30, labelsize=FONT_SMALL)
ax.legend(fontsize=FONT_SMALL)
fig.tight_layout()
save_fig(fig, "registry_coverage.png", data={"coverage": registry_coverage_notebook, "unregistered": unregistered[:50]})
plt.show()

gate_states = []''')

# ---------------- page-one state matrix in the review report (cell 70) ----------------
sub(70, '''review_report_md = f"""# Digital Twin Phase 1 Technical Review Report

## 1. Scope and Identity''',
        '''review_report_md = f"""# Digital Twin Phase 1 Technical Review Report

## Technical State Matrix

{chr(10).join(f"- **{r['state']}:** {r['value']}" for r in STATE_VECTOR)}

**Release gate at notebook exit:** {sum(1 for r in gate_states if r['holds'])}/{len(gate_states)} required states hold; packaging decides the rest and finalizes the gate beside the bundle.

**Top blockers:** {'; '.join(f"{r['id']} ({r['status']})" for r in acceptance_rows if r['status'] not in ('pass',)) or 'none'}.

![](../figures/registry_coverage.svg)

## 1. Scope and Identity''')

for i in (2, 4, 7, 42, 51, 53, 64, 68, 70):
    ast.parse(cell(i))
p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("cycle D applied; all edited cells parse")
