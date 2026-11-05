#!/usr/bin/env python3
"""Render the G1-11S noise arms with a chosen number of concurrent Kit owners and derive the glare floors and tolerance exactly as measured_optics_v2 does."""
# The arms, views, launch contract, statistics and tolerance rule are the measured_optics_v2 notebook's own, so owner counts compare on one instrument.
# --replay scores launch directories an earlier run left, without rendering, which is how the tool is checked against a run of record.
from __future__ import annotations

import argparse  # command line
import json  # reports and sidecars
import os  # attempt binding
import subprocess  # device co-tenancy samples
import threading  # the co-tenancy sampler beside the captures
import time  # wall clock
from pathlib import Path  # paths

import numpy as np  # host arrays

import dtlib  # package root
from dtlib import allocation, config, glare, optics_v2, renders, renderstage, run  # the harness the notebook uses

try:
    import cupy as cp  # device arrays for the per-class statistics
except ImportError:
    cp = None

EXPERIMENT = "measured_optics_v2"
NOISE_ARMS = ("v1_reference", "v1_repeat", "v1_anchor")
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]


def release_views(views_dir: Path, names: list[str], knobs: dict) -> tuple[list[dict], dict[str, str]]:
    """The published views of every preset with their pose, exposure and variant, and each preset's calibration view, as the notebook's section 3.2 reads them."""
    views, calibration = [], {}
    for report_path in sorted(views_dir.glob("*/capture_report.json")):
        preset = report_path.parent.name
        payload = renders.read_capture_report(report_path)
        calibration[preset] = f"{preset}__{payload['exposure']['calibration_view']}"
        for capture in payload["captures"]:
            if names and capture["view"] not in names and capture["view"] != payload["exposure"]["calibration_view"]:
                continue
            exposure_block = capture["exposure"]
            expected = (("tonemap_op", knobs["EXPOSURE_TONEMAP_OP"]), ("film_iso", knobs["EXPOSURE_FILM_ISO"]), ("f_number", knobs["EXPOSURE_F_NUMBER"]), ("responsivity", knobs["EXPOSURE_RESPONSIVITY"]), ("srgb_to_gamma", knobs["EXPOSURE_SRGB_TO_GAMMA"]))
            mismatch = {key: (exposure_block[key], value) for key, value in expected if exposure_block[key] != value}
            if mismatch or bool(capture["denoiser"]) != bool(knobs["RENDER_DENOISER"]) or capture["renderer"] != "PathTracing":
                raise RuntimeError(f"{report_path} view {capture['view']} was rendered under a different contract: {mismatch} denoiser={capture['denoiser']} renderer={capture['renderer']}")
            view = {"name": f"{preset}__{capture['view']}", "position": capture["position"], "look_at": capture["look_at"], "exposure_time_s": float(exposure_block["exposure_time_s"]),
                    "focal_length_mm": float(capture["focal_length_mm"]), "horizontal_aperture_mm": float(capture["horizontal_aperture_mm"]), "variant": {"set": knobs["OPTICS_VARIANT_SET"], "selection": preset}}
            if capture.get("up"):
                view["up"] = capture["up"]
            views.append(view)
    if not views:
        raise RuntimeError(f"no published views under {views_dir} match {names or 'all'}")
    return views, calibration


class CoTenancy:
    """Samples every compute process on the granted device while the captures run, so a ladder point records who else shared the card."""

    def __init__(self, uuid: str, interval_s: float) -> None:
        self.uuid, self.interval_s, self.samples, self._stop = uuid, interval_s, [], threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "-i", self.uuid, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            procs = [line.split(",") for line in out.stdout.strip().splitlines() if line.strip()]
            self.samples.append({"t": time.time(), "processes": len(procs), "used_mib": sum(float(p[1]) for p in procs if len(p) > 1)})
            self._stop.wait(self.interval_s)

    def __enter__(self) -> CoTenancy:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=self.interval_s * 2)

    def summary(self) -> dict:
        if not self.samples:
            return {"samples": 0}
        procs = [s["processes"] for s in self.samples]
        used = [s["used_mib"] for s in self.samples]
        return {"samples": len(procs), "processes_median": float(np.median(procs)), "processes_max": int(max(procs)), "used_mib_median": float(np.median(used)), "used_mib_max": float(max(used))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True, help="concurrent Kit owners over the nine noise launches")
    parser.add_argument("--label", required=True, help="names this ladder point's run directory")
    parser.add_argument("--replay", type=Path, help="score the launches under this directory instead of rendering")
    parser.add_argument("--arms", default=",".join(NOISE_ARMS), help="render only these noise arms; a point split across jobs is scored afterwards with --replay over the gathered launches")
    args = parser.parse_args()
    render_arms = [a for a in args.arms.split(",") if a]
    if set(render_arms) - set(NOISE_ARMS):
        raise ValueError(f"--arms {render_arms} names arms outside {NOISE_ARMS}")

    attempt_root = Path(os.environ["DT_ATTEMPT_ROOT"])
    attempt = json.loads((attempt_root / "attempt.json").read_text(encoding="utf-8"))
    if attempt["experiment"] != EXPERIMENT:
        raise ValueError(f"attempt {attempt['attempt_id']} was allocated for {attempt['experiment']}, not {EXPERIMENT}")
    K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / "jwst" / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
    pkg_path = config.path_resolver(TEAM_ROOT)
    spec_path = K("OPTICS_JWST_SPEC", "config/targets/jwst/measured_optics_v2.yaml", pkg_path)
    views_dir = K("OPTICS_JWST_VIEWS_DIR", "/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders", config.as_path)
    view_names = K("OPTICS_VIEW_NAMES", "", config.as_str_list)
    width, height = K("OPTICS_WIDTH", 1920, int), K("OPTICS_HEIGHT", 1080, int)
    total_spp, anchor_factor = K("OPTICS_TOTAL_SPP", 128, int), K("OPTICS_ANCHOR_FACTOR", 4, int)
    required_mib = K("OPTICS_REQUIRED_MIB", 6300, int)
    timeout_s = K("OPTICS_CAPTURE_TIMEOUT_S", 7200.0, float)
    annotators = K("OPTICS_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
    variant_prim = K("OPTICS_VARIANT_PRIM", "/World/Environment")
    # the capture contract knobs, read with the notebook's own defaults so the launch flags and contract are byte-identical
    for name, default, kind in (("OPTICS_VARIANT_SET", "lighting", None), ("EXPOSURE_TONEMAP_OP", 1, int), ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float),
                                ("EXPOSURE_RESPONSIVITY", 1.0, float), ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool), ("EXPOSURE_LADDER", "2.0,2e-9,1", None), ("EXPOSURE_LADDER_SPP", 32, int),
                                ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float), ("EXPOSURE_TARGET_MEDIAN", 0.2121, float), ("EXPOSURE_CLIPPED_MAX", 0.25, float),
                                ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float), ("EXPOSURE_SETTLE_STEPS", 1, int),
                                ("RENDER_DENOISER", True, config.as_bool), ("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit", None), ("KIT_WARMUP_STEPS", 2, int)):
        K(name, default, kind)
    unlit_quanta = K("GLARE_UNLIT_QUANTA", 1.0, float)
    min_pixels = K("GLARE_MIN_GROUP_PIXELS", 1, int)
    min_pairs = K("GLARE_MIN_PAIRS_PER_STRATUM", 3, int)
    multiplier = K("GLARE_TOL_NOISE_MULTIPLIER", 3.0, float)
    draws = K("GLARE_TOL_BOOTSTRAP_DRAWS", 20000, int)
    numerator = K("GLARE_NUMERATOR_CLASSES", "primary_mirror_segment", config.as_str_list)
    denominator = K("GLARE_DENOMINATOR_CLASSES", "thermal_blanket,spacecraft_bus", config.as_str_list)
    current_tol = K("GLARE_RATIO_TOL_STOPS", 1.0, float)
    sample_s = float(os.environ.get("DT_LADDER_COTENANCY_S", "5"))
    knobs = K.values()

    granted = allocation.detect()
    device = bool(granted.in_allocation and granted.device_uuids and cp is not None)
    xp = cp if device else np
    git = run.git_identity(TEAM_ROOT)
    run.seed_everything()
    out_root = attempt_root / "outputs" / "ladder" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{args.label}"
    out_root.mkdir(parents=True)
    print(f"[LADDER start] label={args.label} workers={args.workers} replay={args.replay or 'no'} job={granted.job_id or 'none'} shards={granted.shards} budget_mib={granted.budget_mib} "
          f"device={granted.device_uuids[0] if granted.device_uuids else 'none'} array_module={xp.__name__} commit={git['commit'][:12]} worktree={git['state']} out={out_root}", flush=True)

    spec = optics_v2.load_spec(spec_path)
    stage_path = Path(spec["release_stage"])
    views, calibration = release_views(views_dir, view_names, knobs)
    arms = {"v1_reference": total_spp, "v1_repeat": total_spp, "v1_anchor": total_spp * anchor_factor}
    presets = sorted({v["variant"]["selection"] for v in views})
    print(f"[LADDER plan] arms={','.join(arms)} presets={','.join(presets)} views={len(views)} launches={len(arms) * len(presets)} stage={stage_path} required_mib={required_mib * args.workers}", flush=True)

    launches, cotenancy = {}, {"samples": 0}
    t0 = time.time()
    if args.replay:
        for arm in arms:
            for preset in presets:
                launches[f"{arm}__{preset}"] = {"out_dir": args.replay / f"{arm}__{preset}"}
    else:
        if device:
            allocation.require(granted, required_mib * args.workers, what=f"{args.workers} concurrent noise-arm capture(s) at {width}x{height}")
        requests = {}
        for arm, spp in arms.items():
            if arm not in render_arms:
                continue
            for preset in presets:
                preset_views = [v for v in views if v["variant"]["selection"] == preset]
                requests[f"{arm}__{preset}"] = {
                    "name": f"optics_{arm}_{preset}", "stage_path": stage_path, "views": preset_views, "out_dir": out_root / "launches" / f"{arm}__{preset}", "log_path": out_root / "logs" / f"capture_{arm}_{preset}.log",
                    "width": width, "height": height, "total_spp": spp, "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": float(preset_views[0]["exposure_time_s"]), "calibration_view": calibration[preset],
                    "annotators": annotators, "timeout_s": timeout_s, "cache": None, "extra_flags": ["--variant-prim", variant_prim], "image": None,
                }
        (out_root / "logs").mkdir(parents=True, exist_ok=True)
        with CoTenancy(granted.device_uuids[0], sample_s) if device else _NoSampler() as sampler:
            results = renderstage.capture_many(requests, workers=args.workers)
        cotenancy = sampler.summary()
        failed = [key for key, res in results.items() if not res.ok]
        if failed:
            raise RuntimeError(f"noise-arm captures failed: {failed}; see {out_root / 'logs'}")
        for key, res in results.items():
            launches[key] = {"out_dir": res.out_dir, "elapsed_s": res.elapsed_s}
    capture_s = time.time() - t0
    if not args.replay and len(render_arms) < len(NOISE_ARMS):
        rows = [{"launch": k, "elapsed_s": v["elapsed_s"], "peak_process_mib": (json.loads((Path(v["out_dir"]) / "capture_report.json").read_text(encoding="utf-8")).get("memory_peak") or {}).get("peak_process_mib")} for k, v in launches.items()]
        partial = {"schema": "optics_noise_ladder_part_v1", "label": args.label, "workers": args.workers, "arms": render_arms, "job": granted.job_id, "shards": granted.shards, "commit": git["commit"], "worktree": git["state"],
                   "capture_s": round(capture_s, 1), "launches": rows, "cotenancy": cotenancy, "launches_dir": str(out_root / "launches")}
        (out_root / "ladder_part.json").write_text(json.dumps(partial, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"[LADDER part] arms={','.join(render_arms)} launches={len(rows)} capture_s={partial['capture_s']} cotenancy={cotenancy} report={out_root / 'ladder_part.json'}; score the gathered point with --replay", flush=True)
        return 0

    stats, luma, launch_rows = {arm: [] for arm in arms}, {}, []
    for key, entry in launches.items():
        arm, preset = key.split("__", 1)
        payload = json.loads((Path(entry["out_dir"]) / "capture_report.json").read_text(encoding="utf-8"))
        # the shader_warmup span is the launch-level validity signal tools/derive_glare_tolerance.py applies (D-apmc5-041)
        warmup = [float(n["total_s"]) for n in payload.get("nvtx") or [] if n.get("range") == "shader_warmup"]
        launch_rows.append({"launch": key, "views": len(payload.get("captures", [])), "elapsed_s": entry.get("elapsed_s", payload.get("elapsed_s")),
                            "peak_process_mib": (payload.get("memory_peak") or {}).get("peak_process_mib"), "total_spp": payload.get("total_spp"),
                            "shader_warmup_s": max(warmup) if warmup else None})
        for view in [v for v in views if v["variant"]["selection"] == preset]:
            loaded = renders.load_view(Path(entry["out_dir"]), view["name"])
            labels = ((loaded["labels"] or {}).get("annotators") or {}).get("semantic_segmentation") or {}
            linear_valid = int(loaded["sidecar"]["exposure"]["tonemap_op"]) == 1
            rgb = xp.asarray(loaded["arrays"]["rgb"])
            p, name = view["name"].split("__", 1)
            for row in glare.class_means(rgb, xp.asarray(loaded["arrays"]["semantic_segmentation"]), labels.get("idToLabels", {}), linear_valid=linear_valid, xp=xp):
                stats[arm].append({"render": f"{p}/{name}", **{k: row[k] for k in ("class", "pixels", "mean_linear", "mean_display")}})
            weights = xp.asarray(np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
            luma[(arm, view["name"])] = (rgb[..., :3].astype(xp.float32) / 255.0) @ weights
        print(f"[LADDER launch] {launch_rows[-1]}", flush=True)

    groups = {"gold": numerator, "aluminium": denominator}
    kw = {"unlit_floor": unlit_quanta * glare.linear_quantum(), "min_group_pixels": min_pixels, "min_pairs_per_stratum": min_pairs}
    noise = {name: glare.stratified_ratio_check(stats[arm], groups, stats["v1_reference"], tolerance_stops=current_tol, **kw) for name, arm in (("repeat", "v1_repeat"), ("anchor", "v1_anchor"))}
    floors_by = {name: glare.stratum_floors(result, draws=draws, seed=run.PROJECT_SEED, xp=xp) for name, result in noise.items()}
    floors, parts = {}, {}
    for stratum in sorted({s["stratum"] for r in noise.values() for s in r["strata"]}):
        if all(stratum in floors_by[name] for name in floors_by):
            parts[stratum] = {name: floors_by[name][stratum] for name in floors_by}
            floors[stratum] = max(part["floor"] for part in parts[stratum].values())
    tolerance = glare.tolerance_from_floors(floors, multiplier)
    mad = {}
    for arm in ("v1_repeat", "v1_anchor"):
        values = [float(xp.abs(luma[(arm, v["name"])] - luma[("v1_reference", v["name"])]).mean()) for v in views]
        mad[arm] = {"views": len(values), "median": float(np.median(values)), "max": float(max(values))}
    medians = {name: {s["stratum"]: s.get("median_log2_diff") for s in result["strata"] if s.get("measurable")} for name, result in noise.items()}
    result = {
        "schema": "optics_noise_ladder_v1", "label": args.label, "workers": args.workers, "replay": str(args.replay) if args.replay else None, "attempt": attempt["attempt_id"],
        "job": granted.job_id, "shards": granted.shards, "commit": git["commit"], "worktree": git["state"], "capture_s": round(capture_s, 1),
        "launches": launch_rows, "cotenancy": cotenancy, "floors_stops": floors, "floor_parts": parts, "stratum_medians_log2": medians, "tolerance_stops": tolerance["tolerance_stops"],
        "worst_stratum": tolerance["worst_stratum"], "luma_mad_vs_reference": mad, "multiplier": multiplier, "bootstrap_draws": draws, "seed": run.PROJECT_SEED,
        "units_per_hour": round(len(launches) / (capture_s / 3600.0), 3) if not args.replay and capture_s > 0 else None,
    }
    (out_root / "ladder_point.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    # the noise comparisons in the notebook's own record shape, so tools/derive_glare_tolerance.py reads a ladder point as it reads a run
    (out_root / "glare_noise_floor.json").write_text(json.dumps({"repeat": noise["repeat"], "anchor": noise["anchor"]}, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"[LADDER done] workers={args.workers} tolerance_stops={result['tolerance_stops']:.6g} floors={ {k: round(v, 7) for k, v in floors.items()} } medians={medians} mad={mad} "
          f"capture_s={result['capture_s']} units_per_hour={result['units_per_hour']} cotenancy={cotenancy} report={out_root / 'ladder_point.json'}", flush=True)
    return 0


class _NoSampler:
    """Stands in for the co-tenancy sampler when no device is granted."""

    def __enter__(self) -> _NoSampler:
        return self

    def __exit__(self, *exc) -> None:
        return None

    def summary(self) -> dict:
        return {"samples": 0}


if __name__ == "__main__":
    raise SystemExit(main())
