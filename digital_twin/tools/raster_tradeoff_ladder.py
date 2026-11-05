#!/usr/bin/env python3
"""Render raster_tradeoff_v1's reference launch with a ladder of concurrent workers and report launches per hour, so the trade-off's worker count comes from a measurement."""
# The lane, views, frame, samples, exposure and launch contract are the notebook's own, resolved from the same configuration layers and DT_ overrides.
# Each worker renders on its own Kit shader cache lane, warmed first when cold, exactly as the notebook's appearance launches do.
from __future__ import annotations

import argparse  # command line
import json  # the ladder report
import os  # attempt binding and knobs
import statistics  # medians of the device samples
import time  # wall clock
from concurrent.futures import ThreadPoolExecutor  # the concurrent launches of one ladder point
from pathlib import Path  # paths

import dtlib  # package root
from dtlib import allocation, cache, config, container, lanes, raster, run, telemetry  # the harness the notebook uses

EXPERIMENT = "raster_tradeoff_v1"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
EXPOSURE_KNOBS = (("EXPOSURE_TONEMAP_OP", int), ("EXPOSURE_FILM_ISO", float), ("EXPOSURE_F_NUMBER", float), ("EXPOSURE_RESPONSIVITY", float), ("EXPOSURE_SRGB_TO_GAMMA", config.as_bool),
                  ("EXPOSURE_LADDER", str), ("EXPOSURE_LADDER_SPP", int), ("EXPOSURE_BAND_LOW", float), ("EXPOSURE_BAND_HIGH", float), ("EXPOSURE_TARGET_MEDIAN", float),
                  ("EXPOSURE_CLIPPED_MAX", float), ("EXPOSURE_SUBJECT_MIN_FRACTION", float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", float), ("EXPOSURE_PROBE_STOPS", float), ("EXPOSURE_SETTLE_STEPS", int))
KIT_KNOBS = (("RENDER_DENOISER", config.as_bool), ("KIT_EXPERIENCE", str), ("KIT_WARMUP_STEPS", int))


def resolve() -> tuple[config.Registry, dict]:
    """Every knob the reference launch reads, from the notebook's configuration layers; a knob the layers do not declare is an error."""
    registry = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])

    def need(name: str, cast):
        value = registry(name, None, cast)
        if value is None:
            raise SystemExit(f"knob {name} is declared in no configuration layer and has no DT_{name}")
        return value

    knobs = {
        "release": need("TRADEOFF_RELEASE_STAGE", config.as_path), "renders_root": need("TRADEOFF_RENDERS_ROOT", config.as_path),
        "catalogue": need("TRADEOFF_LANE_CATALOGUE", config.as_path), "presets": need("TRADEOFF_PRESETS", config.as_str_list),
        "variant_prim": need("TRADEOFF_VARIANT_PRIM", str), "variant_set": need("TRADEOFF_VARIANT_SET", str), "views": need("TRADEOFF_VIEWS", int),
        "width": need("TRADEOFF_WIDTH", int), "height": need("TRADEOFF_HEIGHT", int), "total_spp": need("TRADEOFF_TOTAL_SPP", int),
        "settle_frames": need("TRADEOFF_SETTLE_FRAMES", int), "temporal_modes": need("TRADEOFF_TEMPORAL_MODES", config.as_str_list),
        "annotators": need("TRADEOFF_ANNOTATORS", str), "clipping": tuple(float(v) for v in need("TRADEOFF_CLIPPING", config.as_str_list)),
        "required_mib": need("TRADEOFF_REQUIRED_MIB", int), "timeout_s": need("TRADEOFF_TIMEOUT_S", float),
        "rtx": {name: need(name, cast) for name, cast in EXPOSURE_KNOBS + KIT_KNOBS},
    }
    return registry, knobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=os.environ.get("DT_TRADEOFF_LADDER_WORKERS", "1,2,3"), help="comma-separated worker counts, one ladder point each")
    parser.add_argument("--lane", default=os.environ.get("DT_TRADEOFF_LADDER_LANE", "pt_mdl"), help="the RTX lane every launch renders; the reference, the trade-off's longest launch, by default")
    parser.add_argument("--preset", default=os.environ.get("DT_TRADEOFF_LADDER_PRESET", ""), help="the lighting preset whose retained views each launch renders; the first trade-off preset by default")
    parser.add_argument("--interval-s", type=float, default=float(os.environ.get("DT_TRADEOFF_LADDER_SAMPLE_S", "1")), help="device sampling cadence")
    args = parser.parse_args()

    attempt_root = Path(os.environ["DT_ATTEMPT_ROOT"])
    attempt = json.loads((attempt_root / "attempt.json").read_text(encoding="utf-8"))
    if attempt["experiment"] != EXPERIMENT:
        raise SystemExit(f"attempt {attempt['attempt_id']} was allocated for {attempt['experiment']}, not {EXPERIMENT}")
    out = attempt_root / "outputs" / "ladder"
    out.mkdir(parents=True, exist_ok=True)
    granted = allocation.detect()
    if not (granted.in_allocation and granted.device_uuids):
        raise SystemExit(f"the ladder needs a granted device: in_allocation={granted.in_allocation} devices={len(granted.device_uuids)}")
    registry, knobs = resolve()
    config_hash = registry.freeze()
    # the source the launches read is the source at start; the clone may move while the job runs
    git = run.git_identity(TEAM_ROOT)
    counts = sorted({int(w) for w in args.workers.split(",") if w.strip()})
    if not counts or counts[0] < 1:
        raise SystemExit(f"worker counts must be positive, got {args.workers!r}")
    required = knobs["required_mib"] * counts[-1]
    print(f"[LADDER plan] commit={git['commit'][:12]} worktree={git['state']} counts={counts} lane={args.lane} granted_mib={granted.budget_mib} required_mib={required} per_launch_mib={knobs['required_mib']} device={granted.device_uuids[0]} config_sha256={config_hash[:16]}", flush=True)
    if granted.budget_mib < required:
        raise SystemExit(f"granted {granted.budget_mib} MiB is below the {required} MiB {counts[-1]} concurrent launches need")

    catalogue_path = knobs["catalogue"] if knobs["catalogue"].is_absolute() else TEAM_ROOT / knobs["catalogue"]
    lane = lanes.load_catalogue(catalogue_path)[args.lane]
    if lane.backend != "rtx":
        raise SystemExit(f"lane {lane.id} renders on {lane.backend}; the ladder prices Kit launches, which are what share the device")
    preset = args.preset or knobs["presets"][0]
    report_path = knobs["renders_root"] / preset / "capture_report.json"
    settle = knobs["settle_frames"] if str(lane.mode) in knobs["temporal_modes"] else 0
    views = [{**view, "name": f"{preset}__{view['name']}", "variant": {"set": knobs["variant_set"], "selection": preset}, "settle_frames": settle} for view in raster.retained_views(report_path, count=knobs["views"])]
    print(f"[LADDER views] preset={preset} views={len(views)} px={knobs['width']}x{knobs['height']} spp={knobs['total_spp']} release={knobs['release']} report={report_path} sha256={run.sha256_file(report_path)[:16]}", flush=True)

    def capture(target: Path, launch_views: list[dict], cache_lane: int) -> raster.ProbeResult:
        """One reference launch on one cache lane, never resumed, so every point renders."""
        return raster.capture_lane(lane, release=knobs["release"], views=launch_views, out_dir=target, work_dir=out / "stages" / "release", knobs=knobs["rtx"], width=knobs["width"], height=knobs["height"], total_spp=knobs["total_spp"], clipping=knobs["clipping"], annotators=knobs["annotators"], require_semantic_classes=2, timeout_s=knobs["timeout_s"], cache=cache.Cache(out / "cache", enabled=False), repeat=0, resume=False, extra_flags=["--variant-prim", knobs["variant_prim"]], cache_lane=cache_lane)

    def cold(cache_lane: int) -> bool:
        directory = container.OV_CACHE_ROOT / f"capture_suite_raster_{str(lane.mode).lower()}_lane{cache_lane}"
        return not directory.exists() or not any(directory.iterdir())

    sampler = telemetry.Sampler(interval_s=args.interval_s, device_uuid=granted.device_uuids[0]).start()
    sampler.set_phase("warmup")
    to_warm = [cache_lane for cache_lane in range(counts[-1]) if cold(cache_lane)]
    print(f"[LADDER warmup] cold_cache_lanes={to_warm} of {list(range(counts[-1]))} mode={lane.mode}", flush=True)
    if to_warm:
        with ThreadPoolExecutor(max_workers=len(to_warm), thread_name_prefix="warmup") as pool:
            for cache_lane, result in zip(to_warm, pool.map(lambda c: capture(out / "warmup" / f"lane{c}", views[:1], c), to_warm), strict=True):
                if not result.ok:
                    raise SystemExit(f"warm-up of cache lane {cache_lane} failed: {result.reason} log={result.log_path}")
                print(f"[LADDER warm] cache_lane={cache_lane} launch_s={result.elapsed_s:,.1f} warm_after={not cold(cache_lane)}", flush=True)

    points = []
    for workers in counts:
        phase = f"workers_{workers}"
        sampler.set_phase(phase)
        print(f"[LADDER point start] workers={workers} launches={workers} views_per_launch={len(views)}", flush=True)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=phase) as pool:
            results = list(pool.map(lambda i, w=workers: capture(out / f"workers_{w}" / f"launch_{i}", views, i), range(workers)))
        wall_s = time.perf_counter() - started
        samples = [s for s in sampler.samples if s["phase"] == phase]
        utils = sorted(s["gpu_util_pct"] for s in samples)
        process_mib = [float((c.get("device_memory") or {}).get("process_mib") or 0.0) for r in results if r.ok for c in r.payload.get("captures", [])]
        ok = all(r.ok for r in results)
        point = {
            "workers": workers, "launches": workers, "views_per_launch": len(views), "ok": ok, "wall_s": round(wall_s, 2),
            "units_per_hour": round(3600.0 * workers / wall_s, 3) if ok else 0.0, "launch_s": [round(r.elapsed_s, 2) for r in results],
            "gpu_util_median": statistics.median(utils) if utils else None, "gpu_util_p95": utils[int(0.95 * (len(utils) - 1))] if utils else None,
            "device_used_mib_peak": max((s["gpu_mem_mib"] for s in samples), default=None), "process_mib_peak": max(process_mib) if process_mib else None,
            "samples": len(samples), "failed": [{"launch": i, "reason": r.reason, "log": str(r.log_path)} for i, r in enumerate(results) if not r.ok],
        }
        points.append(point)
        print(f"[LADDER point] workers={workers} ok={ok} wall_s={wall_s:,.1f} units_per_hour={point['units_per_hour']} launch_s={point['launch_s']} gpu_util_median={point['gpu_util_median']} process_mib_peak={point['process_mib_peak']}", flush=True)
        if not ok:
            break
    sampler.stop()

    best = max((p for p in points if p["ok"]), key=lambda p: p["units_per_hour"], default=None)
    record = {
        "schema": "raster_tradeoff_ladder_v1", "attempt": attempt["attempt_id"], "job_id": granted.job_id, "device_uuid": granted.device_uuids[0], "granted_mib": granted.budget_mib,
        "commit": git["commit"], "worktree": git["state"], "config_sha256": config_hash, "lane": lane.id, "mode": str(lane.mode), "preset": preset, "views_per_launch": len(views),
        "frame": [knobs["width"], knobs["height"]], "total_spp": knobs["total_spp"], "release": str(knobs["release"]), "release_sha256": run.sha256_file(knobs["release"]),
        "unit": "one reference launch of one preset's retained views", "points": points, "best_workers": best["workers"] if best else None,
        "rule": "units_per_hour is launches completed per hour of wall clock at that worker count, every launch rendering the same views on its own warmed cache lane",
    }
    path = out / "ladder.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    sampler.frame().to_csv(out / "ladder_samples.csv", index=False)
    print(f"[LADDER done] points={[(p['workers'], p['units_per_hour']) for p in points]} best_workers={record['best_workers']} report={path} sha256={run.sha256_file(path)[:16]}", flush=True)
    if not all(p["ok"] for p in points) or len(points) != len(counts):
        raise SystemExit("a ladder point failed; see the failed launches in the report")


if __name__ == "__main__":
    main()
