#!/usr/bin/env python3
"""Render a seamless orbit loop of one published scene under RTX path tracing: frames at evenly spaced azimuths and one distance, exposure held for every frame (fixed from a measured capture report, or metered once on the first frame), frames split across capture owners by disjoint frame ids, then encoded to MP4 with a poster and a sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np  # bounds and frame partition
from pxr import Usd, UsdGeom, UsdLux  # render stage authoring

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import camerafit, config, lookdev, renderstage  # noqa: E402

CLEANROOM_PRIM = os.environ.get("DT_ORBIT_CLEANROOM_PRIM", "/World/LookdevCleanroom")


def sha256_file(path: Path) -> str:
    """Digest of the bytes on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_light(prim: Usd.Prim) -> bool:
    """Whether a prim is a UsdLux light."""
    return prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase)


def author_stage(out: Path, scene: Path, root: str, lighting: dict) -> tuple[Path, list[str]]:
    """Compose the scene for the loop: the clean-room dome with the scene's own lights off, or the scene's own lights as published."""
    stage = Usd.Stage.CreateNew(str(out))
    source = Usd.Stage.Open(str(scene))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    layers = [str(scene)]
    off: list[str] = []
    if lighting["kind"] == "cleanroom":
        layers.insert(0, str(lookdev.author_cleanroom(out.with_name(f"{out.stem}_cleanroom_light.usda"), radiance=float(lighting["radiance"]), prim_path=CLEANROOM_PRIM)))
    elif lighting["kind"] != "scene":
        raise SystemExit(f"lighting kind {lighting['kind']!r} is neither cleanroom nor scene")
    stage.GetRootLayer().subLayerPaths = layers
    if lighting["kind"] == "cleanroom":
        off = [str(p.GetPath()) for p in stage.Traverse() if is_light(p) and not str(p.GetPath()).startswith(CLEANROOM_PRIM)]
        for light in off:
            stage.OverridePrim(light).SetActive(False)
    for override in lighting.get("overrides", []):
        prim = stage.GetPrimAtPath(override["prim"])
        if not prim or not prim.IsValid():
            raise SystemExit(f"override names {override['prim']}, which the scene does not carry")
        attr = prim.GetAttribute(override["attribute"])
        if not attr:
            raise SystemExit(f"override names {override['prim']}.{override['attribute']}, which the scene does not carry")
        before = attr.Get()
        stage.OverridePrim(override["prim"]).GetAttribute(override["attribute"]).Set(type(before)(override["value"]) if before is not None else override["value"])
        print(f"[ORBIT override] {override['prim']}.{override['attribute']} {before} -> {override['value']} ({override.get('note', '')})", flush=True)
    stage.SetDefaultPrim(stage.GetPrimAtPath(root))
    stage.GetRootLayer().Save()
    return out, off


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="loop spec: target, scene, root, up, lighting and exposure")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's output directory for this loop")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    target = spec["target"]
    layers = [PACKAGE / "config/common/pipeline.yaml", PACKAGE / "config/experiments/appearance_audit_v1.yaml", PACKAGE / f"config/targets/{target}/target.yaml", PACKAGE / "config/experiments/lookdev_review_v1.yaml"]
    K = config.Registry("lookdev_review_v1", layers)
    knobs = {
        "KIT_EXPERIENCE": K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit"),
        "RENDER_DENOISER": K("RENDER_DENOISER", True, config.as_bool),
        "KIT_WARMUP_STEPS": K("KIT_WARMUP_STEPS", 2, int),
        "EXPOSURE_LADDER": K("EXPOSURE_LADDER", "2.0,2e-9,1"),
        "EXPOSURE_LADDER_SPP": K("EXPOSURE_LADDER_SPP", 32, int),
        "EXPOSURE_BAND_LOW": K("EXPOSURE_BAND_LOW", 0.05, float),
        "EXPOSURE_BAND_HIGH": K("EXPOSURE_BAND_HIGH", 0.90, float),
        "EXPOSURE_TARGET_MEDIAN": K("EXPOSURE_TARGET_MEDIAN", 0.2121, float),
        "EXPOSURE_CLIPPED_MAX": K("EXPOSURE_CLIPPED_MAX", 0.25, float),
        "EXPOSURE_SUBJECT_MIN_FRACTION": K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float),
        "EXPOSURE_DEPTH_BACKGROUND_FACTOR": K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float),
        "EXPOSURE_PROBE_STOPS": K("EXPOSURE_PROBE_STOPS", 2.0, float),
        "EXPOSURE_SETTLE_STEPS": K("EXPOSURE_SETTLE_STEPS", 1, int),
        "EXPOSURE_TONEMAP_OP": K("EXPOSURE_TONEMAP_OP", 1, int),
        "EXPOSURE_FILM_ISO": K("EXPOSURE_FILM_ISO", 100.0, float),
        "EXPOSURE_F_NUMBER": K("EXPOSURE_F_NUMBER", 5.0, float),
        "EXPOSURE_RESPONSIVITY": K("EXPOSURE_RESPONSIVITY", 1.0, float),
        "EXPOSURE_SRGB_TO_GAMMA": K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool),
    }
    radiance = K("LOOKDEV_CLEANROOM_RADIANCE", 1000.0, float)
    aperture_mm = K("LOOKDEV_CAMERA_APERTURE_MM", 20.955, float)
    timeout_s = K("LOOKDEV_RENDER_TIMEOUT_S", 3600.0, float)
    K.freeze()
    width = int(os.environ.get("DT_ORBIT_WIDTH", "1920"))
    height = int(os.environ.get("DT_ORBIT_HEIGHT", "1080"))
    total_spp = int(os.environ.get("DT_ORBIT_TOTAL_SPP", "64"))
    frames = int(os.environ.get("DT_ORBIT_FRAMES", str(spec.get("frames", 360))))
    fps = float(os.environ.get("DT_ORBIT_FPS", str(spec.get("fps", 30))))
    elevation = float(os.environ.get("DT_ORBIT_ELEVATION_DEG", str(spec.get("elevation_deg", 20.0))))
    start_az = float(os.environ.get("DT_ORBIT_START_AZIMUTH_DEG", str(spec.get("start_azimuth_deg", 0.0))))
    fill = float(os.environ.get("DT_ORBIT_FILL", str(spec.get("fill", 0.85))))
    focal_mm = float(os.environ.get("DT_ORBIT_FOCAL_MM", str(spec.get("focal_mm", 24.0))))
    workers = int(os.environ.get("DT_ORBIT_WORKERS", "1"))
    codec = os.environ.get("DT_ORBIT_CODEC", "h264_nvenc")
    quality = os.environ.get("DT_ORBIT_QUALITY", "19")
    lighting = dict(spec["lighting"])
    lighting.setdefault("radiance", radiance)
    out = args.out_dir
    (out / "usd").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[ORBIT] target={target} scene={spec['scene']} lighting={lighting['kind']} frames={frames} fps={fps} elevation_deg={elevation} fill={fill} focal_mm={focal_mm} aperture_mm={aperture_mm} {width}x{height} spp={total_spp} workers={workers} codec={codec} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)

    stage_path, lights_off = author_stage(out / "usd" / f"orbit_{lighting['kind']}.usda", Path(spec["scene"]), spec["root"], lighting)
    probe = Usd.Stage.Open(str(stage_path))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(probe.GetPrimAtPath(spec["root"])).ComputeAlignedRange()
    lo, hi = np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)
    up = np.asarray(spec.get("up", [0.0, 0.0, 1.0]), dtype=float)
    views = camerafit.orbit_views("frame", lo, hi, frames=frames, elevation_deg=elevation, start_azimuth_deg=start_az, focal_mm=focal_mm, aperture_mm=aperture_mm, aspect=width / height, fill=fill, up=up)
    print(f"[ORBIT views] frames={len(views)} distance_m={views[0]['distance_m']} bounds_min={np.round(lo, 3).tolist()} bounds_max={np.round(hi, 3).tolist()} lights_off={lights_off}", flush=True)

    common = {"width": width, "height": height, "total_spp": total_spp, "knobs": knobs, "annotators": spec.get("annotators", "rgb,distance_to_camera"), "require_semantic_classes": int(spec.get("require_semantic_classes", 0)), "max_unlabelled_fraction": float(spec.get("max_unlabelled_fraction", 1.0)), "timeout_s": timeout_s, "cache": None}
    exposure = lighting["exposure"]
    if exposure["mode"] == "fixed":
        report = json.loads(Path(exposure["from"]).read_text(encoding="utf-8"))
        if report.get("status") != "MEASURED":
            raise SystemExit(f"exposure source {exposure['from']} is not a measured capture report")
        exposure_time = float(report["exposure"]["base"]["exposure_time_s"])
        exposure_source = {"mode": "fixed", "from": exposure["from"]}
    elif exposure["mode"] == "meter_once":
        # a scene lit by one sun may hide most of the subject in shadow, so the spec can name the azimuth to meter on (the sunlit face)
        target_az = exposure.get("calibration_azimuth_deg")
        calib = views[0] if target_az is None else min(views, key=lambda v: abs((v["azimuth_deg"] - float(target_az) + 180.0) % 360.0 - 180.0))
        print(f"[ORBIT meter] calibration_view={calib['name']} azimuth_deg={calib['azimuth_deg']:.2f} requested_azimuth_deg={target_az}", flush=True)
        meter = renderstage.capture(name="orbit_meter", stage_path=stage_path, views=[{k: v for k, v in calib.items() if k not in ("distance_m", "azimuth_deg", "elevation_deg")}], out_dir=out / "meter", log_path=out / "logs" / "meter.log", exposure_mode="ladder", exposure_time_s=float(str(knobs["EXPOSURE_LADDER"]).split(",")[0]), exposure_scope="set", calibration_view=calib["name"], **common)
        if not meter.ok:
            raise SystemExit(f"exposure metering failed: {meter.reason}")
        exposure_time = float(meter.report["exposure"]["base"]["exposure_time_s"])
        exposure_source = {"mode": "meter_once", "calibration_view": calib["name"], "calibration_azimuth_deg": calib["azimuth_deg"], "requested_azimuth_deg": target_az, "report": str(meter.report_path)}
    else:
        raise SystemExit(f"exposure mode {exposure['mode']!r} is neither fixed nor meter_once")
    print(f"[ORBIT exposure] mode={exposure['mode']} exposure_time_s={exposure_time} held for every frame", flush=True)

    chunks = [list(range(w, frames, workers)) for w in range(workers)]
    requests = {}
    for w, ids in enumerate(chunks):
        if not ids:
            continue
        chunk_views = [{k: v for k, v in views[i].items() if k not in ("distance_m", "azimuth_deg", "elevation_deg")} for i in ids]
        # the renderer's exposure probe needs a lit view, so each owner probes on its frame nearest the metered azimuth
        target_az = exposure.get("calibration_azimuth_deg")
        probe_view = views[ids[0]] if target_az is None else min((views[i] for i in ids), key=lambda v: abs((v["azimuth_deg"] - float(target_az) + 180.0) % 360.0 - 180.0))
        requests[f"owner{w}"] = {"name": f"orbit_{lighting['kind']}_owner{w}", "stage_path": stage_path, "views": chunk_views, "out_dir": out / "frames" / f"owner{w}", "log_path": out / "logs" / f"owner{w}.log", "exposure_mode": "fixed", "exposure_time_s": exposure_time, "calibration_view": probe_view["name"], **common}
    print(f"[ORBIT partition] owners={len(requests)} frames_per_owner={[len(c) for c in chunks if c]} disjoint={sum(len(c) for c in chunks) == frames == len({i for c in chunks for i in c})}", flush=True)
    results = renderstage.capture_many(requests, workers=len(requests))
    failed = {n: r.reason for n, r in results.items() if not r.ok}
    if failed:
        raise SystemExit(f"orbit captures failed: {failed}")

    ordered = out / "ordered"
    ordered.mkdir(exist_ok=True)
    frame_rows = []
    for w, ids in enumerate(chunks):
        for i in ids:
            src = out / "frames" / f"owner{w}" / f"{views[i]['name']}__rgb.png"
            if not src.is_file():
                raise SystemExit(f"frame {i} missing: {src}")
            dst = ordered / f"frame_{i:05d}.png"
            if dst.exists():
                dst.unlink()
            os.link(src, dst)
            frame_rows.append({"frame": i, "azimuth_deg": views[i]["azimuth_deg"], "png": str(src), "sha256": sha256_file(src)})
    frame_rows.sort(key=lambda r: r["frame"])
    video = out / f"{spec['name']}.mp4"
    poster = out / f"{spec['name']}_poster.png"
    encode = ["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(ordered / "frame_%05d.png"), "-c:v", codec, "-pix_fmt", "yuv420p"]
    encode += ["-rc", "vbr", "-cq", quality, "-b:v", "0", "-preset", "p7"] if codec.endswith("nvenc") else ["-crf", quality, "-preset", "slow"]
    encode += ["-movflags", "+faststart", str(video)]
    print(f"[ORBIT encode] {' '.join(encode)}", flush=True)
    t0 = time.time()
    subprocess.run(encode, check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ordered / "frame_00000.png"), str(poster)], check=True)
    probe_out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames,width,height,codec_name,r_frame_rate", "-of", "json", str(video)], capture_output=True, text=True, check=True)
    stream = json.loads(probe_out.stdout)["streams"][0]
    if int(stream["nb_read_frames"]) != frames:
        raise SystemExit(f"encoded {stream['nb_read_frames']} frames against {frames}")
    sidecar = {
        "schema": "dt-orbit-loop-v1", "name": spec["name"], "target": target, "scene": spec["scene"], "root": spec["root"], "lighting": lighting, "lights_off": lights_off,
        "exposure_time_s": exposure_time, "exposure_source": exposure_source, "frames": frames, "fps": fps, "duration_s": frames / fps, "elevation_deg": elevation, "start_azimuth_deg": start_az,
        "distance_m": views[0]["distance_m"], "focal_length_mm": focal_mm, "horizontal_aperture_mm": aperture_mm, "fill": fill, "width": width, "height": height, "total_spp": total_spp,
        "renderer": "RTX path tracing (capture_suite reference renderer)", "owners": len(requests), "codec": codec, "quality": quality, "video": str(video), "video_sha256": sha256_file(video), "video_bytes": video.stat().st_size,
        "poster": str(poster), "encoded_stream": stream, "frame_rows": frame_rows, "bounds": {"min": lo.tolist(), "max": hi.tolist()}, "config_hash": K.config_hash,
        "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "render_elapsed_s": round(t0 - started, 1), "encode_elapsed_s": round(time.time() - t0, 1),
        "captures": {n: {"status": r.status, "elapsed_s": round(r.elapsed_s, 1), "out_dir": str(r.out_dir)} for n, r in results.items()},
    }
    (out / f"{spec['name']}.sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    print(f"[ORBIT done] video={video} bytes={video.stat().st_size:,} frames={frames} duration_s={frames / fps:.2f} sha256={sidecar['video_sha256'][:16]} elapsed_s={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
