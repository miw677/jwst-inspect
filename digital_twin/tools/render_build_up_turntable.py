#!/usr/bin/env python3
"""Render the JWST build-up turntable (G1-15S) as a presentation sequence under RTX path tracing: author the build-up layer over the pinned scene, render every frame at its own time code from the authored /DemoCamera in chunks that each finish whole, skip finished chunks on a restart, then encode the sequence with a poster and a sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pxr import Gf, Usd, UsdGeom  # the authored camera and the stage time range

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import config, renderstage  # noqa: E402

RENDER_CATEGORY = "presentation"
SCENE = Path(os.environ.get("DT_TURNTABLE_SCENE", "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/jwst_inspect_scene_v4.usda"))
EXPOSURE_FILE = Path(os.environ.get("DT_TURNTABLE_EXPOSURE_FILE", str(SCENE.parent / "lighting_exposure_v1.json")))
CAMERA_PRIM = os.environ.get("DT_TURNTABLE_CAMERA_PRIM", "/DemoCamera")
WIDTH = int(os.environ.get("DT_TURNTABLE_WIDTH", "3840"))
HEIGHT = int(os.environ.get("DT_TURNTABLE_HEIGHT", "2160"))
TOTAL_SPP = int(os.environ.get("DT_TURNTABLE_TOTAL_SPP", "128"))
# the checkpoint interval: frames one capture launch renders and finishes whole
CHUNK_FRAMES = int(os.environ.get("DT_TURNTABLE_CHUNK_FRAMES", "32"))
WORKERS = int(os.environ.get("DT_TURNTABLE_WORKERS", "1"))
# frames rendered in test mode, for structural checks only
TEST_FRAMES = int(os.environ.get("DT_TURNTABLE_TEST_FRAMES", "4"))
ANNOTATORS = os.environ.get("DT_TURNTABLE_ANNOTATORS", "rgb,distance_to_camera,semantic_segmentation")
CODEC = os.environ.get("DT_TURNTABLE_CODEC", "h264_nvenc")
QUALITY = os.environ.get("DT_TURNTABLE_QUALITY", "19")


def sha256_file(path: Path) -> str:
    """Digest of the bytes on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log_event(progress: Path, **event) -> None:
    """Append one line to the progress and health log, flushed as it happens."""
    event = {"utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "job": os.environ.get("SLURM_JOB_ID", "absent"), **event}
    with progress.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
    print(f"[TURNTABLE {event['event']}] {json.dumps({k: v for k, v in event.items() if k != 'event'})}", flush=True)


def author_layer(out: Path, lighting: str) -> Path:
    """Author the build-up layer with the request's own tool, writing only inside this run's directory."""
    layer = out / "usd" / "jwst_build_up_rotation.usda"
    layer.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DEMO_SOURCE_STAGE": str(SCENE), "DEMO_OUT": str(layer), "DEMO_LIGHTING_VARIANT": lighting}
    started = time.perf_counter()
    done = subprocess.run([sys.executable, str(PACKAGE / "tools" / "jwst_build_up_rotation.py")], env=env, capture_output=True, text=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "author.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode != 0:
        raise SystemExit(f"authoring the build-up layer failed ({done.returncode}); see {out / 'logs' / 'author.log'}")
    print(f"[TURNTABLE author] layer={layer} bytes={layer.stat().st_size:,} sha256={sha256_file(layer)[:16]} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return layer


def camera_view(stage: Usd.Stage) -> dict:
    """Position, aim and lens of the authored demo camera, in the form capture_suite poses its own camera with."""
    prim = stage.GetPrimAtPath(CAMERA_PRIM)
    if not prim or not prim.IsA(UsdGeom.Camera):
        raise SystemExit(f"no camera at {CAMERA_PRIM} in the authored layer")
    camera = UsdGeom.Camera(prim)
    world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    eye = world.ExtractTranslation()
    forward = world.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
    up = world.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()
    reach = float(camera.GetClippingRangeAttr().Get()[1]) / 4.0
    return {"position": list(eye), "look_at": list(eye + forward * reach), "up": list(up), "focal_length_mm": float(camera.GetFocalLengthAttr().Get()), "horizontal_aperture_mm": float(camera.GetHorizontalApertureAttr().Get())}


def chunk_complete(chunk_dir: Path, frames: list[int]) -> bool:
    """A chunk counts as finished only when its capture report is measured and every frame's image and sidecar are on disk."""
    report = chunk_dir / "capture_report.json"
    if not report.is_file():
        return False
    try:
        status = json.loads(report.read_text(encoding="utf-8")).get("status")
    except json.JSONDecodeError:
        return False
    return status == "MEASURED" and all((chunk_dir / f"t{f:05d}__rgb.png").is_file() and (chunk_dir / f"t{f:05d}.sidecar.json").is_file() for f in frames)


def capture_knobs() -> tuple[dict, float, str]:
    """The Kit and exposure knobs of a turntable capture, its launch timeout and the knob registry hash, read from the pipeline layer and the environment."""
    layers = [PACKAGE / "config/common/pipeline.yaml"]
    K = config.Registry("build_up_turntable_v1", layers)
    knobs = {name: K(name, default, cast) for name, default, cast in (
        ("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit", str), ("RENDER_DENOISER", True, config.as_bool), ("KIT_WARMUP_STEPS", 2, int),
        ("EXPOSURE_TONEMAP_OP", 1, int), ("EXPOSURE_FILM_ISO", 100.0, float), ("EXPOSURE_F_NUMBER", 5.0, float), ("EXPOSURE_RESPONSIVITY", 1.0, float),
        ("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool), ("EXPOSURE_SETTLE_STEPS", 1, int), ("EXPOSURE_LADDER", "2.0,2e-9,1", str), ("EXPOSURE_LADDER_SPP", 32, int),
        ("EXPOSURE_BAND_LOW", 0.05, float), ("EXPOSURE_BAND_HIGH", 0.90, float), ("EXPOSURE_TARGET_MEDIAN", 0.2121, float), ("EXPOSURE_CLIPPED_MAX", 0.25, float),
        ("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float), ("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float), ("EXPOSURE_PROBE_STOPS", 2.0, float))}
    timeout_s = K("TURNTABLE_RENDER_TIMEOUT_S", 7200.0, float)
    K.freeze()
    return knobs, timeout_s, K.config_hash


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's output directory for this sequence")
    parser.add_argument("--lighting", default=os.environ.get("DT_TURNTABLE_LIGHTING", "mirror_specular"), help="the release lighting preset, whose calibrated exposure is held for every frame")
    args = parser.parse_args()
    out = args.out_dir
    mode = os.environ.get("DT_RUN_MODE", "full")
    progress = out / "progress.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    knobs, timeout_s, config_hash = capture_knobs()

    calibration = json.loads(EXPOSURE_FILE.read_text(encoding="utf-8"))["presets"]
    if args.lighting not in calibration:
        raise SystemExit(f"lighting {args.lighting!r} has no calibrated exposure in {EXPOSURE_FILE}; calibrated presets are {sorted(calibration)}")
    exposure_time = float(calibration[args.lighting]["exposure_time_s"])
    layer = author_layer(out, args.lighting)
    stage = Usd.Stage.Open(str(layer))
    view = camera_view(stage)
    first, last = int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode())
    fps = float(stage.GetTimeCodesPerSecond())
    frames = list(range(first, last + 1)) if mode == "full" else list(range(first, last + 1, max(1, (last - first) // max(1, TEST_FRAMES - 1))))[:TEST_FRAMES]
    chunks = [frames[i:i + CHUNK_FRAMES] for i in range(0, len(frames), CHUNK_FRAMES)]
    print(f"[TURNTABLE start] mode={mode} scene={SCENE} lighting={args.lighting} exposure_time_s={exposure_time} frames={len(frames)} time_codes={frames[0]}..{frames[-1]} fps={fps:g} chunks={len(chunks)} chunk_frames={CHUNK_FRAMES} workers={WORKERS} {WIDTH}x{HEIGHT} spp={TOTAL_SPP} category={RENDER_CATEGORY} camera={CAMERA_PRIM} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    commit = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log_event(progress, event="launch", mode=mode, frames=len(frames), chunks=len(chunks), chunk_frames=CHUNK_FRAMES, workers=WORKERS, width=WIDTH, height=HEIGHT, spp=TOTAL_SPP, commit=commit[:12])

    common = {"stage_path": layer, "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP, "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": exposure_time, "render_category": RENDER_CATEGORY,
              "annotators": ANNOTATORS, "require_semantic_classes": 0, "max_unlabelled_fraction": 1.0, "timeout_s": timeout_s, "cache_family": "build_up_turntable"}
    requests = {}
    for index, ids in enumerate(chunks):
        chunk_dir = out / "frames" / f"chunk_{index:04d}"
        if chunk_complete(chunk_dir, ids):
            log_event(progress, event="skip", chunk=index, frames=f"{ids[0]}..{ids[-1]}", reason="finished by an earlier launch")
            continue
        if chunk_dir.exists():
            # a chunk an interruption cut short is kept as evidence and rendered again from its first frame
            kept = out / "frames" / "interrupted" / f"chunk_{index:04d}__{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(chunk_dir), str(kept))
            log_event(progress, event="redo", chunk=index, frames=f"{ids[0]}..{ids[-1]}", partial_kept=str(kept.relative_to(out)), partial_frames=len(list(kept.glob("*__rgb.png"))))
        requests[f"chunk_{index:04d}"] = {"name": f"turntable_chunk_{index:04d}", "views": [{"name": f"t{f:05d}", "time_code": f, **view} for f in ids], "out_dir": chunk_dir, "log_path": out / "logs" / f"chunk_{index:04d}.log", "calibration_view": f"t{ids[0]:05d}", **common}
    print(f"[TURNTABLE plan] to_render={len(requests)} skipped={len(chunks) - len(requests)} of {len(chunks)} chunks", flush=True)
    for name, request in requests.items():
        log_event(progress, event="queued", chunk=int(name.split("_")[1]), views=len(request["views"]))
    def log_chunk(name: str, result: renderstage.CaptureResult) -> None:
        report = result.report or {}
        # each chunk is logged as it finishes, so the health log shows progress while the launch runs
        log_event(progress, event="chunk_done" if result.ok else "chunk_failed", chunk=int(name.split("_")[1]), status=result.status, elapsed_s=round(result.elapsed_s, 1), reason=result.reason,
                  peak_process_mib=(report.get("memory_peak") or {}).get("peak_process_mib"), frames_per_hour=round(len(requests[name]["views"]) * 3600 / result.elapsed_s, 1) if result.elapsed_s else None)

    results = renderstage.capture_many(requests, workers=WORKERS, on_result=log_chunk) if requests else {}
    failed = {n: r.reason for n, r in results.items() if not r.ok}
    if failed:
        raise SystemExit(f"turntable chunks failed: {failed}")

    ordered = out / "ordered"
    ordered.mkdir(exist_ok=True)
    rows = []
    for index, ids in enumerate(chunks):
        chunk_dir = out / "frames" / f"chunk_{index:04d}"
        if not chunk_complete(chunk_dir, ids):
            raise SystemExit(f"chunk {index} is not complete after rendering: {chunk_dir}")
        for f in ids:
            png, sidecar_path = chunk_dir / f"t{f:05d}__rgb.png", chunk_dir / f"t{f:05d}.sidecar.json"
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            time_record = sidecar.get("time") or {}
            if sidecar.get("render_category") != RENDER_CATEGORY or time_record.get("time_code") != float(f):
                raise SystemExit(f"frame {f}: sidecar states category {sidecar.get('render_category')!r} and time {time_record.get('time_code')!r}, expected {RENDER_CATEGORY!r} at {f}")
            dst = ordered / f"frame_{len(rows):05d}.png"
            if dst.exists():
                dst.unlink()
            os.link(png, dst)
            rows.append({"frame": len(rows), "time_code": f, "png": str(png.relative_to(out)), "sha256": sha256_file(png), "sidecar": str(sidecar_path.relative_to(out)), "render_category": sidecar["render_category"], "timeline_time_code": time_record.get("timeline_time_code")})
    name = "jwst_build_up_turntable"
    video, poster = out / f"{name}.mp4", out / f"{name}_poster.png"
    encode = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:g}", "-i", str(ordered / "frame_%05d.png"), "-c:v", CODEC, "-pix_fmt", "yuv420p"]
    encode += ["-rc", "vbr", "-cq", QUALITY, "-b:v", "0", "-preset", "p7"] if CODEC.endswith("nvenc") else ["-crf", QUALITY, "-preset", "slow"]
    encode += ["-movflags", "+faststart", str(video)]
    print(f"[TURNTABLE encode] {' '.join(encode)}", flush=True)
    t0 = time.time()
    subprocess.run(encode, check=True)
    shutil.copyfile(ordered / f"frame_{len(rows) - 1:05d}.png", poster)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames,width,height,codec_name,r_frame_rate", "-of", "json", str(video)], capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    if int(stream["nb_read_frames"]) != len(rows):
        raise SystemExit(f"encoded {stream['nb_read_frames']} frames against {len(rows)}")
    events = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    sidecar = {
        "schema": "dt-turntable-sequence-v1", "name": name, "task_card": "G1-15S", "render_category": RENDER_CATEGORY, "mode": mode, "scene": str(SCENE), "layer": str(layer.relative_to(out)), "layer_sha256": sha256_file(layer),
        "lighting": args.lighting, "exposure_time_s": exposure_time, "exposure_source": str(EXPOSURE_FILE), "camera": {"prim": CAMERA_PRIM, **view}, "width": WIDTH, "height": HEIGHT, "total_spp": TOTAL_SPP,
        "renderer": "RTX path tracing (capture_suite reference renderer)", "frames": len(rows), "time_codes": [frames[0], frames[-1]], "fps": fps, "duration_s": len(rows) / fps,
        "checkpoint": {"chunk_frames": CHUNK_FRAMES, "chunks": len(chunks), "workers": WORKERS, "launches": sum(e["event"] == "launch" for e in events), "skipped_on_resume": sum(e["event"] == "skip" for e in events), "redone": sum(e["event"] == "redo" for e in events)},
        "codec": CODEC, "quality": QUALITY, "video": str(video.relative_to(out)), "video_sha256": sha256_file(video), "video_bytes": video.stat().st_size, "poster": str(poster.relative_to(out)), "encoded_stream": stream,
        "frame_rows": rows, "config_hash": config_hash, "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "this_launch_elapsed_s": round(time.time() - started, 1), "encode_elapsed_s": round(time.time() - t0, 1),
    }
    temporary = out / f"{name}.sidecar.json.tmp"
    temporary.write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    temporary.replace(out / f"{name}.sidecar.json")
    log_event(progress, event="sequence_done", frames=len(rows), video_sha256=sidecar["video_sha256"][:16], duration_s=round(len(rows) / fps, 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
