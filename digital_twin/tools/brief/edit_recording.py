#!/usr/bin/env python3
"""Edit a live screen recording into a time-compressed film at a constant frame rate from rendered frames alone: repeated capture frames collapse into the frames the renderer drew, and the film steps through those frames by the motion they carry, so every output frame moves the picture by about the same amount.

Nothing is synthesized. Each output frame is one rendered frame of the recording, shown once; where the scene moves quickly every rendered frame is kept, where it creeps the film steps over several, and where it holds still for longer than the still window only the start of the hold is kept. The full window stays in frame. The sidecar records every kept frame with its recording time, the speed-up of every stretch and the cut holds.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from smooth_recording import changed_fraction, frames, knob, probe, review, sha256  # noqa: E402


def grey_small(frame: torch.Tensor, region: list[int] | None, scale: int, ignore: list[list[int]] = ()) -> torch.Tensor:
    """The motion region of a uint8 HxWx3 frame as a grey image reduced by the scale factor, on the device, with the ignored regions blanked so their own changes never pace the film."""
    if ignore:
        frame = frame.clone()
        for ix, iy, iw, ih in ignore:
            frame[iy : iy + ih, ix : ix + iw] = 0
    if region:
        x, y, w, h = region
        frame = frame[y : y + h, x : x + w]
    grey = frame[..., 0].float() * 0.299 + frame[..., 1].float() * 0.587 + frame[..., 2].float() * 0.114
    return F.avg_pool2d(grey[None, None], scale)[0, 0] if scale > 1 else grey


def plan(motion: np.ndarray, target: float, max_skip: int, still_level: float, still_s: float, keep_s: float, times: np.ndarray, fps: float) -> tuple[list[int], list[dict]]:
    """The rendered frames the film shows: a frame is kept once the motion since the last kept frame reaches the target or the skip limit, and a hold below the still level longer than the still window keeps only its first keep seconds of film."""
    kept, cuts, accumulated, skipped, hold_start, hold_kept = [0], [], 0.0, 0, None, 0
    for i in range(1, len(motion)):
        still = motion[i] < still_level
        if still and hold_start is None:
            hold_start, hold_kept = i, 0
        elif not still and hold_start is not None:
            if times[i - 1] - times[hold_start] > still_s:
                cuts.append({"from_s": float(times[hold_start]), "to_s": float(times[i - 1]), "film_s_kept": hold_kept / fps})
            hold_start = None
        accumulated += motion[i]
        skipped += 1
        if accumulated >= target or skipped >= max_skip:
            if hold_start is not None and times[i] - times[hold_start] > still_s and hold_kept >= keep_s * fps:
                accumulated, skipped = 0.0, 0
                continue
            kept.append(i)
            hold_kept += 1 if hold_start is not None else 0
            accumulated, skipped = 0.0, 0
    if hold_start is not None and times[-1] - times[hold_start] > still_s:
        cuts.append({"from_s": float(times[hold_start]), "to_s": float(times[-1]), "film_s_kept": hold_kept / fps})
    if kept[-1] != len(motion) - 1:
        kept.append(len(motion) - 1)
    return kept, cuts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0, help="trim start in recording seconds")
    parser.add_argument("--end", type=float, help="trim end in recording seconds")
    parser.add_argument("--motion", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), help="the region whose change paces the film, such as the viewport; the whole window is always shown")
    parser.add_argument("--ignore", type=int, nargs=4, action="append", default=[], metavar=("X", "Y", "WIDTH", "HEIGHT"), help="a region inside the motion region whose changes do not count, such as a frame-rate overlay; repeat for several")
    parser.add_argument("--plan-targets", type=float, nargs="+", help="print the film each target motion would make, from one scan, and write nothing")
    args = parser.parse_args()
    fps = knob("EDIT_FPS", 30.0)
    level, duplicate = knob("SMOOTH_PIXEL_LEVEL", 24), knob("SMOOTH_DUPLICATE_FRACTION", 0.0005)
    scale = knob("EDIT_MOTION_SCALE", 4)
    motion_level = knob("EDIT_MOTION_LEVEL", 12.0)  # grey levels a reduced pixel must move to count as motion
    target = knob("EDIT_TARGET_MOTION", 0.5)  # percent of the motion region moving past the motion level per output frame
    max_skip = knob("EDIT_MAX_SKIP", 12)  # rendered frames a single output frame may step over
    still_level, still_s, keep_s = knob("EDIT_STILL_LEVEL", 0.02), knob("EDIT_STILL_S", 2.0), knob("EDIT_STILL_KEEP_S", 0.5)
    codec, quality, preset, maxrate = knob("EDIT_CODEC", "h264_nvenc"), knob("EDIT_CQ", 20), knob("EDIT_PRESET", "p6"), knob("EDIT_MAXRATE", "24M")
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in this process; run inside a GPU allocation")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    info = probe(args.recording)
    print(f"[EDIT start] recording={args.recording} {info['width']}x{info['height']} capture_fps={info['fps']:.3f} trim={args.start}..{args.end} motion={args.motion} out_fps={fps} target={target} max_skip={max_skip} still_level={still_level} still_s={still_s} keep_s={keep_s} device={props.name}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # pass 1: rendered frames, their first-appearance times and the motion each carries since the rendered frame before it
    times, motion, means, index, last, last_small, total = [], [], [], [], None, None, 0
    for t, frame in frames(args.recording, info, args.start, args.end, None):
        current = torch.from_numpy(frame.copy()).to(device)
        if last is None or changed_fraction(current, last, level) > duplicate:
            small = grey_small(current, args.motion, scale, args.ignore)
            # the share of the region, in percent, whose grey level moved past the motion level: codec noise and denoiser shimmer stay below it, so a hold reads as still
            motion.append(0.0 if last_small is None else float(((small - last_small).abs() > motion_level).float().mean() * 100.0))
            means.append(float(small.mean()))
            times.append(t)
            index.append(total)
            last_small = small
        last, total = current, total + 1
        if total % 1800 == 0:
            print(f"[EDIT scan] capture_frames={total} rendered={len(times)} elapsed_s={time.perf_counter() - started:.0f}", flush=True)
    if len(times) < 2:
        raise RuntimeError(f"{args.recording} holds {len(times)} rendered frames in the trim; nothing moves")
    times_a, motion_a = np.array(times), np.array(motion)
    rendered_fps = (len(times) - 1) / (times_a[-1] - times_a[0])
    if args.plan_targets:
        print(f"[EDIT motion] rendered={len(times)} rendered_fps={rendered_fps:.2f} motion p10={np.percentile(motion_a, 10):.3f} p50={np.median(motion_a):.3f} p90={np.percentile(motion_a, 90):.3f} p99={np.percentile(motion_a, 99):.3f}", flush=True)
        for candidate in args.plan_targets:
            kept, cuts = plan(motion_a, candidate, max_skip, still_level, still_s, keep_s, times_a, fps)
            speed = np.diff(times_a[kept]) * fps
            print(f"[EDIT plan target={candidate}] kept={len(kept)} film_s={len(kept) / fps:.1f} source_s={times_a[-1] - times_a[0]:.1f} speed_median={np.median(speed):.2f} speed_p95={np.percentile(speed, 95):.2f} holds_cut={len(cuts)} cut_s={sum(c['to_s'] - c['from_s'] for c in cuts):.1f}", flush=True)
        return 0
    kept, cuts = plan(motion_a, target, max_skip, still_level, still_s, keep_s, times_a, fps)
    # a kept frame whose mean grey level jumps away from both kept neighbours while they agree is a single-frame flicker of the renderer or an overlay, and the film drops it
    flicker_level, flicker_agree = knob("EDIT_FLICKER_LEVEL", 4.0), knob("EDIT_FLICKER_AGREE", 1.5)
    means_a = np.array(means)
    flickers = [kept[i] for i in range(1, len(kept) - 1) if abs(means_a[kept[i]] - means_a[kept[i - 1]]) > flicker_level and abs(means_a[kept[i]] - means_a[kept[i + 1]]) > flicker_level and abs(means_a[kept[i - 1]] - means_a[kept[i + 1]]) < flicker_agree]
    dropped = [{"recording_s": round(float(times_a[k]), 4), "mean": round(float(means_a[k]), 3), "neighbours": [round(float(means_a[kept[kept.index(k) - 1]]), 3), round(float(means_a[kept[kept.index(k) + 1]]), 3)]} for k in flickers]
    kept = [k for k in kept if k not in set(flickers)]
    print(f"[EDIT flicker] dropped={len(dropped)} level={flicker_level} agree={flicker_agree} at_recording_s={[d['recording_s'] for d in dropped]}", flush=True)
    steps = np.diff(times_a[kept])
    speed = steps * fps
    print(f"[EDIT plan] capture_frames={total} rendered={len(times)} rendered_fps={rendered_fps:.2f} kept={len(kept)} film_s={len(kept) / fps:.1f} source_s={times_a[-1] - times_a[0]:.1f} speed_median={np.median(speed):.2f} speed_p95={np.percentile(speed, 95):.2f} holds_cut={len(cuts)} motion_median={np.median(motion_a):.3f}", flush=True)

    # pass 2: write the kept rendered frames, each once, at the film rate
    width, height = info["width"], info["height"]
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-", "-c:v", codec, "-preset", preset, "-cq", str(quality),
                                "-maxrate", str(maxrate), "-bufsize", str(maxrate), "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    wanted = {index[k] for k in kept}
    written = 0
    for capture_index, (_, frame) in enumerate(frames(args.recording, info, args.start, args.end, None)):
        if capture_index in wanted:
            encoder.stdin.write(frame.tobytes())
            written += 1
            if written % 600 == 0:
                print(f"[EDIT write] written={written}/{len(kept)} elapsed_s={time.perf_counter() - started:.0f}", flush=True)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"encoder exited {encoder.returncode}")
    result = review(args.out, fps)
    sidecar = {
        "schema": "brief-edit-recording-v1", "utc": datetime.now(UTC).isoformat(timespec="seconds"), "source": {"path": str(args.recording), "sha256": sha256(args.recording), **info},
        "trim_s": [args.start, args.end], "capture_frames": total, "rendered_frames": len(times), "rendered_fps": rendered_fps,
        "output": {"path": str(args.out), "sha256": sha256(args.out), "frames_written": written, "synthesized_frames": 0, "fps": fps, "codec": codec, "cq": quality, "maxrate": maxrate, "duration_s": written / fps},
        "edit": {"motion_region": args.motion, "ignored_regions": args.ignore, "motion_scale": scale, "motion_level": motion_level, "motion_unit": "percent of the region past the motion level", "target_motion_per_frame": target, "max_skip": max_skip, "still_level": still_level, "still_window_s": still_s, "still_keep_s": keep_s,
                 "duplicate_rule": {"pixel_level": level, "changed_fraction": duplicate}, "kept_recording_s": [round(float(times_a[k]), 4) for k in kept],
                 "speed": {"median": float(np.median(speed)), "p05": float(np.percentile(speed, 5)), "p95": float(np.percentile(speed, 95)), "max": float(speed.max())}, "holds_cut": cuts,
                 "source_s": float(times_a[-1] - times_a[0]), "flicker_rule": {"level": flicker_level, "neighbour_agree": flicker_agree}, "flicker_dropped": dropped},
        "device": {"name": props.name, "torch": torch.__version__}, "review": result, "elapsed_s": time.perf_counter() - started,
    }
    sidecar_path = args.out.with_suffix(".sidecar.json")
    tmp = sidecar_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sidecar, indent=2))
    tmp.replace(sidecar_path)
    print(f"[EDIT done] out={args.out} frames={written} film_s={written / fps:.1f} from source_s={sidecar['edit']['source_s']:.1f} speed_median={sidecar['edit']['speed']['median']:.2f} holds_cut={len(cuts)} cadence_ok={result['cadence_ok']} elapsed_s={sidecar['elapsed_s']:.0f} sidecar={sidecar_path}", flush=True)
    return 0 if result["cadence_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
