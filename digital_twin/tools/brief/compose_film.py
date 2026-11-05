#!/usr/bin/env python3
"""Compose the sponsor film from a script of segments: live real-time captures, frame-locked path-traced clips and stills, each letterboxed to one frame size and rate, titled and labelled with how it was made, faded in and out, encoded on the GPU and joined without re-encoding.

Every source is a retained run output named through a root the command line binds; the film's sidecar records each source's digest, trim and label, and the build refuses a film longer than BRIEF_FILM_MAX_S.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def probe_seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def review(film: Path, rows: list[dict], fps: float) -> dict:
    """Freezes, black runs and cadence of the composed film; a freeze inside a clip fails it, since only the still segments hold a frame by design."""
    freeze_s, noise_db, black_s = knob("BRIEF_FILM_FREEZE_S", 2.0), knob("BRIEF_FILM_FREEZE_NOISE_DB", -60.0), knob("BRIEF_FILM_BLACK_S", 1.0)
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-hwaccel", "cuda", "-i", str(film), "-vf", f"freezedetect=n={noise_db}dB:d={freeze_s},blackdetect=d={black_s}", "-an", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stderr
    starts = [float(line.split("freeze_start: ")[1].split()[0]) for line in log.splitlines() if "freeze_start: " in line]
    ends = [float(line.split("freeze_end: ")[1].split()[0]) for line in log.splitlines() if "freeze_end: " in line]
    ends += [probe_seconds(film)] * (len(starts) - len(ends))
    blacks = [line.split("black_start:")[1].strip() for line in log.splitlines() if "black_start:" in line]
    spans, cursor = [], 0.0
    for row in rows:
        spans.append((cursor, cursor + row["seconds"], row))
        cursor += row["seconds"]
    freezes = []
    for start, end in zip(starts, ends, strict=True):
        inside = [row["id"] for a, b, row in spans if row["kind"] == "clip" and start < b and end > a]
        freezes.append({"start_s": start, "end_s": end, "clip_segments": inside})
    frames = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", str(film)], capture_output=True, text=True, check=True).stdout.strip())
    expected = round(probe_seconds(film) * fps)
    result = {"freeze_window_s": freeze_s, "freeze_noise_db": noise_db, "freezes": freezes, "freezes_in_clips": sum(1 for f in freezes if f["clip_segments"]), "black_runs": blacks,
              "frames": frames, "expected_frames": expected, "cadence_ok": abs(frames - expected) <= 1}
    print(f"[FILM review] freezes={len(freezes)} in_clips={result['freezes_in_clips']} black_runs={len(blacks)} frames={frames} expected={expected} cadence_ok={result['cadence_ok']}", flush=True)
    return result


def escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\u2019").replace("%", "\\%")


def segment(item: dict, source: Path, out: Path, width: int, height: int, fps: float, font: str, codec: str, quality: int) -> float:
    """One normalized segment: trimmed or held, letterboxed, titled, labelled and faded."""
    fade = knob("BRIEF_FILM_FADE_S", 0.5)
    title_px, label_px = int(knob("BRIEF_FILM_TITLE_FRAC", 0.034) * height), int(knob("BRIEF_FILM_LABEL_FRAC", 0.022) * height)
    if item["kind"] == "still":
        duration = float(item["hold_s"])
        inputs = ["-loop", "1", "-framerate", str(fps), "-t", f"{duration}", "-i", str(source)]
    else:
        start = float(item.get("start_s", 0.0))
        available = probe_seconds(source) - start
        duration = min(float(item.get("duration_s", available)), available)
        inputs = ["-ss", f"{start}", "-t", f"{duration}", "-i", str(source)]
    margin = int(0.03 * height)
    filters = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x121212",
        f"fps={fps}",
        "format=yuv420p",
        f"drawtext=fontfile={font}:text='{escape(item['title'])}':fontcolor=0xf0f0f0:fontsize={title_px}:x={margin}:y={margin}:box=1:boxcolor=0x121212@0.55:boxborderw={title_px // 4}",
        f"drawtext=fontfile={font}:text='{escape(item['label'])}':fontcolor=0x76b900:fontsize={label_px}:x=w-tw-{margin}:y=h-th-{margin}:box=1:boxcolor=0x121212@0.55:boxborderw={label_px // 4}",
        f"fade=t=in:st=0:d={fade}",
        f"fade=t=out:st={max(0.0, duration - fade)}:d={fade}",
    ]
    if item.get("caption"):
        filters.insert(-2, f"drawtext=fontfile={font}:text='{escape(item['caption'])}':fontcolor=0xe8e8e8:fontsize={label_px}:x={margin}:y=h-th-{margin}:box=1:boxcolor=0x121212@0.55:boxborderw={label_px // 4}")
    command = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-an", "-vf", ",".join(filters), "-r", str(fps), "-c:v", codec, "-preset", "p7", "-cq", str(quality), "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(command, check=True)
    return probe_seconds(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("script", type=Path, help="film script: segments with kind, source, trim or hold, title and label")
    parser.add_argument("--root", action="append", default=[], help="name=path binding for the {name} roots the script's sources use")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    roots = dict(item.split("=", 1) for item in args.root)
    script = json.loads(args.script.read_text())
    width, height, fps = knob("BRIEF_FILM_WIDTH", 3840), knob("BRIEF_FILM_HEIGHT", 2160), knob("BRIEF_VIDEO_FPS", 30.0)
    codec, quality, limit = knob("BRIEF_VIDEO_CODEC", "h264_nvenc"), knob("BRIEF_VIDEO_CQ", 18), knob("BRIEF_FILM_MAX_S", 600.0)
    font = knob("BRIEF_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    work = args.out.parent / f"{args.out.stem}_segments"
    work.mkdir(parents=True, exist_ok=True)
    print(f"[FILM] start segments={len(script['segments'])} {width}x{height}@{fps} codec={codec} cq={quality} limit_s={limit} roots={roots}", flush=True)
    rows, parts, total = [], [], 0.0
    for index, item in enumerate(script["segments"]):
        source = Path(item["source"].format(**roots))
        if not source.is_file():
            raise SystemExit(f"segment {item['id']}: source {source} is absent")
        part = work / f"{index:02d}_{item['id']}.mp4"
        seconds = segment(item, source, part, width, height, fps, font, codec, quality)
        total += seconds
        parts.append(part)
        rows.append({"id": item["id"], "kind": item["kind"], "label": item["label"], "title": item["title"], "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                     "start_s": item.get("start_s"), "requested_s": item.get("duration_s", item.get("hold_s")), "seconds": seconds})
        print(f"[FILM segment] {index + 1}/{len(script['segments'])} {item['id']} kind={item['kind']} label={item['label']!r} seconds={seconds:.2f} total_s={total:.2f}", flush=True)
        if total > limit:
            raise SystemExit(f"film reaches {total:.1f} s at segment {item['id']}, over BRIEF_FILM_MAX_S={limit}")
    listing = work / "concat.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(args.out)], check=True)
    seconds = probe_seconds(args.out)
    if seconds > limit:
        raise SystemExit(f"film is {seconds:.1f} s, over BRIEF_FILM_MAX_S={limit}")
    shares = {}
    for row in rows:
        shares[row["label"]] = shares.get(row["label"], 0.0) + row["seconds"]
    checked = review(args.out, rows, fps)
    sidecar = {"schema": "brief-film-v1", "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "script": str(args.script),
               "script_sha256": hashlib.sha256(args.script.read_bytes()).hexdigest(), "width": width, "height": height, "fps": fps, "codec": codec, "seconds": seconds, "limit_s": limit,
               "seconds_by_label": shares, "segments": rows, "review": checked, "film": str(args.out), "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    if checked["freezes_in_clips"] or not checked["cadence_ok"]:
        raise SystemExit(f"film review failed: freezes_in_clips={checked['freezes_in_clips']} cadence_ok={checked['cadence_ok']}; see {args.out.with_suffix('.sidecar.json')}")
    print(f"[FILM] done film={args.out} seconds={seconds:.1f} by_label={json.dumps({k: round(v, 1) for k, v in shares.items()})} elapsed_s={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
