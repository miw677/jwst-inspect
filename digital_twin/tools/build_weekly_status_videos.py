#!/usr/bin/env python3
"""Build the weekly status videos from retained renders and captures: labelled slides with crossfades, encoded on the granted GPU, each with a sidecar and a poster."""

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

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build_weekly_status_figures import difference_panel

def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def device_module():
    """CuPy on the granted GPU when DT_VIDEO_DEVICE is cuda, numpy when it is cpu; a cuda request without a visible device stops the build."""
    wanted = knob("DT_VIDEO_DEVICE", "cuda")
    if wanted == "cpu":
        return np, "cpu"
    import cupy

    count = cupy.cuda.runtime.getDeviceCount()
    if count < 1:
        raise SystemExit(f"DT_VIDEO_DEVICE=cuda but detected devices=0 (configured cuda); run inside a GPU grant or set DT_VIDEO_DEVICE=cpu")
    props = cupy.cuda.runtime.getDeviceProperties(0)
    return cupy, f"cuda:{props['name'].decode()} {props['totalGlobalMem'] / 2**30:.1f} GiB"


def load_panel(path: Path, crop: list[float] | None) -> Image.Image:
    """Open one source image as RGB, optionally cropped to a [left, top, right, bottom] box in image fractions."""
    image = Image.open(path).convert("RGB")
    if crop:
        left, top, right, bottom = (float(v) for v in crop)
        if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
            raise ValueError(f"crop {crop} for {path} is not a box inside [0, 1]")
        image = image.crop((round(left * image.width), round(top * image.height), round(right * image.width), round(bottom * image.height)))
    return image


def panel_paths(spec: dict) -> list[Path]:
    """The retained frames one panel reads: its image, or both frames of a difference panel."""
    return [Path(p) for p in spec["diff"]] if "diff" in spec else [Path(spec["path"])]


def compose_slide(video: dict, slide: dict, size: tuple[int, int], fonts: dict, xp) -> Image.Image:
    """Lay the slide's panels out in one row under the video title and above the slide caption."""
    width, height = size
    title_px, caption_px, label_px, gap = (int(knob(k, d)) for k, d in (("DT_VIDEO_TITLE_PX", "56"), ("DT_VIDEO_CAPTION_PX", "64"), ("DT_VIDEO_LABEL_PX", "40"), ("DT_VIDEO_GAP_PX", "12")))
    frame = Image.new("RGB", size, (18, 18, 18))
    draw = ImageDraw.Draw(frame)
    draw.text((20, 12), video["title"], fill=(240, 240, 240), font=fonts["title"])
    panels = slide["panels"]
    area_w = (width - gap * (len(panels) + 1)) // len(panels)
    area_h = height - title_px - caption_px - label_px
    for index, spec in enumerate(panels):
        image = difference_panel(*panel_paths(spec), float(spec["gain"]), spec.get("crop"), xp)[0] if "diff" in spec else load_panel(Path(spec["path"]), spec.get("crop"))
        scale = min(area_w / image.width, area_h / image.height)
        # resample nearest keeps each source pixel a visible block, so cameras of different resolution are compared without smoothing
        method = {"lanczos": Image.LANCZOS, "nearest": Image.NEAREST}[spec.get("resample", "lanczos")]
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), method)
        x0 = gap + index * (area_w + gap)
        x = x0 + (area_w - image.width) // 2
        y = title_px + label_px + (area_h - image.height) // 2
        frame.paste(image, (x, y))
        if spec.get("label"):
            draw.text((x0, title_px + 6), spec["label"], fill=(118, 185, 0), font=fonts["label"])
    if slide.get("caption"):
        draw.text((20, height - caption_px + 14), slide["caption"], fill=(220, 220, 220), font=fonts["caption"])
    return frame


def encoder_args(codec: str, quality: str) -> list[str]:
    """ffmpeg arguments for the configured encoder."""
    if codec.endswith("_nvenc"):
        return ["-c:v", codec, "-preset", knob("DT_VIDEO_NVENC_PRESET", "p5"), "-rc", "vbr", "-cq", quality, "-b:v", "0"]
    return ["-c:v", codec, "-preset", knob("DT_VIDEO_X264_PRESET", "slow"), "-crf", quality]


def build_video(video: dict, out_root: Path, fonts: dict, xp, device: str) -> dict:
    """Compose, blend and encode one video; write its mp4, poster and sidecar and return the manifest row."""
    size = (int(knob("DT_VIDEO_WIDTH", "1920")), int(knob("DT_VIDEO_HEIGHT", "1080")))
    fps = int(video.get("fps", knob("DT_VIDEO_FPS", "24")))
    hold_s = float(video.get("hold_s", knob("DT_VIDEO_HOLD_S", "2.5")))
    fade_s = float(video.get("fade_s", knob("DT_VIDEO_FADE_S", "0.5")))
    codec, quality = knob("DT_VIDEO_CODEC", "h264_nvenc"), knob("DT_VIDEO_QUALITY", "20")
    out_dir = out_root / video["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{video['id']}.mp4"
    hold, fade = max(1, round(hold_s * fps)), max(0, round(fade_s * fps))
    total = len(video["slides"]) * hold + max(0, len(video["slides"]) - 1) * fade
    print(f"[VIDEO] {video['id']} start slides={len(video['slides'])} frames={total} fps={fps} hold_s={hold_s} fade_s={fade_s} size={size[0]}x{size[1]} codec={codec} quality={quality} blend={device} out={mp4}", flush=True)
    start = time.time()
    slides = [compose_slide(video, slide, size, fonts, xp) for slide in video["slides"]]
    slides[0].save(out_dir / f"{video['id']}_poster.png", optimize=True)
    temporary = mp4.with_name(mp4.stem + ".tmp.mp4")
    command = ["ffmpeg", "-hide_banner", "-loglevel", knob("DT_VIDEO_FFMPEG_LOGLEVEL", "error"), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", *encoder_args(codec, quality), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    written = 0
    arrays = [xp.asarray(np.asarray(s, dtype=np.uint8)) for s in slides]
    for index, current in enumerate(arrays):
        raw = current.tobytes() if xp is np else xp.asnumpy(current).tobytes()
        for _ in range(hold):
            process.stdin.write(raw)
        written += hold
        if index + 1 < len(arrays) and fade:
            a, b = current.astype(xp.float32), arrays[index + 1].astype(xp.float32)
            for step in range(1, fade + 1):
                w = step / (fade + 1)
                blended = (a * (1.0 - w) + b * w).round().clip(0, 255).astype(xp.uint8)
                process.stdin.write(blended.tobytes() if xp is np else xp.asnumpy(blended).tobytes())
            written += fade
        print(f"[VIDEO] {video['id']} slide {index + 1}/{len(arrays)} frames_written={written}/{total} elapsed_s={time.time() - start:.1f}", flush=True)
    process.stdin.close()
    if process.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {video['id']} with exit {process.returncode}: {' '.join(command)}")
    temporary.replace(mp4)
    sources = {}
    for slide in video["slides"]:
        for spec in slide["panels"]:
            for path in panel_paths(spec):
                sources.setdefault(str(path), {"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size})
    sidecar = {
        "schema": "dt-weekly-video-v1",
        "id": video["id"],
        "title": video["title"],
        "caption": video.get("caption", ""),
        "cards": video.get("cards", []),
        "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
        "blend_device": device,
        "encoder": {"codec": codec, "quality": quality, "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]},
        "fps": fps,
        "frames": written,
        "duration_s": round(written / fps, 3),
        "size": list(size),
        "hold_s": hold_s,
        "fade_s": fade_s,
        "slides": [{"caption": s.get("caption", ""), "panels": [{**({"diff": p["diff"], "gain": p["gain"]} if "diff" in p else {"path": p["path"]}), "label": p.get("label", ""), "crop": p.get("crop")} for p in s["panels"]]} for s in video["slides"]],
        "sources": list(sources.values()),
        "mp4": {"file": mp4.name, "bytes": mp4.stat().st_size, "sha256": digest(mp4)},
    }
    sidecar_path = out_dir / f"{video['id']}.sidecar.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    print(f"[VIDEO] {video['id']} done frames={written} duration_s={sidecar['duration_s']} bytes={sidecar['mp4']['bytes']} sha256={sidecar['mp4']['sha256'][:12]} sources={len(sources)} elapsed_s={time.time() - start:.1f}", flush=True)
    return {"id": video["id"], "mp4": str(mp4), "sidecar": str(sidecar_path), "frames": written, "duration_s": sidecar["duration_s"], "bytes": sidecar["mp4"]["bytes"], "sha256": sidecar["mp4"]["sha256"]}


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="videos_spec.json beside the report assets")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    parser.add_argument("--only", action="append", default=[], help="build only these video ids; repeat for several")
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    videos = [v for v in spec["videos"] if not args.only or v["id"] in args.only]
    font_path = knob("DT_VIDEO_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not Path(font_path).is_file():
        raise SystemExit(f"font {font_path} not found; set DT_VIDEO_FONT")
    fonts = {name: ImageFont.truetype(font_path, int(knob(k, d))) for name, k, d in (("title", "DT_VIDEO_TITLE_FONT_PX", "34"), ("caption", "DT_VIDEO_CAPTION_FONT_PX", "30"), ("label", "DT_VIDEO_LABEL_FONT_PX", "28"))}
    xp, device = device_module()
    print(f"[VIDEO] building {len(videos)} of {len(spec['videos'])} videos for {spec['report']} into {args.out_dir} blend={device} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [build_video(v, args.out_dir, fonts, xp, device) for v in videos]
    manifest = {"schema": "dt-weekly-videos-v1", "report": spec["report"], "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "spec_sha256": digest(args.spec), "videos": rows}
    out = args.out_dir / "videos_manifest.json"
    out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[VIDEO] done videos={len(rows)} seconds={sum(r['duration_s'] for r in rows):.1f} bytes={sum(r['bytes'] for r in rows)} manifest={out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
