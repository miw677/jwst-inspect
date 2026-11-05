"""Camera paths, grid composition and encoding for side-by-side lane films."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def catmull_rom(points: np.ndarray, samples: int, alpha: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a centripetal Catmull-Rom spline through the points and return the samples with their segment parameter."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        raise ValueError(f"a spline needs at least two points, got {len(points)}")
    padded = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    segments = len(points) - 1
    per_segment = max(2, samples // segments)
    out, params = [], []
    for k in range(segments):
        p0, p1, p2, p3 = padded[k:k + 4]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** alpha
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** alpha
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** alpha
        t = np.linspace(t1, t2, per_segment, endpoint=(k == segments - 1))[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        params.append(k + (t[:, 0] - t1) / (t2 - t1))
    return np.vstack(out), np.concatenate(params)


def speed_profile(fraction: np.ndarray, ease: float) -> np.ndarray:
    """Share of the path covered at each share of the film under a trapezoidal speed profile."""
    if not 0.0 < ease < 0.5:
        raise ValueError(f"ease fraction {ease} must lie strictly between 0 and 0.5")
    v = 1.0 / (1.0 - ease)
    head = 0.5 * v * fraction ** 2 / ease
    body = 0.5 * v * ease + v * (fraction - ease)
    tail = 1.0 - 0.5 * v * (1.0 - fraction) ** 2 / ease
    return np.where(fraction < ease, head, np.where(fraction > 1.0 - ease, tail, body))


@dataclass(frozen=True)
class CameraPath:
    """A camera move resampled into frames: positions, look-at points and the spline parameter of each frame."""

    positions: np.ndarray
    looks: np.ndarray
    segment: np.ndarray
    length_m: float
    keyframe_to_nearest_frame_m: np.ndarray
    step_m: np.ndarray


def camera_path(key_positions: np.ndarray, key_looks: np.ndarray, frames: int, *, ease: float, samples: int) -> CameraPath:
    """Spline the keyframe positions and look-at points and resample them by path length under the speed profile."""
    dense_pos, dense_param = catmull_rom(key_positions, samples)
    dense_look, _ = catmull_rom(key_looks, samples)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense_pos, axis=0), axis=1))]
    target = speed_profile(np.linspace(0.0, 1.0, frames), ease) * arc[-1] if frames > 1 else np.zeros(1)
    index = np.clip(np.searchsorted(arc, target), 0, len(arc) - 1)
    positions, looks = dense_pos[index], dense_look[index]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1) if frames > 1 else np.zeros(1)
    nearest = np.array([np.linalg.norm(positions - key, axis=1).min() for key in np.asarray(key_positions)])
    return CameraPath(positions, looks, dense_param[index], float(arc[-1]), nearest, steps)


@dataclass(frozen=True)
class Cell:
    """One lane's panel in a composed grid frame."""

    image: np.ndarray
    title: str
    subtitle: str
    detail: str
    accent: tuple[int, int, int]


def compose_grid(cells: list[Cell], *, columns: int, cell_px: tuple[int, int], title: str, stamp: str, font_path: Path,
                 inset: tuple[int, int, int] | None, inset_scale: int, legend: list[str] | None = None) -> Image.Image:
    """Lay the lane cells out on a grid under a title band, each with its labels and an optional magnified inset window."""
    width, height = cell_px
    label_px, strip_px, title_px = 58, 30, 52
    rows = -(-(len(cells) + (1 if legend else 0)) // columns)
    canvas = Image.new("RGB", (columns * width, title_px + rows * (label_px + height + strip_px)), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    fonts = {size: ImageFont.truetype(str(font_path), size) for size in (18, 20, 24)}
    draw.text((14, 12), title, fill=(240, 240, 240), font=fonts[24])
    draw.text((canvas.width - 14 - draw.textlength(stamp, font=fonts[24]), 12), stamp, fill=(200, 200, 200), font=fonts[24])
    for index, cell in enumerate(cells):
        x = (index % columns) * width
        y = title_px + (index // columns) * (label_px + height + strip_px)
        source = np.asarray(cell.image)[..., :3]
        panel = Image.fromarray(source).resize((width, height), Image.LANCZOS)
        if inset is not None:
            y0, x0, side = inset
            crop = Image.fromarray(source[y0:y0 + side, x0:x0 + side]).resize((side * inset_scale, side * inset_scale), Image.NEAREST)
            px, py = width - crop.width - 6, height - crop.height - 6
            panel.paste(crop, (px, py))
            outline = ImageDraw.Draw(panel)
            outline.rectangle([px - 1, py - 1, px + crop.width, py + crop.height], outline=(118, 185, 0), width=2)
            sx, sy = width / source.shape[1], height / source.shape[0]
            outline.rectangle([x0 * sx, y0 * sy, (x0 + side) * sx, (y0 + side) * sy], outline=(118, 185, 0), width=1)
        canvas.paste(panel, (x, y + label_px))
        draw.text((x + 10, y + 4), cell.title, fill=cell.accent, font=fonts[24])
        draw.text((x + 10, y + 32), cell.subtitle, fill=(210, 210, 210), font=fonts[18])
        draw.text((x + 10, y + label_px + height + 5), cell.detail, fill=(220, 220, 220), font=fonts[18])
        draw.rectangle([x, y, x + width - 1, y + label_px + height + strip_px - 1], outline=(58, 58, 58), width=1)
    if legend:
        index = len(cells)
        x = (index % columns) * width
        y = title_px + (index // columns) * (label_px + height + strip_px)
        for line_index, line in enumerate(legend):
            draw.text((x + 14, y + 12 + line_index * 28), line, fill=(220, 220, 220), font=fonts[20])
    return canvas


def encode(frame_pattern: Path, out: Path, *, fps: int, crf: int, ffmpeg: Path) -> dict[str, Any]:
    """Encode numbered PNG frames to H.264, decode the file back and return what the decoder reads."""
    temporary = out.with_suffix(".tmp.mp4")
    command = [str(ffmpeg), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_pattern), "-c:v", "libx264", "-preset", "slow",
               "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    encoded = subprocess.run(command, capture_output=True, text=True, check=False)
    if encoded.returncode:
        raise RuntimeError(f"ffmpeg exited {encoded.returncode}: {encoded.stderr[-2000:]}")
    temporary.replace(out)
    probe = subprocess.run([str(ffmpeg.with_name("ffprobe")), "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt", "-of", "json", str(out)],
                           capture_output=True, text=True, check=True)
    return {**json.loads(probe.stdout)["streams"][0], "command": command}
