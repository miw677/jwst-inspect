"""Proof images and videos for the G1-24 fault pack, drawn only from the runs' own captures and episode truth tables: close-up severity strips, healthy/damaged flip videos and paired-episode videos, each with the numbers it shows."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

BANDS = ("minor", "moderate", "severe")


def _crop(image: np.ndarray, centre: list[float], footprint_px: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """A square crop around a projected damage centre, wide enough to show the damage and its surround."""
    half = int(max(float(os.environ.get("G1_24_MEDIA_MIN_CROP_PX", "64")), float(os.environ.get("G1_24_MEDIA_CROP_FOOTPRINTS", "4")) * footprint_px))
    height, width = image.shape[:2]
    u, v = int(round(centre[0])), int(round(centre[1]))
    left, top = max(0, min(width - 2 * half, u - half)), max(0, min(height - 2 * half, v - half))
    return image[top:top + 2 * half, left:left + 2 * half], (left, top, 2 * half, 2 * half)


def pair_images(root: Path, sample: dict[str, Any]) -> dict[str, np.ndarray]:
    """The healthy and damaged RGB buffers and the damage mask of one matched pair."""
    images = {}
    for state in ("healthy", "damaged"):
        sidecar = json.loads((root / f"{sample[state + '_view']}.sidecar.json").read_text(encoding="utf-8"))
        images[state] = np.load(root / sidecar["buffers"]["rgb"]["path"])[..., :3]
    images["mask"] = np.load(root / sample["detectability"]["mask"]).astype(bool)
    return images


def severity_strip(target: str, closeups: list[dict[str, Any]], out_png: Path) -> dict[str, Any]:
    """One image per target: each family's close-up at every band, healthy beside damaged with the mask outlined and the measured label."""
    families = sorted({row["family"] for row in closeups})
    figure, axes = plt.subplots(len(families), 2 * len(BANDS), figsize=(3.0 * 2 * len(BANDS), 3.2 * len(families)), squeeze=False)
    rows = []
    for row_axes, family in zip(axes, families, strict=True):
        for column, band in enumerate(BANDS):
            match = [row for row in closeups if row["family"] == family and row["severity"] == band]
            for offset, state in enumerate(("healthy", "damaged")):
                axis = row_axes[2 * column + offset]
                axis.axis("off")
                if not match:
                    axis.set_title(f"{family} {band}: no run", fontsize=7)
                    continue
                row = match[0]
                images = pair_images(row["root"], row["sample"])
                detection = row["sample"]["detectability"]
                crop, (left, top, size, _) = _crop(images[state], detection["projected_center_px"], detection["projected_footprint_px"])
                axis.imshow(crop)
                if state == "damaged":
                    axis.contour(images["mask"][top:top + size, left:left + size], levels=[0.5], colors=["#76b900"], linewidths=0.8)
                axis.set_title(f"{family.replace('_', ' ')} {band} {state}\n{detection['status']} contrast_px={detection['contrast_pixels']}", fontsize=7)
                if state == "damaged":
                    rows.append({"family": family, "severity": band, "status": detection["status"], "damage_pixels": detection["damage_pixels"], "contrast_pixels": detection["contrast_pixels"],
                                 "footprint_px": detection["projected_footprint_px"], "crop_px": [left, top, size], "run_id": row["run_id"], "pair": row["sample"]["id"]})
    figure.suptitle(f"{target}: G1-12S close-ups at three severity bands (crops of the matched 1920x1080 captures)", fontsize=10)
    figure.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_png, dpi=110)
    plt.close(figure)
    sidecar = {"target": target, "image": out_png.name, "source": "matched close-up captures of the g1_12s_anomaly_variants_v2 runs", "rows": rows}
    out_png.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sidecar


def _frame(figure) -> np.ndarray:
    """The RGB pixels of a drawn figure."""
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()


def encode(frames, out_mp4: Path, fps: float) -> dict[str, Any]:
    """Encode RGB frames to H.264 through ffmpeg with the configured codec, writing through a temporary file; a failed encode raises."""
    codec = os.environ.get("G1_24_MEDIA_CODEC", "h264_nvenc")
    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    temporary = out_mp4.with_name(out_mp4.stem + ".tmp.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    command = [os.environ.get("G1_24_MEDIA_FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-c:v", codec, "-pix_fmt", "yuv420p", "-b:v", os.environ.get("G1_24_MEDIA_BITRATE", "8M"), str(temporary)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    count = 0
    for frame in (first, *frames):
        if frame.shape[:2] != (height, width):
            raise ValueError(f"frame {count} is {frame.shape[:2]}, the video is {(height, width)}")
        process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        count += 1
    process.stdin.close()
    error = process.stderr.read().decode(errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg {codec} failed for {out_mp4.name}: {error[-1500:]}; set G1_24_MEDIA_CODEC to an encoder this host provides")
    temporary.replace(out_mp4)
    return {"video": out_mp4.name, "codec": codec, "fps": fps, "frames": count, "size_px": [width, height], "bytes": out_mp4.stat().st_size}


def flip_video(target: str, closeups: list[dict[str, Any]], out_mp4: Path, fps: float) -> dict[str, Any]:
    """Per target, every close-up pair in band order shown healthy, damaged, then damaged with its mask, captioned with the measured label."""
    hold = int(float(os.environ.get("G1_24_MEDIA_HOLD_S", "1.0")) * fps)
    rows = []

    def frames():
        figure, axis = plt.subplots(figsize=(12.8, 7.2), dpi=100)
        for row in sorted(closeups, key=lambda r: (r["family"], BANDS.index(r["severity"]))):
            images = pair_images(row["root"], row["sample"])
            detection = row["sample"]["detectability"]
            crop_h, (left, top, size, _) = _crop(images["healthy"], detection["projected_center_px"], detection["projected_footprint_px"])
            crop_d = images["damaged"][top:top + size, left:left + size]
            rows.append({"family": row["family"], "severity": row["severity"], "status": detection["status"], "contrast_pixels": detection["contrast_pixels"], "pair": row["sample"]["id"], "run_id": row["run_id"]})
            for state, image, outline in (("healthy", crop_h, False), ("damaged", crop_d, False), ("damaged, mask outlined", crop_d, True)):
                axis.clear()
                axis.imshow(image)
                if outline:
                    axis.contour(images["mask"][top:top + size, left:left + size], levels=[0.5], colors=["#76b900"], linewidths=1.2)
                axis.set_title(f"{target} {row['family'].replace('_', ' ')} {row['severity']}: {state}  (measured {detection['status']}, {detection['contrast_pixels']} contrast px)", fontsize=11)
                axis.axis("off")
                frame = _frame(figure)
                for _ in range(hold):
                    yield frame
        plt.close(figure)

    info = encode(frames(), out_mp4, fps)
    sidecar = {"target": target, **info, "hold_s_per_state": hold / fps, "source": "matched close-up captures of the g1_12s_anomaly_variants_v2 runs", "pairs": rows}
    out_mp4.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sidecar


def attitude_error_rad(state: dict[str, np.ndarray], channel: dict[str, np.ndarray]) -> np.ndarray:
    """Angle between the attitude estimate and the true attitude at each estimate sample; NaN where the estimate is missing."""
    error = np.full(len(channel["t_s"]), np.nan)
    valid = channel["valid"]
    truth = Rotation.from_quat(state["quaternion_xyzw"].astype(float)[valid])
    error[valid] = np.linalg.norm((Rotation.from_quat(channel["quaternion_xyzw"][valid]).inv() * truth).as_rotvec(), axis=1)
    return error


def episode_video(target: str, thrust: dict[str, Any], attitude: dict[str, Any], out_mp4: Path, fps: float, seconds_per_frame: float) -> dict[str, Any]:
    """Per target, a severe thrust fault and a severe attitude-estimate fault played over the horizon: the faulted-minus-healthy trajectory, the thrusters firing, and the attitude-estimate error against its healthy noise band."""
    t_state = thrust["healthy_state"]["t_s"].astype(float)
    drift = np.linalg.norm(thrust["faulted_state"]["relative_m"] - thrust["healthy_state"]["relative_m"], axis=1)
    firing = thrust["faulted_state"]["thrusters_on"].astype(float) - thrust["healthy_state"]["thrusters_on"].astype(float)
    t_att = attitude["faulted_channel"]["t_s"]
    faulted_error, healthy_error = attitude["faulted_error"], attitude["healthy_error"]
    band = float(np.nanquantile(healthy_error, float(os.environ.get("G1_24_MEDIA_NOISE_QUANTILE", "0.99"))))
    horizon = float(t_state[-1])
    times = np.arange(seconds_per_frame, horizon + seconds_per_frame, seconds_per_frame)

    def shade(axis, command):
        axis.axvspan(command["onset_s"], command["onset_s"] + command["duration_s"], color="#76b900", alpha=0.12)

    def frames():
        figure, axes = plt.subplots(3, 1, figsize=(12.8, 7.2), dpi=100, sharex=True)
        for axis in axes:
            axis.set_xlim(0, horizon)
        shade(axes[0], thrust["command"])
        shade(axes[1], thrust["command"])
        shade(axes[2], attitude["command"])
        (drift_line,) = axes[0].plot([], [], color="#3f6300")
        axes[0].set_ylim(0, max(float(np.nanmax(drift)) * 1.1, 1e-6))
        axes[0].set_ylabel("|faulted - healthy| m")
        axes[0].set_title(f"{target} thrust fault: {thrust['command']['thruster']} x{thrust['command']['thrust_scale']:.2f} (severe), relative position drift", fontsize=10)
        (fire_line,) = axes[1].plot([], [], color="#3f6300", drawstyle="steps-post")
        axes[1].set_ylim(float(np.min(firing)) - 0.5, float(np.max(firing)) + 0.5)
        axes[1].set_ylabel("nozzles on, faulted - healthy")
        (healthy_line,) = axes[2].plot([], [], color="#9a9a9a", linewidth=0.8, label="healthy estimate error")
        (faulted_line,) = axes[2].plot([], [], color="#3f6300", linewidth=0.8, label=f"faulted estimate error ({attitude['command']['mode']})")
        axes[2].axhline(band, color="#3a3a3a", linestyle=":", label="healthy 99% noise")
        axes[2].set_yscale("log")
        axes[2].set_ylim(max(float(np.nanmin(healthy_error)) * 0.5, 1e-7), float(np.nanmax(np.r_[faulted_error, healthy_error])) * 2)
        axes[2].set_ylabel("estimate error rad")
        axes[2].set_title(f"{target} attitude-estimate fault, separate episode {attitude['unit_id']}: {attitude['command']['mode']} {attitude['command']['bias_rad']:.2e} rad (severe)", fontsize=10)
        axes[2].set_xlabel("seconds from episode start (shaded: each episode's own fault window)")
        axes[2].legend(fontsize=7, loc="upper left")
        for now in times:
            s, a = t_state <= now, t_att <= now
            drift_line.set_data(t_state[s], drift[s])
            fire_line.set_data(t_state[s], firing[s])
            healthy_line.set_data(t_att[a], healthy_error[a])
            faulted_line.set_data(t_att[a], faulted_error[a])
            figure.suptitle(f"t = {now:6.0f} s", fontsize=9)
            yield _frame(figure)
        plt.close(figure)

    info = encode(frames(), out_mp4, fps)
    sidecar = {"target": target, **info, "seconds_per_frame": seconds_per_frame, "horizon_s": horizon,
               "thrust": {"unit": thrust["unit_id"], "command": thrust["command_path"], "max_drift_m": float(np.nanmax(drift)), "thrust_scale": thrust["command"]["thrust_scale"]},
               "attitude": {"unit": attitude["unit_id"], "command": attitude["command_path"], "mode": attitude["command"]["mode"], "bias_rad": attitude["command"]["bias_rad"],
                            "healthy_noise_band_rad": band, "max_faulted_error_rad": float(np.nanmax(faulted_error)) if np.isfinite(faulted_error).any() else None},
               "source": "g1_24_fault_episodes_v1 truth tables in the pack; attitude estimates drawn with the G1-23 noise model and the pack's episode noise seeds"}
    out_mp4.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sidecar
