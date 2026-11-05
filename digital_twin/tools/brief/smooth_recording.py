#!/usr/bin/env python3
"""Turn a live screen recording into a smooth constant-rate video: the capture repeats each rendered frame several times, so repeats collapse into the rendered frames at their first appearance, and every output frame between two rendered frames is synthesized by motion-compensated interpolation from RAFT optical flow on the GPU, then encoded with NVENC and reviewed for freezes and cadence.

Nothing is invented between frames beyond the motion the two rendered neighbours show; the sidecar records how many output frames are rendered frames and how many are interpolated, the rendered rate, every gap and the review.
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

import numpy as np
import torch
import torch.nn.functional as F


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def probe(path: Path) -> dict:
    stream = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate,nb_frames", "-show_entries", "format=duration", "-of", "json", str(path)],
                                       capture_output=True, text=True, check=True).stdout)
    s = stream["streams"][0]
    num, den = (int(v) for v in s["avg_frame_rate"].split("/"))
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": num / den, "duration_s": float(stream["format"]["duration"])}


def frames(path: Path, info: dict, start_s: float, end_s: float | None, crop: list[int] | None):
    """Capture frames as uint8 HxWx3 arrays, decoded on the GPU, with their capture times from the trim start."""
    vf = [f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}"] if crop else []
    command = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{start_s:.3f}", *(["-to", f"{end_s:.3f}"] if end_s else []), "-i", str(path), *(["-vf", ",".join(vf)] if vf else []), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    width, height = (crop[2], crop[3]) if crop else (info["width"], info["height"])
    size = width * height * 3
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=size * 4)
    index = 0
    while True:
        raw = proc.stdout.read(size)
        if len(raw) < size:
            break
        yield index / info["fps"], np.frombuffer(raw, np.uint8).reshape(height, width, 3)
        index += 1
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg decode of {path} exited {proc.returncode}")


def changed_fraction(a: torch.Tensor, b: torch.Tensor, level: int) -> float:
    """Share of pixels whose grey level differs by more than level between two uint8 frames on the device."""
    grey = lambda x: (x[..., 0].float() * 0.299 + x[..., 1].float() * 0.587 + x[..., 2].float() * 0.114)  # noqa: E731
    return float(((grey(a) - grey(b)).abs() > level).float().mean())


class Flow:
    """RAFT large from torchvision on the device, at a set fraction of the frame size, flows returned at full size in pixels."""

    def __init__(self, device: torch.device, scale: float, iterations: int):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        self.weights = Raft_Large_Weights.C_T_SKHT_V2
        cache = Path(torch.hub.get_dir()) / "checkpoints" / Path(self.weights.url).name
        print(f"[SMOOTH flow] RAFT weights {'cache hit' if cache.is_file() else 'cache miss, downloading'} url={self.weights.url} path={cache}", flush=True)
        self.model = raft_large(weights=self.weights, progress=False).to(device).eval()
        self.transform = self.weights.transforms()
        self.device, self.scale, self.iterations = device, scale, iterations
        self.weights_path = cache

    @torch.inference_mode()
    def pair(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Flow from a to b and from b to a for float frames 1x3xHxW in 0..1."""
        h, w = a.shape[-2:]
        sh, sw = max(8, int(round(h * self.scale / 8)) * 8), max(8, int(round(w * self.scale / 8)) * 8)
        small = F.interpolate(torch.cat([a, b]), size=(sh, sw), mode="bilinear", align_corners=False)
        x, y = self.transform(torch.cat([small[:1], small[1:]]), torch.cat([small[1:], small[:1]]))
        flow = self.model(x, y, num_flow_updates=self.iterations)[-1]
        flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
        flow[:, 0] *= w / sw
        flow[:, 1] *= h / sh
        return flow[:1], flow[1:]


def warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp: sample image at each pixel plus its flow."""
    _, _, h, w = image.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype), torch.arange(w, device=image.device, dtype=image.dtype), indexing="ij")
    grid = torch.stack(((xs + flow[0, 0]) / (w - 1) * 2 - 1, (ys + flow[0, 1]) / (h - 1) * 2 - 1), dim=-1)[None]
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


def interpolate(a: torch.Tensor, b: torch.Tensor, f01: torch.Tensor, f10: torch.Tensor, t: float, sharpness: float) -> torch.Tensor:
    """The frame a fraction t of the way from a to b: both neighbours warped to t along the flow and blended by time and by forward-backward consistency, so a pixel one side cannot see comes from the other."""
    ft0 = -(1 - t) * t * f01 + t * t * f10
    ft1 = (1 - t) * (1 - t) * f01 - t * (1 - t) * f10
    # consistency at each end: a flow that does not return to where it started marks an occluded or unreliable pixel
    e0 = (f01 + warp(f10, f01)).norm(dim=1, keepdim=True)
    e1 = (f10 + warp(f01, f10)).norm(dim=1, keepdim=True)
    v0 = torch.exp(-sharpness * warp(e0, ft0))
    v1 = torch.exp(-sharpness * warp(e1, ft1))
    w0, w1 = (1 - t) * v0, t * v1
    return (w0 * warp(a, ft0) + w1 * warp(b, ft1)) / (w0 + w1).clamp_min(1e-6)


def affine_field(matrix: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Displacement 1x2xHxW in pixels that a backward warp samples to apply the 3x3 affine map, for each pixel x the point matrix x minus x."""
    ys, xs = torch.meshgrid(torch.arange(h, device=matrix.device, dtype=matrix.dtype), torch.arange(w, device=matrix.device, dtype=matrix.dtype), indexing="ij")
    return torch.stack((matrix[0, 0] * xs + matrix[0, 1] * ys + matrix[0, 2] - xs, matrix[1, 0] * xs + matrix[1, 1] * ys + matrix[1, 2] - ys))[None]


def fit_camera_move(a: torch.Tensor, b: torch.Tensor, f01: torch.Tensor, f10: torch.Tensor, edge_level: float, tolerance: float, min_points: int, moving_px: float) -> dict | None:
    """One affine map from a to b fitted to the flow at moving edge pixels whose forward and backward flows agree, refitted without outliers, with the share of the change between the frames it leaves unexplained."""
    h, w = a.shape[-2:]
    g = a.mean(dim=1, keepdim=True)
    edges = (((g[..., 1:, 1:] - g[..., :-1, 1:]).abs() + (g[..., 1:, 1:] - g[..., 1:, :-1]).abs()) > edge_level)[0, 0]
    agree = (f01 + warp(f10, f01)).norm(dim=1)[0, 1:, 1:] < tolerance
    # static widgets drawn over the view agree perfectly and would pull the fit to no move at all
    use = edges & agree & (f01.norm(dim=1)[0, 1:, 1:] >= moving_px)
    if int(use.sum()) < min_points:
        return None
    ys, xs = torch.meshgrid(torch.arange(1, h, device=a.device, dtype=torch.float32), torch.arange(1, w, device=a.device, dtype=torch.float32), indexing="ij")
    x, y = xs[use], ys[use]
    source = torch.stack((x, y, torch.ones_like(x)), dim=1)
    target = torch.stack((x + f01[0, 0, 1:, 1:][use], y + f01[0, 1, 1:, 1:][use]), dim=1)
    for _ in range(2):
        solution = torch.linalg.lstsq(source, target).solution
        inlier = (source @ solution - target).norm(dim=1) < tolerance
        if int(inlier.sum()) < min_points:
            return None
        source, target = source[inlier], target[inlier]
    matrix = torch.eye(3, device=a.device)
    matrix[:2] = torch.linalg.lstsq(source, target).solution.T
    # the residual compares the moving layers only, pooled so that thin lines a pixel off still count as explained
    layer = changed_layer(a, b)
    pool = knob("SMOOTH_SNAP_POOL", 8)
    grey = lambda x: F.avg_pool2d(x.mean(dim=1, keepdim=True), pool)  # noqa: E731
    moved = grey(warp(a * layer, affine_field(torch.linalg.inv(matrix), h, w)))
    residual = float((moved - grey(b * layer)).abs().mean() / (grey(a * layer) - grey(b * layer)).abs().mean().clamp_min(1e-6))
    return {"matrix": matrix.cpu(), "residual": residual, "points": int(source.shape[0]), "shift_px": float(matrix[:2, 2].norm()), "moving_share": float(layer.mean())}


def changed_layer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mask 1x1xHxW of the pixels that differ between two frames, widened a little, the layer a snap moves; everything else is the same in both and holds still."""
    level, widen = knob("SMOOTH_SNAP_CHANGE_LEVEL", 0.06), knob("SMOOTH_SNAP_WIDEN_PX", 5)
    differ = ((a - b).abs().amax(dim=1, keepdim=True) > level).float()
    return F.max_pool2d(differ, 2 * widen + 1, stride=1, padding=widen)


def bridge(a: torch.Tensor, b: torch.Tensor, matrix: torch.Tensor, t: float) -> torch.Tensor:
    """The frame a fraction t of a snap from a to b: the layer that changed slides along the fitted move from both ends and blends by time over the part both frames share."""
    h, w = a.shape[-2:]
    eye = torch.eye(3, device=a.device)
    move = matrix.to(a.device)
    back = torch.linalg.inv(eye + t * (move - eye))
    layer = changed_layer(a, b)
    return a * (1 - layer) + (1 - t) * warp(a * layer, affine_field(back, h, w)) + t * warp(b * layer, affine_field(move @ back, h, w))


def review(video: Path, fps: float) -> dict:
    """Freezes and cadence of the output: a smooth recording holds no frame for the freeze window while the source moved."""
    freeze_s, noise_db = knob("SMOOTH_FREEZE_S", 1.0), knob("SMOOTH_FREEZE_NOISE_DB", -60.0)
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-hwaccel", "cuda", "-i", str(video), "-vf", f"freezedetect=n={noise_db}dB:d={freeze_s}", "-an", "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    freezes = [float(line.split("freeze_start: ")[1].split()[0]) for line in log.splitlines() if "freeze_start: " in line]
    info = probe(video)
    count = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", str(video)], capture_output=True, text=True, check=True).stdout.strip())
    expected = round(info["duration_s"] * fps)
    return {"freeze_window_s": freeze_s, "freeze_starts_s": freezes, "frames": count, "expected_frames": expected, "cadence_ok": abs(count - expected) <= 1, "fps": info["fps"], "duration_s": info["duration_s"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0, help="trim start in recording seconds")
    parser.add_argument("--end", type=float, help="trim end in recording seconds")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--motion", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), help="the moving picture (the viewport), interpolated along its flow; everything outside it takes the nearest rendered frame, so panel text never blends")
    parser.add_argument("--hold", type=int, nargs=4, action="append", default=[], metavar=("X", "Y", "WIDTH", "HEIGHT"), help="a region inside the motion region held at the nearest rendered frame, such as a text overlay; repeat for several")
    parser.add_argument("--speed", type=float, default=1.0, help="recording seconds per film second, constant over the whole film so motion keeps one pace")
    parser.add_argument("--equalize-motion", action="store_true", help="give each rendered step film time in proportion to how far the picture moves, against the motion averaged over its neighbourhood, so visible motion keeps one pace whether the camera steps per rendered frame or the scene per simulation tick; where motion is near the noise the recording's own timing is kept")
    parser.add_argument("--bridge-snaps", action="store_true", help="with --equalize-motion, a cut that one affine camera move explains, such as the camera re-aiming at once, is bridged by that move over film time in proportion to its size instead of switching; a cut the move leaves unexplained, such as a view switch, stays a cut")
    parser.add_argument("--per-render", action="store_true", help="give every rendered frame one film frame, for a picture whose camera advances a fixed step per rendered frame; the film's pace is then the renderer's")
    parser.add_argument("--clock", type=Path, help="read_clock.py's record of the simulation clock the recording shows: each clock tick becomes a keyframe, the last rendered frame of that state, spaced by simulation time so the scene moves at one pace between ticks")
    args = parser.parse_args()
    if args.bridge_snaps and (not args.equalize_motion or args.clock):
        raise SystemExit("--bridge-snaps measures camera moves in the equalize pass over every rendered frame; give --equalize-motion with it and no --clock")
    fps = knob("SMOOTH_FPS", 30.0)
    level, duplicate = knob("SMOOTH_PIXEL_LEVEL", 24), knob("SMOOTH_DUPLICATE_FRACTION", 0.0005)
    window = knob("SMOOTH_TIME_WINDOW", 5)
    cut_ratio, cut_floor, cut_window, cut_scale = knob("SMOOTH_CUT_RATIO", 4.0), knob("SMOOTH_CUT_FLOOR", 2.0), knob("SMOOTH_CUT_WINDOW", 9), knob("SMOOTH_CUT_SCALE", 4)
    scale, iterations, sharpness = knob("SMOOTH_FLOW_SCALE", 0.5), knob("SMOOTH_FLOW_ITERATIONS", 12), knob("SMOOTH_CONSISTENCY_SHARPNESS", 0.5)
    codec, quality, preset = knob("SMOOTH_CODEC", "h264_nvenc"), knob("SMOOTH_CQ", 18), knob("SMOOTH_PRESET", "p6")
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in this process; run inside a GPU allocation")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    info = probe(args.recording)
    print(f"[SMOOTH start] recording={args.recording} {info['width']}x{info['height']} capture_fps={info['fps']:.3f} trim={args.start}..{args.end} crop={args.crop} out_fps={fps} device={props.name} vram_gib={props.total_memory / 2**30:.1f} torch={torch.__version__}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # pass 1: rendered frames and their first-appearance times; the frames themselves are re-read in pass 2 so memory holds two at a time
    times, last, total, change, last_small, smalls = [], None, 0, [], None, []
    motion, last_region, moves = [], None, {}
    meter = Flow(device, scale, iterations) if args.equalize_motion else None
    edge_level, motion_percentile = knob("SMOOTH_EDGE_LEVEL", 0.04), knob("SMOOTH_MOTION_PERCENTILE", 75.0)
    snap_tolerance, snap_points = knob("SMOOTH_SNAP_FIT_PX", 3.0), knob("SMOOTH_SNAP_MIN_POINTS", 500)
    for t, frame in frames(args.recording, info, args.start, args.end, args.crop):
        current = torch.from_numpy(frame.copy()).to(device)
        if last is None or changed_fraction(current, last, level) > duplicate:
            times.append((total, t))
            region = current
            if args.motion:
                mx, my, mw, mh = args.motion
                region = current[my : my + mh, mx : mx + mw]
            small = F.avg_pool2d(region.permute(2, 0, 1)[None].float().mean(dim=1, keepdim=True), cut_scale)
            change.append(0.0 if last_small is None else float((small - last_small).abs().mean()))
            last_small = small
            if args.clock:
                smalls.append(small[0, 0].round().clamp(0, 255).byte().cpu())
            if meter is not None:
                region_f = region.permute(2, 0, 1)[None].float() / 255.0
                if last_region is None:
                    motion.append(0.0)
                else:
                    f01, f10 = meter.pair(last_region, region_f)
                    g = last_region.mean(dim=1, keepdim=True)
                    edges = ((g[..., 1:, 1:] - g[..., :-1, 1:]).abs() + (g[..., 1:, 1:] - g[..., 1:, :-1]).abs()) > edge_level
                    magnitude = f01.norm(dim=1, keepdim=True)[..., 1:, 1:][edges]
                    motion.append(float(torch.quantile(magnitude.float(), motion_percentile / 100.0)) if magnitude.numel() else 0.0)
                    # only a step large enough to be a cut can be a snap, so the camera-move fit runs on those alone
                    if args.bridge_snaps and change[-1] > cut_floor:
                        fit = fit_camera_move(last_region, region_f, f01, f10, edge_level, snap_tolerance, snap_points, knob("SMOOTH_SNAP_MOVING_SHARE", 0.5) * motion[-1])
                        moves[len(times) - 1] = fit
                        print(f"[SMOOTH snap fit] t={t:.3f} change={change[-1]:.2f} flow_p75={motion[-1]:.1f} " + (f"points={fit['points']} shift_px={fit['shift_px']:.1f} residual={fit['residual']:.3f}" if fit else "no fit"), flush=True)
                last_region = region_f
        last, total = current, total + 1
        if total % 1800 == 0:
            print(f"[SMOOTH scan] capture_frames={total} rendered={len(times)} elapsed_s={time.perf_counter() - started:.0f}", flush=True)
    if len(times) < 2:
        raise RuntimeError(f"{args.recording} holds {len(times)} rendered frames in the trim; nothing moves")
    index = np.array([i for i, _ in times])
    raw_t = np.array([t for _, t in times])
    rendered_count = len(times)
    clock_record = None
    if args.clock:
        # the simulation advances in ticks that land at uneven moments while the renderer redraws the same state between them, so each tick's last rendered frame is its keyframe
        rows = json.loads(args.clock.read_text())["rows"]
        cidx = np.array([r["capture_index"] for r in rows]) - int(round(args.start * info["fps"]))
        csim = np.array([r["sim_s"] for r in rows])
        inside = (cidx >= 0) & (cidx <= total)
        cidx, csim = cidx[inside], csim[inside]
        nxt = np.append(cidx[1:], np.iinfo(np.int64).max)
        last_pos = np.searchsorted(index, nxt, side="left") - 1
        first_pos = np.searchsorted(index, cidx, side="left")
        valid = last_pos >= first_pos
        key, ksim, kwall = last_pos[valid], csim[valid], cidx[valid] / info["fps"]
        # simulation time maps to film time through its own pace averaged over windows of recording time, so motion is even within a window and the film keeps the recording's overall pace
        window_s = knob("SMOOTH_CLOCK_WINDOW_S", 60.0)
        bins = np.floor(kwall / window_s)
        knots = [(float(ksim[0]), float(kwall[0]))] + [(float(ksim[bins == b].mean()), float(kwall[bins == b].mean())) for b in np.unique(bins)] + [(float(ksim[-1]), float(kwall[-1]))]
        knots = sorted(set(knots))
        knot_s, knot_w = zip(*[k for i, k in enumerate(knots) if i == 0 or (k[0] > knots[i - 1][0] and k[1] > knots[i - 1][1])], strict=True)
        timeline = np.interp(ksim, knot_s, knot_w)
        change = np.array([0.0] + [float((smalls[key[i]].float() - smalls[key[i - 1]].float()).abs().mean()) for i in range(1, len(key))])
        times = [times[i] for i in key]
        index, raw_t = index[key], timeline
        pace = np.diff(np.array(knot_s)) / np.maximum(np.diff(np.array(knot_w)), 1e-9)
        clock_record = {"clock": str(args.clock), "ticks": int(len(rows)), "keyframes": int(len(key)), "ticks_without_render": int((~valid).sum()), "window_s": window_s, "knots": len(knot_s),
                        "sim_seconds_per_recording_second": {"min": float(pace.min()), "median": float(np.median(pace)), "max": float(pace.max())}}
        print(f"[SMOOTH clock] ticks={len(rows)} keyframes={len(key)} ticks_without_render={int((~valid).sum())} knots={len(knot_s)} sim_pace median={np.median(pace):.1f} min={pace.min():.1f} max={pace.max():.1f} sim s per recording s", flush=True)
    else:
        change = np.array(change)
    # a step changing far faster than its neighbourhood's, such as an overlay redrawn or a view switched, is a cut: the film switches there rather than morphing one picture into the other;
    # the rate is change per second, so a render hitch, whose large change spans a long gap, is motion to interpolate and not a cut
    rate = change / np.maximum(np.concatenate([[1.0], np.diff(raw_t)]), 1e-6)
    local = np.array([np.median(rate[max(1, i - cut_window // 2) : i + cut_window // 2 + 1]) for i in range(len(rate))])
    cuts = (rate > cut_ratio * local) & (change > cut_floor)
    cuts[0] = False
    # a rendered frame that opens a cut and is left again by a step well above its neighbourhood's is unlike either neighbour, a transient render glitch such as an overlay drawn in the wrong style for one frame at a view switch;
    # it is left out, and the step across it is a cut
    transient = np.zeros(len(times), dtype=bool)
    transient[1:-1] = cuts[1:-1] & (rate[2:] > knob("SMOOTH_TRANSIENT_RATIO", 2.5) * local[2:]) & (change[2:] > cut_floor)
    dropped_t = [round(float(t), 3) for t in raw_t[transient]]
    # the step across a dropped frame was never measured as one step, so it has no camera-move fit and stays a cut
    fits = [moves.get(i) if not (i > 0 and transient[i - 1]) else None for i in range(len(times))]
    fits = [f for f, gone in zip(fits, transient, strict=True) if not gone]
    cuts = (cuts | np.concatenate([[False], transient[:-1]]))[~transient]
    index, raw_t = index[~transient], raw_t[~transient]
    recording_t = raw_t.copy()
    residual_max = knob("SMOOTH_SNAP_RESIDUAL", 0.8)
    snaps = np.array([bool(c and f is not None and f["residual"] <= residual_max) for c, f in zip(cuts, fits, strict=True)])
    cuts = cuts & ~snaps
    motion_record = None
    if args.equalize_motion:
        # a dropped frame's motion joins the step after it, which now spans both
        m = np.array(motion)
        for i in np.flatnonzero(transient):
            if i + 1 < len(m):
                m[i + 1] += m[i]
        m = m[~transient]
        wall = np.concatenate([[0.0], np.diff(raw_t)])
        nominal = float(np.median(wall[1:]))
        half, reference = knob("SMOOTH_MOTION_WINDOW", 15), knob("SMOOTH_MOTION_REF_PX", 1.0)
        steady = ~(cuts | snaps)
        steady[0] = False
        local = np.array([m[max(1, i - half) : i + half + 1][steady[max(1, i - half) : i + half + 1]].mean() if steady[max(1, i - half) : i + half + 1].any() else 0.0 for i in range(len(m))])
        wall_mean = np.array([wall[max(1, i - half) : i + half + 1].mean() for i in range(len(m))])
        # trust in the measured motion grows with its size above the flow noise; below it the recording's own timing stands
        trust = np.clip(local / reference, 0.0, 1.0)
        share = trust * (m / np.maximum(local, 1e-6)) + (1.0 - trust) * (wall / np.maximum(wall_mean, 1e-6))
        step = wall_mean * share
        step[cuts] = nominal
        # a snap plays as a camera move no faster than the set pixels per nominal step
        step[snaps] = nominal * np.clip(m[snaps] / knob("SMOOTH_SNAP_PX_PER_STEP", 6.0), 1.0, knob("SMOOTH_SNAP_MAX_STEPS", 20.0))
        step[0] = 0.0
        raw_t = raw_t[0] + np.cumsum(step)
        motion_record = {"window_steps": half, "reference_px": reference, "nominal_step_s": nominal, "trust_median": float(np.median(trust)), "motion_median_px": float(np.median(m[1:])),
                         "step_share_p05_p50_p95": [float(v) for v in np.percentile(share[1:], [5, 50, 95])]}
        print(f"[SMOOTH equalize] steps={len(m) - 1} motion_median_px={np.median(m[1:]):.2f} trust_median={np.median(trust):.2f} share p05/p50/p95={np.percentile(share[1:], 5):.2f}/{np.median(share[1:]):.2f}/{np.percentile(share[1:], 95):.2f}", flush=True)
    if args.per_render:
        # each rendered frame sits one film frame after the last, in recording seconds at the film's speed, so every output frame is a rendered frame
        raw_t = raw_t[0] + np.arange(len(raw_t)) * args.speed / fps
    # the capture samples the display at its own rate, so a first appearance lands up to one capture frame late; a short centred mean removes that quantization
    pad = window // 2
    smooth_t = np.convolve(np.pad(raw_t, pad, mode="edge"), np.ones(window) / window, mode="valid") if window > 1 else raw_t.copy()
    smooth_t = np.maximum.accumulate(smooth_t + np.arange(len(smooth_t)) * 1e-6)
    gaps = np.diff(raw_t)
    rendered_fps = (len(raw_t) - 1) / (raw_t[-1] - raw_t[0])
    hitches = int((gaps > knob("SMOOTH_HITCH_FACTOR", 3.0) * np.median(gaps)).sum())
    print(f"[SMOOTH scan done] capture_frames={total} rendered={rendered_count} keyframes={len(times)} transient_dropped={len(dropped_t)} kept={len(raw_t)} duplicate_share={1 - rendered_count / total:.3f} rendered_fps={rendered_fps:.2f} gap_median_s={np.median(gaps):.3f} gap_p95_s={np.percentile(gaps, 95):.3f} gap_max_s={gaps.max():.3f}", flush=True)
    print(f"[SMOOTH cuts] {int(cuts.sum())} of {len(raw_t) - 1} rendered steps are cuts (change per second over {cut_ratio} times the local median and change over {cut_floor} grey levels); transient frames dropped={len(dropped_t)} at {dropped_t[:20]}; render hitches interpolated across={hitches} change_median={np.median(change[1:]):.3f} speed={args.speed}", flush=True)
    if args.bridge_snaps:
        print(f"[SMOOTH snaps] {int(snaps.sum())} cuts bridged as camera moves (fitted move leaves at most {residual_max} of the change) at recording s {[round(float(t), 1) for t in recording_t[snaps]]}; "
              f"{int(cuts.sum())} stay cuts at {[round(float(t), 1) for t in recording_t[cuts]]}", flush=True)

    flow = Flow(device, scale, iterations)
    width, height = (args.crop[2], args.crop[3]) if args.crop else (info["width"], info["height"])
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-", "-c:v", codec, "-preset", preset, "-cq", str(quality), "-profile:v", "high",
                                "-maxrate", knob("SMOOTH_MAXRATE", "24M"), "-bufsize", knob("SMOOTH_BUFSIZE", "48M"), "-g", str(knob("SMOOTH_GOP_FRAMES", 60)), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)],
                               stdin=subprocess.PIPE)
    out_times = np.arange(smooth_t[0], smooth_t[-1], args.speed / fps)
    keep = {int(i): k for k, i in enumerate(index)}
    cursor, written, exact, flow_s = 0, 0, 0, 0.0
    previous = None
    for capture_index, (_, frame) in enumerate(frames(args.recording, info, args.start, args.end, args.crop)):
        if capture_index not in keep:
            continue
        k = keep[capture_index]
        current = torch.from_numpy(frame.copy()).to(device).permute(2, 0, 1)[None].float() / 255.0
        if previous is not None:
            # every output time in this span comes from the rendered frame before it and this one
            t0, t1 = smooth_t[k - 1], smooth_t[k]
            flows = None
            while cursor < len(out_times) and out_times[cursor] < t1:
                fraction = float((out_times[cursor] - t0) / (t1 - t0))
                if fraction <= 1e-3 or (cuts[k] and fraction < 0.5):
                    image = previous
                    exact += 1
                elif cuts[k] or fraction >= 1 - 1e-3:
                    image = current
                    exact += 1
                else:
                    if args.motion:
                        mx, my, mw, mh = args.motion
                        a, b = previous[..., my : my + mh, mx : mx + mw], current[..., my : my + mh, mx : mx + mw]
                    else:
                        a, b = previous, current
                    if snaps[k]:
                        moving = bridge(a, b, fits[k]["matrix"], fraction)
                    else:
                        if flows is None:
                            began = time.perf_counter()
                            flows = flow.pair(a, b)
                            flow_s += time.perf_counter() - began
                        moving = interpolate(a, b, flows[0], flows[1], fraction, sharpness)
                    if args.motion:
                        nearest = previous if fraction < 0.5 else current
                        image = nearest.clone()
                        image[..., my : my + mh, mx : mx + mw] = moving
                        for hx, hy, hw, hh in args.hold:
                            image[..., hy : hy + hh, hx : hx + hw] = nearest[..., hy : hy + hh, hx : hx + hw]
                    else:
                        image = moving
                encoder.stdin.write((image[0].clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                written, cursor = written + 1, cursor + 1
            if k % 300 == 0:
                print(f"[SMOOTH render] rendered_frame={k}/{len(times)} written={written}/{len(out_times)} interpolated={written - exact} flow_s={flow_s:.0f} elapsed_s={time.perf_counter() - started:.0f}", flush=True)
        previous = current
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"encoder exited {encoder.returncode}")
    result = review(args.out, fps)
    sidecar = {
        "schema": "brief-smooth-recording-v1", "utc": datetime.now(UTC).isoformat(timespec="seconds"), "source": {"path": str(args.recording), "sha256": sha256(args.recording), **info},
        "trim_s": [args.start, args.end], "crop": args.crop, "capture_frames": total, "rendered_frames": rendered_count, "rendered_frames_kept": int(len(raw_t)), "clock": clock_record, "rendered_fps": rendered_fps,
        "gaps_s": {"median": float(np.median(gaps)), "p95": float(np.percentile(gaps, 95)), "max": float(gaps.max()), "over_0_5": int((gaps > 0.5).sum())},
        "output": {"path": str(args.out), "sha256": sha256(args.out), "frames_written": written, "rendered_frames_used_exactly": exact, "interpolated_frames": written - exact, "fps": fps, "codec": codec, "cq": quality, "maxrate": knob("SMOOTH_MAXRATE", "24M"), "gop_frames": knob("SMOOTH_GOP_FRAMES", 60)},
        "method": {"flow": "torchvision raft_large", "weights": flow.weights.name, "weights_url": flow.weights.url, "weights_sha256": sha256(flow.weights_path), "flow_scale": scale, "flow_iterations": iterations,
                   "interpolation": "bidirectional backward warp at t with forward-backward consistency weights", "consistency_sharpness": sharpness, "time_smoothing_window": window,
                   "duplicate_rule": {"pixel_level": level, "changed_fraction": duplicate},
                   "motion_region": args.motion, "hold_regions": args.hold, "outside_motion": "nearest rendered frame" if args.motion else None,
                   "speed": args.speed, "timebase": "clock" if args.clock else ("rendered frame" if args.per_render else ("equalized motion" if args.equalize_motion else "capture")), "equalize": motion_record, "cut_rule": {"measure": "change per second against the local median", "ratio": cut_ratio, "floor": cut_floor, "window": cut_window, "scale": cut_scale}, "cuts": int(cuts.sum()), "hitches": hitches, "transient_dropped_s": dropped_t, "cut_times_s": [round(float(smooth_t[i]), 3) for i in np.flatnonzero(cuts)],
                   "cut_recording_s": [round(float(recording_t[i]), 3) for i in np.flatnonzero(cuts)],
                   "snaps": {"rule": "a cut whose affine camera-move fit, over edge pixels with agreeing forward and backward flow and refitted without outliers, leaves at most the residual share of the grey change", "fit_px": snap_tolerance, "min_points": snap_points,
                             "residual_max": residual_max, "px_per_step": knob("SMOOTH_SNAP_PX_PER_STEP", 6.0), "max_steps": knob("SMOOTH_SNAP_MAX_STEPS", 20.0), "pool": knob("SMOOTH_SNAP_POOL", 8), "change_level": knob("SMOOTH_SNAP_CHANGE_LEVEL", 0.06), "widen_px": knob("SMOOTH_SNAP_WIDEN_PX", 5), "moving_share": knob("SMOOTH_SNAP_MOVING_SHARE", 0.5), "bridged": int(snaps.sum()),
                             "fits": [{"recording_s": round(float(recording_t[i]), 3), "bridged": bool(snaps[i]), "shift_px": round(fits[i]["shift_px"], 2), "residual": round(fits[i]["residual"], 4), "points": fits[i]["points"]} for i in range(len(fits)) if fits[i] is not None]} if args.bridge_snaps else None},
        "device": {"name": props.name, "total_vram_gib": props.total_memory / 2**30, "peak_vram_gib": torch.cuda.max_memory_allocated(device) / 2**30, "torch": torch.__version__},
        "review": result, "elapsed_s": time.perf_counter() - started, "flow_s": flow_s,
    }
    sidecar_path = args.out.with_suffix(".sidecar.json")
    tmp = sidecar_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sidecar, indent=2))
    tmp.replace(sidecar_path)
    print(f"[SMOOTH done] out={args.out} frames={written} interpolated={written - exact} rendered_fps={rendered_fps:.2f} freezes={len(result['freeze_starts_s'])} cadence_ok={result['cadence_ok']} peak_vram_gib={sidecar['device']['peak_vram_gib']:.1f} elapsed_s={sidecar['elapsed_s']:.0f} sidecar={sidecar_path}", flush=True)
    return 0 if result["cadence_ok"] and not result["freeze_starts_s"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
