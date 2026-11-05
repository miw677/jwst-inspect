"""Silhouette match of a mesh against reference alpha masks on the GPU: frame extraction from a video with ffmpeg, a CuPy triangle rasteriser for pinhole cameras, and a per-frame camera fit that maximises silhouette intersection over union."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import cupy as cp  # GPU arrays and the raster kernel
import numpy as np  # host-side camera algebra
from PIL import Image  # PNG frames on disk
from scipy.optimize import minimize  # Nelder-Mead refinement of the camera fit

# one launch rasterises every view of a batch: blockIdx.y selects the view, whose projected vertices and mask are contiguous slices
_RASTER = cp.RawKernel(r"""
extern "C" __global__ void raster(const float* sx_all, const float* sy_all, const unsigned char* valid_all,
                                  const int* faces, const int nfaces, const int nverts, const int w, const int h,
                                  unsigned char* mask_all) {
  int f = blockDim.x * blockIdx.x + threadIdx.x;
  if (f >= nfaces) return;
  long long view = blockIdx.y;
  const float* sx = sx_all + view * nverts;
  const float* sy = sy_all + view * nverts;
  const unsigned char* valid = valid_all + view * nverts;
  unsigned char* mask = mask_all + view * (long long)w * h;
  int a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
  if (!valid[a] || !valid[b] || !valid[c]) return;
  float x0 = sx[a], y0 = sy[a], x1 = sx[b], y1 = sy[b], x2 = sx[c], y2 = sy[c];
  int minx = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
  int maxx = min(w - 1, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
  int miny = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
  int maxy = min(h - 1, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
  if (minx > maxx || miny > maxy) return;
  for (int y = miny; y <= maxy; ++y) {
    for (int x = minx; x <= maxx; ++x) {
      float px = x + 0.5f, py = y + 0.5f;
      float e0 = (x1 - x0) * (py - y0) - (px - x0) * (y1 - y0);
      float e1 = (x2 - x1) * (py - y1) - (px - x1) * (y2 - y1);
      float e2 = (x0 - x2) * (py - y2) - (px - x2) * (y0 - y2);
      if ((e0 >= 0.f && e1 >= 0.f && e2 >= 0.f) || (e0 <= 0.f && e1 <= 0.f && e2 <= 0.f)) mask[y * w + x] = 1;
    }
  }
}
""", "raster")

_RASTER_IDS = cp.RawKernel(r"""
extern "C" __global__ void raster_ids(const float* sx, const float* sy, const float* iz, const unsigned char* valid,
                                      const int* faces, const int nfaces, const int w, const int h,
                                      unsigned long long* zbuf) {
  int f = blockDim.x * blockIdx.x + threadIdx.x;
  if (f >= nfaces) return;
  int a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
  if (!valid[a] || !valid[b] || !valid[c]) return;
  float x0 = sx[a], y0 = sy[a], x1 = sx[b], y1 = sy[b], x2 = sx[c], y2 = sy[c];
  float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
  if (fabsf(area) < 1e-12f) return;
  int minx = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
  int maxx = min(w - 1, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
  int miny = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
  int maxy = min(h - 1, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
  for (int y = miny; y <= maxy; ++y) {
    for (int x = minx; x <= maxx; ++x) {
      float px = x + 0.5f, py = y + 0.5f;
      float l0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area;
      float l1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area;
      float l2 = 1.f - l0 - l1;
      if (l0 < 0.f || l1 < 0.f || l2 < 0.f) continue;
      float inv = l0 * iz[a] + l1 * iz[b] + l2 * iz[c];
      if (inv <= 0.f) continue;
      float depth = 1.f / inv;
      unsigned long long key = ((unsigned long long)__float_as_uint(depth) << 32) | (unsigned int)f;
      atomicMin(&zbuf[y * w + x], key);
    }
  }
}
""", "raster_ids")


def probe_video(path: Path) -> dict[str, Any]:
    """Duration, frame rate, frame count and size of the first video stream, read with ffprobe."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets,pix_fmt,codec_name:format=duration", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    doc = json.loads(out.stdout)
    stream = doc["streams"][0]
    num, den = (int(v) for v in stream["r_frame_rate"].split("/"))
    return {"width": int(stream["width"]), "height": int(stream["height"]), "fps": num / den, "frames": int(stream["nb_read_packets"]), "duration_s": float(doc["format"]["duration"]), "pix_fmt": stream["pix_fmt"], "codec": stream["codec_name"]}


def extract_frames(video: Path, out_dir: Path, *, frame_indices: list[int], fps: float, width: int, height: int) -> list[dict[str, Any]]:
    """Write the alpha mask and the colour of each named frame at the fit resolution and at full resolution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in frame_indices:
        t = (index + 0.5) / fps
        alpha = out_dir / f"frame_{index:05d}_alpha.png"
        colour = out_dir / f"frame_{index:05d}_rgb.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.6f}", "-i", str(video), "-frames:v", "1", "-vf", f"alphaextract,scale={width}:{height}:flags=area", str(alpha)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.6f}", "-i", str(video), "-frames:v", "1", "-vf", "format=rgb24", str(colour)], check=True)
        rows.append({"frame": index, "time_s": t, "alpha": str(alpha), "rgb": str(colour)})
    return rows


class Rasteriser:
    """A mesh resident on the GPU, rendered to binary silhouettes through pinhole cameras matching the capture convention (horizontal aperture, square pixels)."""

    def __init__(self, points: np.ndarray, faces: np.ndarray, *, width: int, height: int, focal_mm: float, aperture_mm: float, block: int, batch: int) -> None:
        self.p = cp.asarray(points, dtype=cp.float64)
        self.nv = int(len(points))
        self.f = cp.asarray(faces, dtype=cp.int32).ravel()
        self.nf = int(len(faces))
        self.w, self.h = int(width), int(height)
        self.focal, self.ap_w = float(focal_mm), float(aperture_mm)
        self.ap_h = self.ap_w * self.h / self.w
        self.block = int(block)
        self.batch = max(1, int(batch))
        self.renders = 0
        self.launches = 0
        self._xs = cp.arange(self.w, dtype=cp.int64)[None, None, :]
        self._ys = cp.arange(self.h, dtype=cp.int64)[None, :, None]

    def _launch(self, cameras: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> cp.ndarray:
        """Silhouettes of at most one batch of cameras, rasterised in a single kernel launch, as an (n, h, w) array."""
        bases = []
        for position, look_at, up in cameras:
            fwd = np.asarray(look_at, dtype=float) - np.asarray(position, dtype=float)
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, up)
            right /= np.linalg.norm(right)
            bases.append((np.asarray(position, dtype=float), right, np.cross(right, fwd), fwd))
        pos, right, true_up, fwd = (cp.asarray(np.stack(column)) for column in zip(*bases, strict=True))
        d = [self.p[None, :, k] - pos[:, k:k + 1] for k in range(3)]
        xc = d[0] * right[:, 0:1] + d[1] * right[:, 1:2] + d[2] * right[:, 2:3]
        yc = d[0] * true_up[:, 0:1] + d[1] * true_up[:, 1:2] + d[2] * true_up[:, 2:3]
        zc = d[0] * fwd[:, 0:1] + d[1] * fwd[:, 1:2] + d[2] * fwd[:, 2:3]
        del d
        valid = (zc > 1e-6).astype(cp.uint8)
        zs = cp.where(zc > 1e-6, zc, 1.0)
        sx = cp.ascontiguousarray((xc / zs * (self.focal / self.ap_w) * self.w + self.w / 2.0).astype(cp.float32))
        sy = cp.ascontiguousarray((self.h / 2.0 - yc / zs * (self.focal / self.ap_h) * self.h).astype(cp.float32))
        n = len(cameras)
        out = cp.zeros(n * self.w * self.h, dtype=cp.uint8)
        grid = ((self.nf + self.block - 1) // self.block, n)
        _RASTER(grid, (self.block,), (sx, sy, cp.ascontiguousarray(valid), self.f, np.int32(self.nf), np.int32(self.nv), np.int32(self.w), np.int32(self.h), out))
        self.renders += n
        self.launches += 1
        return out.reshape(n, self.h, self.w)

    def masks(self, cameras: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> cp.ndarray:
        """Binary silhouettes for many cameras, launched in batches of `batch` views, as an (n, h, w) array."""
        return cp.concatenate([self._launch(cameras[i:i + self.batch]) for i in range(0, len(cameras), self.batch)])

    def mask(self, position: np.ndarray, look_at: np.ndarray, up: np.ndarray) -> cp.ndarray:
        """Binary silhouette of the mesh for one camera, through the same batched path."""
        return self._launch([(position, look_at, up)])[0]

    def ious(self, cameras: list[tuple[np.ndarray, np.ndarray, np.ndarray]], references: cp.ndarray) -> np.ndarray:
        """Intersection over union of each camera's silhouette with its reference: one (h, w) mask for every camera, or an (n, h, w) stack in camera order; one host transfer per batch."""
        out = []
        for i in range(0, len(cameras), self.batch):
            m = self._launch(cameras[i:i + self.batch]).astype(bool)
            ref = (references if references.ndim == 2 else references[i:i + len(m)]).astype(bool)
            inter = cp.count_nonzero(m & ref, axis=(1, 2))
            union = cp.count_nonzero(m | ref, axis=(1, 2))
            out.append(cp.asnumpy(cp.where(union > 0, inter / cp.maximum(union, 1), 0.0)))
        return np.concatenate(out)

    def moments(self, cameras: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel area and centroid of each camera's silhouette, with zeros for an empty silhouette, as the single-mask moments compute them."""
        areas, mean_x, mean_y = [], [], []
        for i in range(0, len(cameras), self.batch):
            m = self._launch(cameras[i:i + self.batch]).astype(cp.int64)
            area = m.sum(axis=(1, 2))
            sx, sy = (m * self._xs).sum(axis=(1, 2)), (m * self._ys).sum(axis=(1, 2))
            safe = cp.maximum(area, 1)
            areas.append(cp.asnumpy(area).astype(float))
            mean_x.append(cp.asnumpy(cp.where(area > 0, sx / safe, 0.0)))
            mean_y.append(cp.asnumpy(cp.where(area > 0, sy / safe, 0.0)))
        return np.concatenate(areas), np.concatenate(mean_x), np.concatenate(mean_y)

    def face_ids(self, position: np.ndarray, look_at: np.ndarray, up: np.ndarray, subset: cp.ndarray | None = None) -> cp.ndarray:
        """Nearest visible face index per pixel (perspective-correct depth test), -1 where no face covers the pixel; a subset of face indices renders only those faces."""
        fwd = look_at - position
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        true_up = np.cross(right, fwd)
        d = self.p - cp.asarray(position)
        xc, yc, zc = d @ cp.asarray(right), d @ cp.asarray(true_up), d @ cp.asarray(fwd)
        valid = (zc > 1e-6).astype(cp.uint8)
        zs = cp.where(zc > 1e-6, zc, 1.0)
        sx = (xc / zs * (self.focal / self.ap_w) * self.w + self.w / 2.0).astype(cp.float32)
        sy = (self.h / 2.0 - yc / zs * (self.focal / self.ap_h) * self.h).astype(cp.float32)
        empty = np.uint64(np.iinfo(np.uint64).max)
        zbuf = cp.full(self.w * self.h, empty, dtype=cp.uint64)
        faces = self.f if subset is None else cp.ascontiguousarray(self.f.reshape(-1, 3)[subset].ravel())
        nf = self.nf if subset is None else int(subset.size)
        grid = (nf + self.block - 1) // self.block
        _RASTER_IDS((grid,), (self.block,), (sx, sy, (1.0 / zs).astype(cp.float32), valid, faces, np.int32(nf), np.int32(self.w), np.int32(self.h), zbuf))
        self.renders += 1
        hit = zbuf != empty
        local = (zbuf & cp.uint64(0xFFFFFFFF)).astype(cp.int64)
        ids = cp.where(hit, local if subset is None else cp.asarray(subset, dtype=cp.int64)[cp.where(hit, local, 0)], -1)
        return ids.reshape(self.h, self.w)


def iou(a: cp.ndarray, b: cp.ndarray) -> float:
    """Intersection over union of two binary masks."""
    inter = cp.count_nonzero(a & b)
    union = cp.count_nonzero(a | b)
    return float(inter / union) if int(union) else 0.0


def camera(params: np.ndarray, centre: np.ndarray, world_up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position, look-at and up for (azimuth, elevation, roll in degrees, distance, lateral offsets) about the target centre."""
    az, el, roll, dist, off_r, off_u = params
    a, e, r = np.radians([az, el, roll])
    world_up = np.asarray(world_up, dtype=float) / np.linalg.norm(world_up)
    helper = np.array([1.0, 0.0, 0.0]) if abs(world_up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = helper - np.dot(helper, world_up) * world_up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(world_up, e1)
    direction = np.cos(e) * (np.cos(a) * e1 + np.sin(a) * e2) + np.sin(e) * world_up
    fwd = -direction
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    up0 = np.cross(right, fwd)
    up = np.cos(r) * up0 + np.sin(r) * right
    right_r = np.cross(fwd, up)
    target = centre + off_r * right_r + off_u * up
    return target + dist * direction, target, up


def _moments(mask: cp.ndarray) -> tuple[float, float, float]:
    ys, xs = cp.nonzero(mask)
    if xs.size == 0:
        return 0.0, 0.0, 0.0
    return float(xs.size), float(xs.mean()), float(ys.mean())


def fit_frame(raster: Rasteriser, reference: cp.ndarray, *, centre: np.ndarray, radius: float, world_up: np.ndarray, az_step: float, el_range: tuple[float, float, float], roll_range: tuple[float, float, float], refine_starts: int, refine_iters: int, progress=None) -> dict[str, Any]:
    """Coarse search over view angles with distance and offset solved from silhouette moments, then Nelder-Mead on intersection over union."""
    report = progress or (lambda event: None)
    ref_area, ref_x, ref_y = _moments(reference)
    if ref_area == 0:
        raise ValueError("reference mask is empty")
    half_fov = np.arctan(raster.ap_h / 2.0 / raster.focal)
    d0 = radius / np.sin(half_fov)
    scale_x = raster.ap_w / raster.focal / raster.w
    scale_y = raster.ap_h / raster.focal / raster.h

    def score(params: np.ndarray) -> float:
        return float(raster.ious([camera(params, centre, world_up)], reference)[0])

    # every grid view is independent, so the base renders and the moment-solved renders each go to the GPU in batches
    angles = np.array([(az, el, roll) for az in np.arange(0.0, 360.0, az_step) for el in np.arange(el_range[0], el_range[1] + 1e-9, el_range[2]) for roll in np.arange(roll_range[0], roll_range[1] + 1e-9, roll_range[2])])
    base = np.column_stack([angles, np.full(len(angles), d0), np.zeros(len(angles)), np.zeros(len(angles))])
    area, x, y = raster.moments([camera(p, centre, world_up) for p in base])
    dist = d0 * np.sqrt(area / ref_area)
    solved = np.column_stack([angles, dist, (x - ref_x) * scale_x * dist, -(y - ref_y) * scale_y * dist])
    solved[area == 0] = base[area == 0]
    scores = raster.ious([camera(p, centre, world_up) for p in solved], reference)
    order = np.argsort(-scores, kind="stable")
    grid = [(float(scores[i]), solved[i]) for i in order]
    report({"phase": "grid", "points": len(grid), "best_iou": grid[0][0], "renders": raster.renders})
    best = (grid[0][0], grid[0][1])
    for k, (start_score, start) in enumerate(grid[:refine_starts], start=1):
        result = minimize(lambda q: -score(q), start, method="Nelder-Mead", options={"maxiter": refine_iters, "xatol": 1e-3, "fatol": 1e-5, "initial_simplex": np.array([start] + [start + np.eye(6)[i] * s for i, s in enumerate([az_step / 2, el_range[2] / 2, roll_range[2] / 2, 0.05 * start[3], 0.02 * start[3], 0.02 * start[3]])])})
        if -result.fun > best[0]:
            best = (-result.fun, result.x)
        report({"phase": "refine", "start": k, "of": min(refine_starts, len(grid)), "iou": float(-result.fun), "best_iou": float(best[0]), "renders": raster.renders})
    position, look_at, up = camera(best[1], centre, world_up)
    return {"iou": float(best[0]), "coarse_best_iou": float(grid[0][0]), "params": {"azimuth_deg": float(best[1][0]), "elevation_deg": float(best[1][1]), "roll_deg": float(best[1][2]), "distance_m": float(best[1][3]), "offset_right_m": float(best[1][4]), "offset_up_m": float(best[1][5])}, "position": position.tolist(), "look_at": look_at.tolist(), "up": up.tolist(), "grid_points": len(grid)}


def spin_camera(params: np.ndarray, spin_deg: float, sign: float, centre: np.ndarray, world_up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera for one spin position: (azimuth at spin zero, elevation, roll, distance, offsets, pivot in the plane normal to the spin axis) with azimuth advancing by sign times the spin."""
    az0, el, roll, dist, off_r, off_u, p1, p2 = params
    world_up = np.asarray(world_up, dtype=float) / np.linalg.norm(world_up)
    helper = np.array([1.0, 0.0, 0.0]) if abs(world_up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = helper - np.dot(helper, world_up) * world_up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(world_up, e1)
    pivot = np.asarray(centre, dtype=float) + p1 * e1 + p2 * e2
    return camera(np.array([az0 + sign * spin_deg, el, roll, dist, off_r, off_u]), pivot, world_up)


def fit_spin(raster: Rasteriser, references: list[cp.ndarray], spins_deg: list[float], free_fits: list[dict[str, Any]], *, centre: np.ndarray, world_up: np.ndarray, refine_starts: int, refine_iters: int, progress=None) -> dict[str, Any]:
    """One fixed camera for a whole spin animation: every free per-frame fit seeds a joint start for each spin direction, the best starts refine by Nelder-Mead on the mean IoU over all frames."""
    report = progress or (lambda event: None)
    stacked = cp.stack(references)

    # the frames of one objective evaluation are independent views, rendered and scored together
    def per_frame(params: np.ndarray, sign: float) -> list[float]:
        return raster.ious([spin_camera(params, s, sign, centre, world_up) for s in spins_deg], stacked).tolist()

    starts = []
    for sign in (1.0, -1.0):
        for fit, spin in zip(free_fits, spins_deg, strict=True):
            p = fit["params"]
            start = np.array([p["azimuth_deg"] - sign * spin, p["elevation_deg"], p["roll_deg"], p["distance_m"], p["offset_right_m"], p["offset_up_m"], 0.0, 0.0])
            starts.append((float(np.mean(per_frame(start, sign))), sign, start))
    starts.sort(key=lambda s: -s[0])
    report({"phase": "starts", "starts": len(starts), "best_mean_iou": starts[0][0], "renders": raster.renders})
    best = starts[0]
    for k, (start_score, sign, start) in enumerate(starts[:refine_starts], start=1):
        steps = [2.0, 1.0, 1.0, 0.03 * start[3], 0.01 * start[3], 0.01 * start[3], 0.1, 0.1]
        iteration = [0]

        def tick(_xk, k=k, iteration=iteration) -> None:
            iteration[0] += 1
            report({"phase": "spin_refine", "start": k, "iteration": iteration[0], "renders": raster.renders})

        result = minimize(lambda q, sg=sign: -float(np.mean(per_frame(q, sg))), start, method="Nelder-Mead", callback=tick, options={"maxiter": refine_iters, "xatol": 1e-3, "fatol": 1e-5, "initial_simplex": np.array([start] + [start + np.eye(8)[i] * s for i, s in enumerate(steps)])})
        if -result.fun > best[0]:
            best = (float(-result.fun), sign, result.x)
        report({"phase": "spin_refine_done", "start": k, "of": min(refine_starts, len(starts)), "mean_iou": float(-result.fun), "best_mean_iou": float(best[0]), "renders": raster.renders})
    mean_iou, sign, params = best
    frames = []
    for spin, value in zip(spins_deg, per_frame(params, sign), strict=True):
        position, look_at, up = spin_camera(params, spin, sign, centre, world_up)
        frames.append({"spin_deg": float(spin), "iou": float(value), "position": position.tolist(), "look_at": look_at.tolist(), "up": up.tolist()})
    names = ("azimuth_at_spin0_deg", "elevation_deg", "roll_deg", "distance_m", "offset_right_m", "offset_up_m", "pivot_e1_m", "pivot_e2_m")
    return {"mean_iou": mean_iou, "best_start_mean_iou": starts[0][0], "spin_sign": sign, "params": {n: float(v) for n, v in zip(names, params, strict=True)}, "frames": frames, "starts": len(starts)}


def overlay(reference: cp.ndarray, fitted: cp.ndarray) -> np.ndarray:
    """RGB overlay: white where both cover, red where only the reference covers, cyan where only the model covers."""
    out = cp.zeros(reference.shape + (3,), dtype=cp.uint8)
    both = reference.astype(bool) & fitted.astype(bool)
    ref_only = reference.astype(bool) & ~fitted.astype(bool)
    fit_only = fitted.astype(bool) & ~reference.astype(bool)
    out[both] = cp.asarray([235, 235, 235], dtype=cp.uint8)
    out[ref_only] = cp.asarray([225, 70, 70], dtype=cp.uint8)
    out[fit_only] = cp.asarray([70, 200, 225], dtype=cp.uint8)
    return cp.asnumpy(out)


def load_mask(path: Path, threshold: float) -> cp.ndarray:
    """Binary mask from an alpha PNG at the declared threshold."""
    return cp.asarray((np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0) >= threshold).astype(cp.uint8)


def timed(fn, *args, **kwargs):
    """Run fn and return its result with the elapsed seconds."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0
