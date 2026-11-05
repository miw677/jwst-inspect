"""Device-resident LWIR camera view of a surface thermal state with NVIDIA Warp: pinhole rays generated on the device in the target's frame, two-sided band radiance traced through specular reflections, the camera chain of dtlib.lwir_sensor kept on the device, and a false-colour RGBA image written to a device buffer, so a live window uploads each frame without a host copy."""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path

import numpy as np
import warp as wp
import yaml

from dtlib import lwir_sensor as ls
from dtlib import surface_thermal as st

# display stops of the apparent-temperature scale, black through purple, red and yellow to white; a display choice, not a measurement
STOPS = np.array([[0.0, 0.0, 0.0], [0.23, 0.05, 0.42], [0.73, 0.13, 0.33], [0.98, 0.55, 0.04], [1.0, 1.0, 0.85]], dtype=np.float32)


def view_knobs() -> dict:
    """Knobs of the view, read from the environment with their documented defaults."""
    return {"max_bounces": int(os.environ.get("DT_LWIR_MAX_BOUNCES", "8")),  # specular bounces followed per pixel, the dtlib.lwir default
            "offset_m": float(os.environ.get("DT_LWIR_RAY_OFFSET_M", "1e-5")),
            "lut_size": int(os.environ.get("DT_LWIR_VIEW_LUT", "256")),  # entries of the false-colour table
            "hatch_px": int(os.environ.get("DT_LWIR_VIEW_HATCH_PX", "6")),  # stripe period of the unknown-temperature hatch
            "hatch_fraction": float(os.environ.get("DT_LWIR_VIEW_HATCH_FRACTION", "0.5")),  # pixels owing more than this share of their radiance to unknown faces are hatched
            # the colour range: these percentiles of the face temperatures under the pixels that hit the target; 0,100 over the whole state is the full span
            "display_percentiles": tuple(float(v) for v in os.environ.get("DT_LWIR_DISPLAY_PERCENTILES", "2,98").split(",")),
            "display_min_span_k": float(os.environ.get("DT_LWIR_DISPLAY_MIN_SPAN_K", "10"))}  # a fitted range narrower than this widens about its centre, so a uniform surface keeps its noise legible


def configs(sheet: Path) -> dict:
    """The inspector sheet's wide LWIR camera and its thermal zoom, the zoom built on the wide core as damage_detection_v2 builds it."""
    wide = ls.LwirConfig.from_spec(sheet)
    zoom_sensor = yaml.safe_load(Path(sheet).read_text(encoding="utf-8"))["sensors"]["thermal_zoom"]
    zl = zoom_sensor["lens"]
    zoom = dataclasses.replace(wide, lens=zl["selected"], focal_length_m=float(zl["focal_length_m"]), f_number=float(zl["f_number"]), transmission=float(zl["transmission"]),
                               mtf_nyquist=float(zl["mtf_nyquist_on_axis"]), focus_distance_m=float(zoom_sensor["focus"]["focus_distance_m"]))
    return {"wide": wide, "zoom": zoom}


def lut(size: int) -> np.ndarray:
    """False-colour table interpolated between the display stops."""
    x = np.linspace(0.0, 1.0, size)
    s = np.linspace(0.0, 1.0, len(STOPS))
    return np.stack([np.interp(x, s, STOPS[:, k]) for k in range(3)], axis=1).astype(np.float32)


@wp.kernel
def _rays(right: wp.vec3, up: wp.vec3, fwd: wp.vec3, focal: float, pitch: float, nx: int, ny: int, dirs: wp.array(dtype=wp.vec3)):
    # pinhole ray through each pixel centre, row 0 at the top of the image, the frame dtlib.lwir.camera_rays uses
    i = wp.tid()
    x = float(i % nx) - 0.5 * float(nx - 1)
    y = 0.5 * float(ny - 1) - float(i // nx)
    d = fwd * focal + right * (x * pitch) + up * (y * pitch)
    dirs[i] = wp.normalize(d)


@wp.kernel
def _render(mesh: wp.uint64, origin: wp.vec3, dirs: wp.array(dtype=wp.vec3), tri_n: wp.array(dtype=wp.vec3), eps_front: wp.array(dtype=float), eps_back: wp.array(dtype=float),
            rad_front: wp.array(dtype=float), rad_back: wp.array(dtype=float), known_front: wp.array(dtype=wp.int32), known_back: wp.array(dtype=wp.int32),
            max_bounces: int, offset: float, radiance: wp.array(dtype=wp.float64), unknown: wp.array(dtype=float), first_face: wp.array(dtype=wp.int32)):
    # emitted band radiance of every side met along the specular path, weighted by the reflectance before it; deep space emits nothing in the band
    tid = wp.tid()
    o = origin
    d = dirs[tid]
    throughput = float(1.0)  # noqa: UP018
    acc = float(0.0)  # noqa: UP018
    lost = float(0.0)  # noqa: UP018
    escaped = int(0)  # noqa: UP018
    first_face[tid] = -1
    for bounce in range(max_bounces):
        q = wp.mesh_query_ray(mesh, o, d, 1.0e7)
        if not q.result:
            escaped = 1
            break
        f = q.face
        if bounce == 0:
            first_face[tid] = f
        front = wp.dot(d, tri_n[f]) < 0.0
        eps = eps_back[f]
        rad = rad_back[f]
        known = known_back[f]
        if front:
            eps = eps_front[f]
            rad = rad_front[f]
            known = known_front[f]
        if known == 0:
            lost = lost + throughput * eps
        else:
            acc = acc + throughput * eps * rad
        throughput = throughput * (1.0 - eps)
        x = wp.mesh_eval_position(mesh, f, q.u, q.v)
        nf = -wp.sign(wp.dot(d, tri_n[f])) * tri_n[f]
        d = d - 2.0 * wp.dot(d, nf) * nf
        o = x + offset * nf
    if escaped == 0:
        lost = lost + throughput
    radiance[tid] = wp.float64(acc)
    unknown[tid] = lost


@wp.kernel
def _colour(apparent: wp.array(dtype=wp.float64), unknown: wp.array(dtype=float), first_face: wp.array(dtype=wp.int32), table: wp.array(dtype=wp.vec3), tmin: float, tmax: float,
            nx: int, hatch_px: int, hatch_fraction: float, rgba: wp.array(dtype=wp.vec4)):
    # apparent temperature through the colour table; pixels owing most of their radiance to faces of unknown temperature are hatched grey, not coloured
    i = wp.tid()
    x = i % nx
    y = i // nx
    t = (float(apparent[i]) - tmin) / wp.max(tmax - tmin, 1.0e-6)
    k = wp.clamp(int(t * float(table.shape[0] - 1)), 0, table.shape[0] - 1)
    c = table[k]
    if first_face[i] >= 0 and unknown[i] > hatch_fraction:
        if ((x + y) / hatch_px) % 2 == 0:
            c = wp.vec3(0.55, 0.55, 0.55)
        else:
            c = wp.vec3(0.25, 0.25, 0.25)
    rgba[i] = wp.vec4(c[0], c[1], c[2], 1.0)


@wp.kernel
def _band_at(temps: wp.array(dtype=wp.float64), lam: wp.array(dtype=wp.float64), wgt: wp.array(dtype=wp.float64), c1: wp.float64, c2: wp.float64, out: wp.array(dtype=wp.float64)):
    # band radiance at each temperature by the quadrature the sensor's inversion uses
    i = wp.tid()
    out[i] = ls._band(temps[i], lam, wgt, c1, c2)


@wp.kernel
def _colour_radiance(noisy: wp.array(dtype=wp.float64), inv_gain: wp.float64, edges: wp.array(dtype=wp.float64), band_lo: wp.float64, band_hi: wp.float64, t_lo: float, t_hi: float,
                     unknown: wp.array(dtype=float), first_face: wp.array(dtype=wp.int32), table: wp.array(dtype=wp.vec3), tmin: float, tmax: float, nx: int, hatch_px: int,
                     hatch_fraction: float, rgba: wp.array(dtype=wp.vec4)):
    # the colour _colour gives the inverted apparent temperature, found from the radiance: the band radiance rises with temperature, so a pixel's table entry is the number of
    # bin edges whose radiance it reaches; outside the inversion bracket the clamped temperature takes _colour's own formula
    i = wp.tid()
    x = i % nx
    y = i // nx
    n = table.shape[0]
    target = noisy[i] * inv_gain
    k = int(0)  # noqa: UP018
    if target <= band_lo:
        k = wp.clamp(int((t_lo - tmin) / wp.max(tmax - tmin, 1.0e-6) * float(n - 1)), 0, n - 1)
    elif target >= band_hi:
        k = wp.clamp(int((t_hi - tmin) / wp.max(tmax - tmin, 1.0e-6) * float(n - 1)), 0, n - 1)
    else:
        lo = int(0)  # noqa: UP018
        hi = edges.shape[0]
        while lo < hi:
            mid = (lo + hi) // 2
            if edges[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        k = lo
    c = table[k]
    if first_face[i] >= 0 and unknown[i] > hatch_fraction:
        if ((x + y) / hatch_px) % 2 == 0:
            c = wp.vec3(0.55, 0.55, 0.55)
        else:
            c = wp.vec3(0.25, 0.25, 0.25)
    rgba[i] = wp.vec4(c[0], c[1], c[2], 1.0)


@wp.kernel
def _first_hit(mesh: wp.uint64, origin: wp.vec3, direction: wp.vec3, max_t: float, distance: wp.array(dtype=float), face: wp.array(dtype=wp.int32)):
    query = wp.mesh_query_ray(mesh, origin, direction, max_t)
    if query.result:
        distance[0] = query.t
        face[0] = query.face
    else:
        distance[0] = -1.0
        face[0] = -1


def first_hit(view: LwirView, origin, direction, max_t: float) -> tuple[float, int]:
    """Distance along one ray to the first triangle of a view's mesh and that triangle's index, or (-1, -1) past max_t, in the state's units."""
    distance = wp.empty(1, dtype=float, device=view.device)
    face = wp.empty(1, dtype=wp.int32, device=view.device)
    wp.launch(_first_hit, dim=1, inputs=[view.mesh.id, wp.vec3(*[float(v) for v in origin]), wp.vec3(*[float(v) for v in direction]), float(max_t)], outputs=[distance, face], device=view.device)
    return float(distance.numpy()[0]), int(face.numpy()[0])


def basis(forward, up) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right, up and forward unit vectors of a camera looking along forward with the given up hint."""
    f = np.asarray(forward, dtype=np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return r, np.cross(r, f), f


class LwirView:
    """One LWIR camera's live view of one target state: the mesh, the per-side radiance in the camera's band, a persistent sensor whose lag and noise carry from frame to frame, and the device buffers of a frame."""

    def __init__(self, state: dict, config: ls.LwirConfig, settings: dict | None = None, knobs: dict | None = None, device: str = "cuda:0"):
        self.config, self.device = config, device
        self.settings = settings or ls.knobs()
        self.knobs = knobs or view_knobs()
        tris = np.asarray(state["tris"], dtype=np.float64)
        n = st.normals(tris)
        rad = {side: st.band_radiance(state[f"temperature_{side}_k"], config.band_m, self.settings["band_nodes"]) for side in ("front", "back")}
        known = {side: np.isfinite(np.asarray(state[f"temperature_{side}_k"], dtype=np.float64)).astype(np.int32) for side in ("front", "back")}
        sides = np.stack([np.asarray(state[f"temperature_{s}_k"], dtype=np.float64) for s in ("front", "back")])
        t = sides[np.isfinite(sides)]
        self.state_span_k = (float(t.min()), float(t.max())) if t.size else (0.0, 1.0)
        # one temperature per face for fitting the colour range: the mean of its known sides, NaN where neither side is known
        known_sides = np.isfinite(sides)
        count = known_sides.sum(axis=0)
        self.face_k = np.where(count > 0, np.where(known_sides, sides, 0.0).sum(axis=0) / np.maximum(count, 1), np.nan)
        self.display_k = self.state_span_k
        pts = tris.reshape(-1, 3).astype(np.float32)
        w = lambda a, dt: wp.array(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
        self.mesh = wp.Mesh(points=w(pts, wp.vec3), indices=w(np.arange(len(pts), dtype=np.int32), wp.int32))
        self.tri_n = w(n.astype(np.float32), wp.vec3)
        self.eps = {s: w(np.asarray(state[f"emittance_{s}"], dtype=np.float32), float) for s in ("front", "back")}
        self.rad = {s: w(rad[s].astype(np.float32), float) for s in ("front", "back")}
        self.known = {s: w(known[s], wp.int32) for s in ("front", "back")}
        self.table = w(lut(self.knobs["lut_size"]), wp.vec3)
        self.sensor = ls.LwirSensor(config, device=device, settings=self.settings)
        npx = config.width * config.height
        self.dirs = wp.empty(npx, dtype=wp.vec3, device=device)
        self.radiance = wp.empty(npx, dtype=wp.float64, device=device)
        self.unknown = wp.empty(npx, dtype=float, device=device)
        self.first = wp.empty(npx, dtype=wp.int32, device=device)
        self.rgba = wp.empty(npx, dtype=wp.vec4, device=device)
        self.triangles = len(tris)
        self.bracket_k = (float(self.settings["invert_min_k"]), float(self.settings["invert_max_k"]))
        self.set_display(*self.display_k)

    def set_display(self, lo_k: float, hi_k: float):
        """Colour range of the live and snapshot images; the band radiance at the colour table's bin edges and at the inversion bracket is recomputed, so a live frame is coloured without inverting every pixel."""
        self.display_k = (float(lo_k), float(hi_k))
        size = self.knobs["lut_size"]
        edge_k = lo_k + np.arange(1, size, dtype=np.float64) * (hi_k - lo_k) / (size - 1)
        temps = wp.array(np.r_[edge_k, self.bracket_k], dtype=wp.float64, device=self.device)
        bands = wp.empty(len(edge_k) + 2, dtype=wp.float64, device=self.device)
        wp.launch(_band_at, dim=len(edge_k) + 2, inputs=[temps, self.sensor.lam, self.sensor.wgt, wp.float64(ls.C1), wp.float64(ls.C2)], outputs=[bands], device=self.device)
        host_bands = bands.numpy()
        self.edges = wp.array(host_bands[:-2], dtype=wp.float64, device=self.device)
        self.bracket_band = (float(host_bands[-2]), float(host_bands[-1]))

    def fit_display(self, first_face: np.ndarray) -> tuple | None:
        """Fit the colour range to the configured percentiles of the face temperatures under the pixels that hit the target; None leaves the range as it is when nothing is hit."""
        faces = np.asarray(first_face).ravel()
        faces = faces[faces >= 0]
        temps = self.face_k[faces] if faces.size else np.empty(0)
        temps = temps[np.isfinite(temps)]
        if not temps.size:
            return None
        lo, hi = (float(v) for v in np.percentile(temps, self.knobs["display_percentiles"]))
        span = self.knobs["display_min_span_k"]
        if hi - lo < span:
            centre = (hi + lo) / 2
            lo, hi = centre - span / 2, centre + span / 2
        self.set_display(lo, hi)
        return self.display_k

    def frame(self, position, forward, up, range_m: float | None, noise=True, apparent=True) -> dict:
        """Trace and sense one frame from a camera pose in the state's frame; every image stays on the device and the elapsed time is measured after a device synchronize; apparent=False colours the frame from its radiance and leaves the apparent temperature uninverted."""
        started = time.perf_counter()
        c = self.config
        r, u, f = basis(forward, up)
        o = wp.vec3(*[float(v) for v in position])
        wp.launch(_rays, dim=c.width * c.height, inputs=[wp.vec3(*r), wp.vec3(*u), wp.vec3(*f), float(c.focal_length_m), float(c.pixel_pitch_m), c.width, c.height], outputs=[self.dirs], device=self.device)
        wp.launch(_render, dim=c.width * c.height, inputs=[self.mesh.id, o, self.dirs, self.tri_n, self.eps["front"], self.eps["back"], self.rad["front"], self.rad["back"], self.known["front"], self.known["back"],
                                                         self.knobs["max_bounces"], self.knobs["offset_m"]], outputs=[self.radiance, self.unknown, self.first], device=self.device)
        out = self.sensor.step_radiance_device(self.radiance, noise=noise, range_m=range_m, invert=apparent)
        if apparent:
            wp.launch(_colour, dim=c.width * c.height, inputs=[out["apparent"], self.unknown, self.first, self.table, float(self.display_k[0]), float(self.display_k[1]), c.width,
                                                              self.knobs["hatch_px"], self.knobs["hatch_fraction"]], outputs=[self.rgba], device=self.device)
        else:
            wp.launch(_colour_radiance, dim=c.width * c.height, inputs=[out["noisy"], wp.float64(1.0 / c.optics_gain), self.edges, wp.float64(self.bracket_band[0]), wp.float64(self.bracket_band[1]),
                                                                       self.bracket_k[0], self.bracket_k[1], self.unknown, self.first, self.table, float(self.display_k[0]),
                                                                       float(self.display_k[1]), c.width, self.knobs["hatch_px"], self.knobs["hatch_fraction"]], outputs=[self.rgba], device=self.device)
        # wait for this chain's own stream only: a device-wide synchronize would also wait for the renderer's work sharing the context
        wp.synchronize_stream(wp.get_stream(self.device))
        out.update({"radiance": self.radiance, "unknown": self.unknown, "first_face": self.first, "rgba": self.rgba, "elapsed_s": time.perf_counter() - started, "range_m": range_m})
        return out

    def host(self, frame: dict) -> dict:
        """Host copies of one frame, for a snapshot or a notebook figure."""
        shape = (self.config.height, self.config.width)
        apparent = frame["apparent"].numpy().reshape(shape)
        unknown = frame["unknown"].numpy().reshape(shape)
        first = frame["first_face"].numpy().reshape(shape)
        return {"apparent_k": apparent, "unknown_fraction": unknown, "first_face": first, "rgba": frame["rgba"].numpy().reshape(*shape, 4),
                "clamped": frame["clamped"].numpy().tolist(), "hit_pixels": int((first >= 0).sum()), "unknown_pixels": int(((first >= 0) & (unknown > self.knobs["hatch_fraction"])).sum())}
