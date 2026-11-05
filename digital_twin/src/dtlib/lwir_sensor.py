"""LWIR microbolometer camera model on the GPU with NVIDIA Warp, the camera part of the one LWIR model (D-apmc5-370; dtlib.lwir is the scene part): band-integrated Planck radiance from temperature and emissivity maps or a band-radiance image from dtlib.lwir.render, lens transmission and f-number, a Nyquist-matched MTF blur, range defocus, the bolometer time-constant lag, temporal, column and row NEDT noise and the apparent-temperature inversion, all configured from the inspector specification."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
import yaml

from dtlib.inspector_spec import defocus_blur_m, focus_distance_m

# SI defining constants (exact since the 2019 SI redefinition)
PLANCK_H = 6.62607015e-34
LIGHT_C = 299792458.0
BOLTZMANN_K = 1.380649e-23
C1 = 2.0 * PLANCK_H * LIGHT_C**2  # first radiation constant for spectral radiance, W m^2 sr^-1
C2 = PLANCK_H * LIGHT_C / BOLTZMANN_K  # second radiation constant, m K


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def knobs() -> dict[str, Any]:
    """Numerical knobs of the sensor model; every physical value comes from the specification instead."""
    return {
        "band_nodes": int(knob("DT_LWIR_BAND_NODES", "64")),  # Gauss-Legendre nodes across the band
        "netd_grade": knob("DT_LWIR_NETD_GRADE", ""),  # empty selects the grade the specification names
        "psf_radius_px": int(knob("DT_LWIR_PSF_RADIUS_PX", "4")),  # half width of the separable MTF kernel
        "invert_min_k": float(knob("DT_LWIR_INVERT_MIN_K", "3")),  # lower bracket of the apparent-temperature inversion
        "invert_max_k": float(knob("DT_LWIR_INVERT_MAX_K", "2000")),  # upper bracket of the apparent-temperature inversion
        "invert_iters": int(knob("DT_LWIR_INVERT_ITERS", "64")),  # bisection steps of the inversion
        "defocus_subsample": int(knob("DT_LWIR_DEFOCUS_SUBSAMPLE", "33")),  # odd supersamples per pixel side when rasterising the defocus disc
        # a disc wider than this washes the frame out anyway, while rasterising and convolving it grows with its square; the thermal zoom reaches it only inside a few metres, well inside any keep-out shell
        "defocus_max_px": float(knob("DT_LWIR_DEFOCUS_MAX_PX", "128")),
        "seed": int(knob("DT_SEED", "50")),  # project seed of the noise stream
    }


@dataclass(frozen=True)
class LwirConfig:
    """Every physical parameter of the thermal camera, read from the specification's thermal_camera block."""

    band_m: tuple[float, float]
    width: int
    height: int
    pixel_pitch_m: float
    frame_rate_hz: float
    time_constant_s: float
    lens: str
    focal_length_m: float
    f_number: float
    transmission: float
    mtf_nyquist: float
    netd_grade: str
    netd_f1_k: float
    column_f1_k: float | None
    row_f1_k: float | None
    reference_temperature_k: float
    focus_distance_m: float
    coc_m: float

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str | Path, grade: str = "") -> LwirConfig:
        """Build the configuration from a specification document or its path."""
        if not isinstance(spec, dict):
            spec = yaml.safe_load(Path(spec).read_text(encoding="utf-8"))
        cam = spec["sensors"]["thermal_camera"]
        lens = cam["lens"]["candidates"][cam["lens"]["selected"]]
        noise = cam["noise_model"]
        chosen = grade or noise["netd_grade"]["selected"]
        selected = chosen == noise["netd_grade"]["selected"]
        netd = noise["netd_f1_k"] if selected else noise["netd_f1_alternatives_k"][chosen]
        # a grade whose datasheet row publishes no column or row limit carries None for that term (gap G-LWIR-16)
        lines = {"column": noise["column_noise_k"], "row": noise["row_noise_k"]} if selected else (noise.get("column_row_alternatives_k") or {}).get(chosen, {})
        band = cam["band_um"]["value"]
        focus = cam["lens"]["focus"]
        return cls(focus_distance_m=focus_distance_m(spec), coc_m=float(focus["circle_of_confusion_m"]["value"]),
                   band_m=(float(band[0]) * 1e-6, float(band[1]) * 1e-6), width=int(cam["array_pixels"]["value"][0]), height=int(cam["array_pixels"]["value"][1]),
                   pixel_pitch_m=float(cam["pixel_pitch_m"]["value"]), frame_rate_hz=float(cam["sample_rate_hz"]["value"]),
                   time_constant_s=float(cam["thermal_time_constant_s"]["value"]), lens=cam["lens"]["selected"],
                   focal_length_m=float(lens["focal_length_m"]["value"]), f_number=float(lens["f_number"]["value"]),
                   transmission=float(lens["transmission"]["value"]), mtf_nyquist=float(lens["mtf_nyquist_on_axis"]["value"]),
                   netd_grade=chosen, netd_f1_k=float(netd["value"]), reference_temperature_k=float(noise["reference_temperature_k"]["value"]),
                   column_f1_k=float(lines["column"]["value"]) if "column" in lines else None, row_f1_k=float(lines["row"]["value"]) if "row" in lines else None)

    @property
    def optics_gain(self) -> float:
        """Scene band radiance to f/1-equivalent focal-plane radiance: transmission over f-number squared."""
        return self.transmission / self.f_number**2

    def defocus_blur_m(self, range_m: float) -> float:
        """Thin-lens defocus blur diameter on the detector for a target at range_m."""
        return defocus_blur_m(self.focal_length_m, self.f_number, self.focus_distance_m, range_m)

    def defocus_blur_px(self, range_m: float) -> float:
        """Defocus blur diameter in detector pixels for a target at range_m."""
        return self.defocus_blur_m(range_m) / self.pixel_pitch_m

    @property
    def netd_lens_k(self) -> float:
        """The datasheet NEDT referred to the scene through the lens, scaled by (f/#)^2 over transmission."""
        return self.netd_f1_k / self.optics_gain


NOISE_TERMS = ("temporal", "column", "row")  # datasheet Table 13: random per pixel, per column (TH) and per row (TV), the same netd_mk facts dtlib.lwir.sensor_frame takes
LINE_STREAMS = {"column": 1, "row": 2}  # offset of each line term's random stream from the project seed, distinct from the per-pixel stream


def noise_terms(config: LwirConfig, slope_ref: float) -> dict[str, dict[str, float] | None]:
    """Every noise term defined once: its f/1 datasheet limit in K, that limit referred to the scene by (f/#)^2 over transmission, and its focal-plane radiance sigma; None when the grade publishes no limit."""
    f1 = {"temporal": config.netd_f1_k, "column": config.column_f1_k, "row": config.row_f1_k}
    return {k: None if v is None else {"netd_f1_k": v, "netd_lens_k": v / config.optics_gain, "sigma_focal_w_m2_sr": v * slope_ref} for k, v in f1.items()}


def gauss_legendre(band_m: tuple[float, float], nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre wavelength nodes and weights over the band, in metres."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    half = 0.5 * (band_m[1] - band_m[0])
    return band_m[0] + half * (x + 1.0), half * w


@wp.func
def _planck(lam: wp.float64, t: wp.float64, c1: wp.float64, c2: wp.float64) -> wp.float64:
    x = c2 / (lam * t)
    # exp overflows float64 near 709; beyond 700 the term is below 1e-300 of the band and is dropped
    if x > wp.float64(700.0):
        return wp.float64(0.0)
    return c1 / (lam * lam * lam * lam * lam * (wp.exp(x) - wp.float64(1.0)))


@wp.func
def _band(t: wp.float64, lam: wp.array(dtype=wp.float64), wgt: wp.array(dtype=wp.float64), c1: wp.float64, c2: wp.float64) -> wp.float64:
    s = wp.float64(0.0)
    for k in range(lam.shape[0]):
        s += wgt[k] * _planck(lam[k], t, c1, c2)
    return s


@wp.kernel
def _scene_radiance(temp: wp.array(dtype=wp.float64), emis: wp.array(dtype=wp.float64), refl: wp.array(dtype=wp.float64), lam: wp.array(dtype=wp.float64),
                    wgt: wp.array(dtype=wp.float64), c1: wp.float64, c2: wp.float64, gain: wp.float64, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = gain * (emis[i] * _band(temp[i], lam, wgt, c1, c2) + refl[i])


@wp.kernel
def _blur_axis(src: wp.array(dtype=wp.float64), kern: wp.array(dtype=wp.float64), width: int, height: int, along_x: int, dst: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x = i % width
    y = i // width
    r = (kern.shape[0] - 1) // 2
    s = wp.float64(0.0)
    for k in range(kern.shape[0]):
        if along_x == 1:
            xx = wp.clamp(x + k - r, 0, width - 1)
            s += kern[k] * src[y * width + xx]
        else:
            yy = wp.clamp(y + k - r, 0, height - 1)
            s += kern[k] * src[yy * width + x]
    dst[i] = s


@wp.kernel
def _scale(src: wp.array(dtype=wp.float64), gain: wp.float64, dst: wp.array(dtype=wp.float64)):
    i = wp.tid()
    dst[i] = gain * src[i]


@wp.kernel
def _line_draws(sigma: wp.float64, seed: int, frame: int, out: wp.array(dtype=wp.float64)):
    # one Gaussian offset per column or row per frame, as dtlib.lwir.sensor_frame draws them
    i = wp.tid()
    rng = wp.rand_init(seed, frame * out.shape[0] + i)
    out[i] = sigma * wp.float64(wp.randn(rng))


@wp.kernel
def _lag_noise_invert(sig: wp.array(dtype=wp.float64), state: wp.array(dtype=wp.float64), alpha: wp.float64, sigma: wp.float64, seed: int, frame: int,
                      col: wp.array(dtype=wp.float64), row: wp.array(dtype=wp.float64), width: int,
                      inv_gain: wp.float64, lam: wp.array(dtype=wp.float64), wgt: wp.array(dtype=wp.float64), c1: wp.float64, c2: wp.float64,
                      tmin: wp.float64, tmax: wp.float64, iters: int, noisy: wp.array(dtype=wp.float64), apparent: wp.array(dtype=wp.float64), clamped: wp.array(dtype=wp.int32)):
    i = wp.tid()
    lagged = state[i] + alpha * (sig[i] - state[i])
    state[i] = lagged
    rng = wp.rand_init(seed, frame * sig.shape[0] + i)
    # readout noise is not lagged: the per-pixel temporal term plus the column and row offsets of this frame
    s = lagged + sigma * wp.float64(wp.randn(rng)) + col[i % width] + row[i // width]
    noisy[i] = s
    target = s * inv_gain
    lo = tmin
    hi = tmax
    if target <= _band(lo, lam, wgt, c1, c2):
        apparent[i] = lo
        wp.atomic_add(clamped, 0, 1)
        return
    if target >= _band(hi, lam, wgt, c1, c2):
        apparent[i] = hi
        wp.atomic_add(clamped, 1, 1)
        return
    for step in range(iters):
        mid = wp.float64(0.5) * (lo + hi)
        if _band(mid, lam, wgt, c1, c2) < target:
            lo = mid
        else:
            hi = mid
    apparent[i] = wp.float64(0.5) * (lo + hi)


@wp.kernel
def _lag_noise(sig: wp.array(dtype=wp.float64), state: wp.array(dtype=wp.float64), alpha: wp.float64, sigma: wp.float64, seed: int, frame: int,
               col: wp.array(dtype=wp.float64), row: wp.array(dtype=wp.float64), width: int, noisy: wp.array(dtype=wp.float64)):
    # the lag and readout noise of _lag_noise_invert with the same draws, for a frame whose apparent temperature is not needed
    i = wp.tid()
    lagged = state[i] + alpha * (sig[i] - state[i])
    state[i] = lagged
    rng = wp.rand_init(seed, frame * sig.shape[0] + i)
    noisy[i] = lagged + sigma * wp.float64(wp.randn(rng)) + col[i % width] + row[i // width]


@wp.kernel
def _invert(noisy: wp.array(dtype=wp.float64), inv_gain: wp.float64, lam: wp.array(dtype=wp.float64), wgt: wp.array(dtype=wp.float64), c1: wp.float64, c2: wp.float64,
            tmin: wp.float64, tmax: wp.float64, iters: int, apparent: wp.array(dtype=wp.float64), clamped: wp.array(dtype=wp.int32)):
    # the apparent-temperature bisection of _lag_noise_invert on a frame already lagged and noised
    i = wp.tid()
    target = noisy[i] * inv_gain
    lo = tmin
    hi = tmax
    if target <= _band(lo, lam, wgt, c1, c2):
        apparent[i] = lo
        wp.atomic_add(clamped, 0, 1)
        return
    if target >= _band(hi, lam, wgt, c1, c2):
        apparent[i] = hi
        wp.atomic_add(clamped, 1, 1)
        return
    for _step in range(iters):
        mid = wp.float64(0.5) * (lo + hi)
        if _band(mid, lam, wgt, c1, c2) < target:
            lo = mid
        else:
            hi = mid
    apparent[i] = wp.float64(0.5) * (lo + hi)


def band_radiance_slope(t_k: float, band_m: tuple[float, float], nodes: int) -> float:
    """Derivative of the band radiance with temperature, dL/dT in W m^-2 sr^-1 K^-1, by the same quadrature."""
    lam, wgt = gauss_legendre(band_m, nodes)
    x = C2 / (lam * t_k)
    db = C1 / lam**5 * x * np.exp(x) / (np.expm1(x) ** 2) / t_k
    return float(np.sum(wgt * db))


def nyquist_kernel(mtf_nyquist: float, radius_px: int) -> tuple[np.ndarray, float]:
    """Normalised discrete Gaussian kernel whose response to an alternating-pixel pattern equals the target MTF, and its sigma in pixels."""
    n = np.arange(-radius_px, radius_px + 1, dtype=float)
    sign = (-1.0) ** np.abs(n)

    def response(sigma: float) -> float:
        g = np.exp(-0.5 * (n / sigma) ** 2)
        return float(np.sum(g * sign) / np.sum(g))

    lo, hi = 1e-3, float(radius_px)
    if not response(hi) < mtf_nyquist < response(lo):
        raise ValueError(f"MTF {mtf_nyquist} at Nyquist is not reachable with a kernel of radius {radius_px} px")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if response(mid) > mtf_nyquist:
            lo = mid
        else:
            hi = mid
    sigma = 0.5 * (lo + hi)
    g = np.exp(-0.5 * (n / sigma) ** 2)
    return g / g.sum(), sigma


def pillbox_kernel(diameter_px: float, subsample: int) -> tuple[np.ndarray, float]:
    """Uniform defocus disc of the given diameter rasterised by pixel-area fraction, normalised, and its rasterised area in px^2."""
    if subsample < 1 or subsample % 2 == 0:
        raise ValueError(f"defocus subsample must be a positive odd integer, got {subsample}")
    if diameter_px <= 0.0:
        return np.ones((1, 1)), 0.0
    radius = 0.5 * diameter_px
    half = int(math.ceil(radius + 0.5))
    offsets = (np.arange(subsample) + 0.5) / subsample - 0.5
    centres = np.arange(-half, half + 1, dtype=float)
    sub = (centres[:, None] + offsets[None, :]).reshape(-1)
    inside = (sub[:, None] ** 2 + sub[None, :] ** 2) <= radius**2
    n = centres.size
    frac = inside.reshape(n, subsample, n, subsample).mean(axis=(1, 3))
    area = float(frac.sum())
    return frac / area, area


@wp.kernel
def _conv2d(src: wp.array(dtype=wp.float64), kern: wp.array(dtype=wp.float64), ksize: int, width: int, height: int, dst: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x = i % width
    y = i // width
    r = (ksize - 1) // 2
    s = wp.float64(0.0)
    for ky in range(ksize):
        yy = wp.clamp(y + ky - r, 0, height - 1)
        for kx in range(ksize):
            xx = wp.clamp(x + kx - r, 0, width - 1)
            s += kern[ky * ksize + kx] * src[yy * width + xx]
    dst[i] = s


class LwirSensor:
    """One thermal camera: holds the device quadrature, the MTF kernel, the lag state and the frame counter."""

    def __init__(self, config: LwirConfig, device: str | None = None, settings: dict[str, Any] | None = None):
        self.config = config
        self.settings = settings or knobs()
        self.device = wp.get_device(device)
        lam, wgt = gauss_legendre(config.band_m, self.settings["band_nodes"])
        self.lam = wp.array(lam, dtype=wp.float64, device=self.device)
        self.wgt = wp.array(wgt, dtype=wp.float64, device=self.device)
        kern, self.psf_sigma_px = nyquist_kernel(config.mtf_nyquist, self.settings["psf_radius_px"])
        self.kernel = wp.array(kern, dtype=wp.float64, device=self.device)
        self.slope_ref = band_radiance_slope(config.reference_temperature_k, config.band_m, self.settings["band_nodes"])
        # noise in the f/1-equivalent focal-plane domain, where the datasheet NEDT is defined lensless at f/1.0
        self.noise = noise_terms(config, self.slope_ref)
        self.sigma = self.noise["temporal"]["sigma_focal_w_m2_sr"]
        self.alpha = 1.0 - math.exp(-1.0 / (config.frame_rate_hz * config.time_constant_s))
        self.n = config.width * config.height
        self.state: wp.array | None = None
        self.frame = 0

    def _flat(self, values: Any, fill: float | None = None) -> wp.array:
        if values is None:
            values = np.full(self.n, fill, dtype=np.float64)
        if isinstance(values, wp.array):
            return values.flatten() if values.ndim > 1 else values
        arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(-1))
        if arr.size == 1:
            arr = np.full(self.n, float(arr[0]))
        if arr.size != self.n:
            raise ValueError(f"map has {arr.size} pixels, the {self.config.width}x{self.config.height} array needs {self.n}")
        return wp.array(arr, dtype=wp.float64, device=self.device)

    def scene_radiance(self, temperature_k: Any, emissivity: Any, reflected: Any = None, gain: float = 1.0) -> wp.array:
        """Band radiance eps B(T) plus the reflected term, times a gain (1 for the scene, the optics gain for the focal plane)."""
        out = wp.empty(self.n, dtype=wp.float64, device=self.device)
        wp.launch(_scene_radiance, dim=self.n, inputs=[self._flat(temperature_k), self._flat(emissivity), self._flat(reflected, 0.0), self.lam, self.wgt,
                                                        wp.float64(C1), wp.float64(C2), wp.float64(gain)], outputs=[out], device=self.device)
        return out

    def defocus_kernel(self, range_m: float | None) -> tuple[np.ndarray, float]:
        """Defocus disc for one frame range, the identity when the range is unset or at the focus distance, no wider than the defocus_max_px ceiling."""
        if range_m is None:
            return np.ones((1, 1)), 0.0
        return pillbox_kernel(min(self.config.defocus_blur_px(range_m), self.settings["defocus_max_px"]), self.settings["defocus_subsample"])

    def defocus_record(self, range_m: float | None) -> dict[str, Any]:
        """The frame's defocus diameter as the optics give it and as drawn, with whether the ceiling bound."""
        if range_m is None:
            return {"defocus_blur_px": None, "defocus_drawn_px": None, "defocus_capped": False}
        blur = self.config.defocus_blur_px(range_m)
        return {"defocus_blur_px": blur, "defocus_drawn_px": min(blur, self.settings["defocus_max_px"]), "defocus_capped": blur > self.settings["defocus_max_px"]}

    def blur(self, signal: wp.array, range_m: float | None = None) -> wp.array:
        """Separable Nyquist-matched MTF blur, then the range defocus disc, with clamped edges."""
        tmp = wp.empty_like(signal)
        out = wp.empty_like(signal)
        w, h = self.config.width, self.config.height
        wp.launch(_blur_axis, dim=self.n, inputs=[signal, self.kernel, w, h, 1], outputs=[tmp], device=self.device)
        wp.launch(_blur_axis, dim=self.n, inputs=[tmp, self.kernel, w, h, 0], outputs=[out], device=self.device)
        disc, _ = self.defocus_kernel(range_m)
        if disc.size == 1:
            return out
        k = wp.array(np.ascontiguousarray(disc.reshape(-1)), dtype=wp.float64, device=self.device)
        wp.launch(_conv2d, dim=self.n, inputs=[out, k, disc.shape[0], w, h], outputs=[tmp], device=self.device)
        return tmp

    def reset(self) -> None:
        """Forget the lag state so the next frame starts in steady state."""
        self.state = None
        self.frame = 0

    def noise_selection(self, noise: Any) -> tuple[list[str], list[str]]:
        """The noise terms a frame applies and the requested terms the grade does not publish: True asks for every term, False for none, or name them."""
        asked = list(NOISE_TERMS) if noise is True else [] if not noise else list(noise)
        unknown = [t for t in asked if t not in NOISE_TERMS]
        if unknown:
            raise ValueError(f"unknown noise terms {unknown}; the terms are {NOISE_TERMS}")
        absent = [t for t in asked if self.noise[t] is None]
        if absent and noise is not True:
            raise ValueError(f"grade {self.config.netd_grade} publishes no {absent} limit (gap G-LWIR-16)")
        return [t for t in asked if t not in absent], absent

    def step(self, temperature_k: Any, emissivity: Any, reflected: Any = None, noise: Any = True, range_m: float | None = None) -> dict[str, Any]:
        """One frame from temperature and emissivity maps: band radiance, then the camera chain of step_radiance."""
        return self.step_radiance(self.scene_radiance(temperature_k, emissivity, reflected, 1.0), noise=noise, range_m=range_m)

    def step_radiance(self, radiance: Any, noise: Any = True, range_m: float | None = None) -> dict[str, Any]:
        """One frame from a scene band-radiance image: lens gain, MTF, range defocus, time-constant lag, temporal, column and row noise, and the apparent-temperature inversion."""
        out = self.step_radiance_device(radiance, noise=noise, range_m=range_m)
        low, high = out["clamped"].numpy().tolist()
        shape = (self.config.height, self.config.width)
        return {"focal_radiance": out["noisy"].numpy().reshape(shape), "lagged_radiance": self.state.numpy().reshape(shape), "apparent_k": out["apparent"].numpy().reshape(shape),
                "clamped_low": low, "clamped_high": high, "frame": out["frame"], "range_m": range_m, "noise_terms": out["noise_terms"], "noise_terms_absent": out["noise_terms_absent"],
                **{key: out[key] for key in ("defocus_blur_px", "defocus_drawn_px", "defocus_capped")}}

    def step_radiance_device(self, radiance: Any, noise: Any = True, range_m: float | None = None, invert: bool = True) -> dict[str, Any]:
        """The frame chain of step_radiance with its outputs left on the device: the noisy focal-plane radiance, the apparent temperature and the clamp counters as Warp arrays; invert=False leaves the apparent temperature to invert_device."""
        scene = self._flat(radiance)
        gained = wp.empty_like(scene)
        wp.launch(_scale, dim=self.n, inputs=[scene, wp.float64(self.config.optics_gain)], outputs=[gained], device=self.device)
        focal = self.blur(gained, range_m)
        if self.state is None:
            # first frame: the bolometer starts in equilibrium with the scene
            self.state = wp.clone(focal)
        applied, absent = self.noise_selection(noise)
        s = self.settings
        lines = {}
        for term, size in (("column", self.config.width), ("row", self.config.height)):
            lines[term] = wp.zeros(size, dtype=wp.float64, device=self.device)
            if term in applied:
                wp.launch(_line_draws, dim=size, inputs=[wp.float64(self.noise[term]["sigma_focal_w_m2_sr"]), s["seed"] + LINE_STREAMS[term], self.frame], outputs=[lines[term]], device=self.device)
        noisy = wp.empty_like(focal)
        if not invert:
            wp.launch(_lag_noise, dim=self.n, inputs=[focal, self.state, wp.float64(self.alpha), wp.float64(self.sigma if "temporal" in applied else 0.0), s["seed"], self.frame,
                                                      lines["column"], lines["row"], self.config.width], outputs=[noisy], device=self.device)
            self.frame += 1
            return {"noisy": noisy, "apparent": None, "clamped": None, "frame": self.frame - 1, "noise_terms": applied, "noise_terms_absent": absent,
                    **self.defocus_record(range_m)}
        apparent = wp.empty_like(focal)
        clamped = wp.zeros(2, dtype=wp.int32, device=self.device)
        wp.launch(_lag_noise_invert, dim=self.n,
                  inputs=[focal, self.state, wp.float64(self.alpha), wp.float64(self.sigma if "temporal" in applied else 0.0), s["seed"], self.frame,
                          lines["column"], lines["row"], self.config.width, wp.float64(1.0 / self.config.optics_gain),
                          self.lam, self.wgt, wp.float64(C1), wp.float64(C2), wp.float64(s["invert_min_k"]), wp.float64(s["invert_max_k"]), s["invert_iters"]],
                  outputs=[noisy, apparent, clamped], device=self.device)
        self.frame += 1
        return {"noisy": noisy, "apparent": apparent, "clamped": clamped, "frame": self.frame - 1, "noise_terms": applied, "noise_terms_absent": absent,
                **self.defocus_record(range_m)}

    def invert_device(self, noisy: wp.array) -> tuple[wp.array, wp.array]:
        """Apparent temperature and clamp counters of a frame's noisy focal-plane radiance, by the bisection the inverting step runs."""
        s = self.settings
        apparent = wp.empty_like(noisy)
        clamped = wp.zeros(2, dtype=wp.int32, device=self.device)
        wp.launch(_invert, dim=self.n, inputs=[noisy, wp.float64(1.0 / self.config.optics_gain), self.lam, self.wgt, wp.float64(C1), wp.float64(C2), wp.float64(s["invert_min_k"]),
                                               wp.float64(s["invert_max_k"]), s["invert_iters"]], outputs=[apparent, clamped], device=self.device)
        return apparent, clamped

    def describe(self) -> dict[str, Any]:
        """The resolved operating point, for prints and run records."""
        c = self.config
        return {"lens": c.lens, "band_um": [c.band_m[0] * 1e6, c.band_m[1] * 1e6], "array": [c.width, c.height], "f_number": c.f_number, "transmission": c.transmission,
                "optics_gain": c.optics_gain, "mtf_nyquist": c.mtf_nyquist, "psf_sigma_px": self.psf_sigma_px, "time_constant_s": c.time_constant_s,
                "frame_rate_hz": c.frame_rate_hz, "lag_alpha": self.alpha, "netd_grade": c.netd_grade, "netd_f1_k": c.netd_f1_k, "netd_lens_k": c.netd_lens_k,
                "reference_temperature_k": c.reference_temperature_k, "focus_distance_m": c.focus_distance_m, "coc_m": c.coc_m, "slope_ref_w_m2_sr_k": self.slope_ref, "sigma_focal_w_m2_sr": self.sigma,
                "noise_terms": self.noise, "device": str(self.device), "device_name": getattr(self.device, "name", ""), **{f"knob_{k}": v for k, v in self.settings.items()}}


def camera_frame(sensor: LwirSensor, rendered: Any, range_m: float | None, noise: Any = True) -> dict[str, Any]:
    """The camera chain on the output of dtlib.lwir.render, either its (radiance, first_face, unknown) tuple or the radiance alone, at the frame's target range; the unknown-temperature share rides along unchanged."""
    radiance, unknown = (rendered[0], rendered[2]) if isinstance(rendered, tuple) else (rendered, None)
    out = sensor.step_radiance(radiance, noise=noise, range_m=range_m)
    if unknown is not None:
        unk = np.asarray(unknown, dtype=np.float64).reshape(sensor.config.height, sensor.config.width)
        out.update({"unknown_fraction": unk, "unknown_fraction_max": float(unk.max()), "unknown_pixels": int(np.count_nonzero(unk))})
    return out
