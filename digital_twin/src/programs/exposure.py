"""Camera exposure control for the RTX path tracer: declared settings, applied and read back, bracketed on the subject, probed for response.

Everything here runs inside Kit except the pure helpers; carb is imported inside the functions that need it so the
module imports on the host for tests and for the contract builder.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from programs.imagestats import BLACK_LEVEL, CLIP_LEVEL, band_choice, exposure_metrics

# Combo order of /rtx/post/tonemap/op in omni.rtx.settings.core 0.7.1 post_widgets.py.
TONEMAP_OPS = ("Clamp", "Linear (Off)", "Reinhard", "Modified Reinhard", "HejlHableAlu", "HableUc2", "Aces", "Iray")
TONEMAP_PREFIX = "/rtx/post/tonemap"
DEFAULTS_PREFIX = "/rtx-defaults"
LIVE_PREFIX = "/rtx"
HISTOGRAM_ENABLED_PATH = "/rtx/post/histogram/enabled"
DENOISER_ENABLED_PATH = "/rtx/pathtracing/optixDenoiser/enabled"
RENDERMODE_PATH = "/rtx/rendermode"
STAGE_EXPOSURE_ATTRS = {
    "exposure_time_s": "dt:exposure:time",
    "film_iso": "dt:exposure:iso",
    "f_number": "dt:exposure:fNumber",
    "tonemap_op": "dt:exposure:tonemapOp",
    "responsivity": "dt:exposure:responsivity",
    "srgb_to_gamma": "dt:exposure:srgbToGamma",
}
CONFLICTING_STAGE_KEY_PREFIXES = ("rtx:post:tonemap", "rtx:post:histogram")
# RTX ships exposureTime at 0.02 s; the dataclass default mirrors it so a bare ExposureSettings() is the renderer's own.
RTX_DEFAULT_EXPOSURE_TIME_S = 0.02
FLOAT_TOLERANCE = 1e-6

RenderFn = Callable[[int], tuple[np.ndarray, np.ndarray]]
StepFn = Callable[[], None]


def defaults_path(path: str) -> str:
    """The /rtx-defaults twin of a /rtx setting path; a stage open re-applies defaults over the live branch."""
    if not path.startswith(LIVE_PREFIX + "/"):
        raise ValueError(f"{path!r} is not under {LIVE_PREFIX}")
    return DEFAULTS_PREFIX + path[len(LIVE_PREFIX):]


class ExposureError(RuntimeError):
    """Raised when the renderer does not hold the exposure that was declared, or auto exposure is on."""


@dataclass(frozen=True)
class ExposureSettings:
    """The six tonemap settings that decide how radiance becomes the eight-bit frame."""

    tonemap_op: int = 1
    film_iso: float = 100.0
    f_number: float = 5.0
    responsivity: float = 1.0
    srgb_to_gamma: bool = True
    exposure_time_s: float = RTX_DEFAULT_EXPOSURE_TIME_S

    def __post_init__(self) -> None:
        if not 0 <= int(self.tonemap_op) < len(TONEMAP_OPS):
            raise ValueError(f"tonemap_op must index {TONEMAP_OPS}, got {self.tonemap_op}")
        for name in ("film_iso", "f_number", "responsivity", "exposure_time_s"):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

    @property
    def tonemap_op_name(self) -> str:
        return TONEMAP_OPS[int(self.tonemap_op)]

    def carb_items(self) -> list[tuple[str, Any]]:
        """The settings as (path, value) on the live /rtx branch, typed the way carb returns them."""
        return [
            (f"{TONEMAP_PREFIX}/op", int(self.tonemap_op)),
            (f"{TONEMAP_PREFIX}/filmIso", float(self.film_iso)),
            (f"{TONEMAP_PREFIX}/fNumber", float(self.f_number)),
            (f"{TONEMAP_PREFIX}/responsivity", float(self.responsivity)),
            (f"{TONEMAP_PREFIX}/enableSrgbToGamma", bool(self.srgb_to_gamma)),
            (f"{TONEMAP_PREFIX}/exposureTime", float(self.exposure_time_s)),
        ]

    def extra_args(self) -> list[str]:
        """Kit command-line settings for both /rtx and /rtx-defaults, so a stage open cannot reset them."""
        args = []
        for path, value in self.carb_items():
            rendered = str(value).lower() if isinstance(value, bool) else repr(value)
            args.append(f"--{path}={rendered}")
            args.append(f"--{defaults_path(path)}={rendered}")
        return args

    def with_time(self, exposure_time_s: float) -> ExposureSettings:
        return replace(self, exposure_time_s=float(exposure_time_s))

    def ev_rel(self, base: ExposureSettings) -> float:
        """Stops relative to a base: positive means brighter."""
        ratio = (self.exposure_time_s / base.exposure_time_s) * (self.film_iso / base.film_iso) * (self.responsivity / base.responsivity) * (base.f_number**2 / self.f_number**2)
        return math.log2(ratio)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tonemap_op_name"] = self.tonemap_op_name
        return payload


def _differs(held: Any, declared: Any) -> bool:
    """Compare a readback against a declared value by kind, the same way kit_app does at startup."""
    if isinstance(declared, bool) or isinstance(held, bool):
        return bool(held) != bool(declared)
    if isinstance(declared, int | float) and isinstance(held, int | float):
        return abs(float(held) - float(declared)) > FLOAT_TOLERANCE
    return str(held) != str(declared)


def readback() -> dict[str, Any]:
    """The six tonemap settings plus the auto-exposure switch as Kit holds them now."""
    import carb.settings

    settings = carb.settings.get_settings()
    paths = [path for path, _ in ExposureSettings().carb_items()]
    held = {path: settings.get(path) for path in paths}
    held[HISTOGRAM_ENABLED_PATH] = settings.get(HISTOGRAM_ENABLED_PATH)
    return held


def render_settings_readback() -> dict[str, Any]:
    """Tonemap, auto-exposure, denoiser and render mode as held, for the startup report."""
    held = readback()
    import carb.settings

    settings = carb.settings.get_settings()
    held[DENOISER_ENABLED_PATH] = settings.get(DENOISER_ENABLED_PATH)
    held[RENDERMODE_PATH] = settings.get(RENDERMODE_PATH)
    return held


def _set_typed(settings: Any, path: str, value: Any) -> None:
    if isinstance(value, bool):
        settings.set_bool(path, value)
    elif isinstance(value, int):
        settings.set_int(path, value)
    elif isinstance(value, float):
        settings.set_float(path, value)
    else:
        settings.set(path, value)


def apply(exposure: ExposureSettings) -> dict[str, Any]:
    """Write every setting on /rtx and /rtx-defaults, read back, and raise on any drift or on auto exposure."""
    import carb.settings

    settings = carb.settings.get_settings()
    for path, value in exposure.carb_items():
        _set_typed(settings, path, value)
        _set_typed(settings, defaults_path(path), value)
    held = readback()
    mismatches = [f"{path} holds {held.get(path)!r} against {value!r}" for path, value in exposure.carb_items() if _differs(held.get(path), value)]
    if held.get(HISTOGRAM_ENABLED_PATH) is True:
        mismatches.append(f"{HISTOGRAM_ENABLED_PATH} holds True: auto exposure would override the declared exposure")
    if mismatches:
        raise ExposureError("exposure not held by the renderer: " + "; ".join(mismatches))
    return held


def readback_matches(exposure: ExposureSettings, held: dict[str, Any]) -> bool:
    return not any(_differs(held.get(path), value) for path, value in exposure.carb_items()) and held.get(HISTOGRAM_ENABLED_PATH) is not True


def set_time(exposure_time_s: float, settle_steps: int, step_fn: StepFn) -> float:
    """Change only the exposure time on both branches and take settle steps so the next frame sees it."""
    import carb.settings

    if exposure_time_s <= 0:
        raise ValueError(f"exposure_time_s must be positive, got {exposure_time_s}")
    settings = carb.settings.get_settings()
    settings.set_float(f"{TONEMAP_PREFIX}/exposureTime", float(exposure_time_s))
    settings.set_float(defaults_path(f"{TONEMAP_PREFIX}/exposureTime"), float(exposure_time_s))
    for _ in range(int(settle_steps)):
        step_fn()
    held = float(settings.get(f"{TONEMAP_PREFIX}/exposureTime"))
    if _differs(held, float(exposure_time_s)):
        raise ExposureError(f"{TONEMAP_PREFIX}/exposureTime holds {held!r} after setting {exposure_time_s!r}")
    return held


def probe(
    render_fn: RenderFn,
    stops: float,
    *,
    total_spp: int,
    background_cut_m: float,
    settle_steps: int,
    step_fn: StepFn,
    min_drop_fraction: float = 0.1,
) -> dict[str, Any]:
    """Render at the held time and at stops below it; the subject median must drop unless both frames are saturated or black."""
    import carb.settings

    settings = carb.settings.get_settings()
    t_a = float(settings.get(f"{TONEMAP_PREFIX}/exposureTime"))
    t_b = t_a / (2.0 ** float(stops))
    rgb_a, depth_a = render_fn(total_spp)
    metrics_a = exposure_metrics(rgb_a, depth_a, background_cut_m)
    median_a = metrics_a["median"]
    set_time(t_b, settle_steps, step_fn)
    rgb_b, depth_b = render_fn(total_spp)
    metrics_b = exposure_metrics(rgb_b, depth_b, background_cut_m)
    median_b = metrics_b["median"]
    set_time(t_a, settle_steps, step_fn)
    frame_a = {"shape": list(rgb_a.shape), "max": int(rgb_a[..., :3].max()) if rgb_a.size else None, "finite_depth_fraction": float(np.isfinite(depth_a).mean()) if depth_a.size else None, "depth_min": float(np.nanmin(depth_a[np.isfinite(depth_a)])) if depth_a.size and np.isfinite(depth_a).any() else None}
    both_saturated = median_a >= CLIP_LEVEL and median_b >= CLIP_LEVEL
    both_black = median_a <= BLACK_LEVEL and median_b <= BLACK_LEVEL
    inconclusive = both_saturated or both_black
    responded = (not inconclusive) and median_b < median_a * (1.0 - float(min_drop_fraction))
    result = {
        "performed": True,
        "stops": float(stops),
        "t_a": t_a,
        "t_b": t_b,
        "median_a": median_a,
        "median_b": median_b,
        "subject_fraction_a": metrics_a["subject_fraction"],
        "subject_fraction_b": metrics_b["subject_fraction"],
        "mean_a": metrics_a["mean"],
        "mean_b": metrics_b["mean"],
        "frame_a": frame_a,
        "background_cut_m": float(background_cut_m),
        "responded": bool(responded),
        "inconclusive": bool(inconclusive),
        "total_spp": int(total_spp),
        "min_drop_fraction": float(min_drop_fraction),
    }
    print(f"[EXPOSURE probe] t_a={t_a:.4g} t_b={t_b:.4g} median_a={median_a:.4f} median_b={median_b:.4f} subject_a={metrics_a['subject_fraction']:.3f} frame_max_a={frame_a['max']} depth_finite_a={frame_a['finite_depth_fraction']} cut_m={background_cut_m:.3g} responded={responded} inconclusive={inconclusive}", flush=True)
    return result


def run_ladder(
    render_fn: RenderFn,
    ladder_s: list[float],
    band: tuple[float, float],
    target_median: float,
    clipped_max: float,
    subject_min_fraction: float,
    background_cut_m: float,
    ladder_spp: int,
    settle_steps: int,
    step_fn: StepFn,
) -> dict[str, Any]:
    """Bracket exposure time down the ladder on the subject and choose the in-band point closest to the target."""
    if not ladder_s:
        raise ValueError("the exposure ladder has no points")
    print(f"[EXPOSURE ladder start] points={len(ladder_s)} max_s={max(ladder_s):.4g} min_s={min(ladder_s):.4g} spp={ladder_spp} band={band} target={target_median}", flush=True)
    points: list[dict[str, Any]] = []
    for index, exposure_time_s in enumerate(ladder_s, start=1):
        set_time(exposure_time_s, settle_steps, step_fn)
        rgb, depth = render_fn(ladder_spp)
        metrics = exposure_metrics(rgb, depth, background_cut_m)
        point = {"index": index, "exposure_time_s": float(exposure_time_s), "ladder_spp": int(ladder_spp), **metrics}
        points.append(point)
        print(f"[EXPOSURE ladder step] point={index}/{len(ladder_s)} t={exposure_time_s:.4g} median={metrics['median']:.4f} clipped={metrics['clipped_fraction']:.3f} subject={metrics['subject_fraction']:.3f}", flush=True)
    choice = band_choice(points, band, target_median, clipped_max, subject_min_fraction)
    result = {
        "points": points,
        "chosen": choice["chosen"],
        "reached_band": choice["reached_band"],
        "reason": choice["reason"],
        "band": [float(band[0]), float(band[1])],
        "target_median": float(target_median),
        "clipped_max": float(clipped_max),
        "subject_min_fraction": float(subject_min_fraction),
        "background_cut_m": float(background_cut_m),
        "ladder_spp": int(ladder_spp),
    }
    chosen_t = choice["chosen"]["exposure_time_s"] if choice["chosen"] else None
    print(f"[EXPOSURE ladder done] status={'MEASURED' if choice['reached_band'] else 'FAILED'} reached_band={choice['reached_band']} chosen_t={chosen_t} reason={choice['reason']}", flush=True)
    return result


def stage_exposure(stage: Any, prim_path: str = "/World/Environment") -> ExposureSettings:
    """Read the calibrated exposure a stage carries as dt:exposure:* attributes; all six must be present."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise ExposureError(f"no prim at {prim_path} to read dt:exposure:* from")
    values: dict[str, Any] = {}
    missing: list[str] = []
    for field, attr_name in STAGE_EXPOSURE_ATTRS.items():
        attr = prim.GetAttribute(attr_name)
        if not attr or not attr.HasAuthoredValue():
            missing.append(attr_name)
            continue
        values[field] = attr.Get()
    if missing:
        raise ExposureError(f"{prim_path} carries {len(values)}/{len(STAGE_EXPOSURE_ATTRS)} exposure attributes; missing {', '.join(missing)}")
    return ExposureSettings(
        tonemap_op=int(values["tonemap_op"]),
        film_iso=float(values["film_iso"]),
        f_number=float(values["f_number"]),
        responsivity=float(values["responsivity"]),
        srgb_to_gamma=bool(values["srgb_to_gamma"]),
        exposure_time_s=float(values["exposure_time_s"]),
    )


def check_stage_render_settings(stage: Any) -> list[str]:
    """Keys in the root layer's renderSettings that would fight the declared tonemap or auto-exposure settings."""
    custom = stage.GetRootLayer().customLayerData
    render_settings = custom.get("renderSettings", {}) if custom else {}
    try:
        keys = list(render_settings.keys())
    except AttributeError:
        return []
    return sorted(str(key) for key in keys if str(key).startswith(CONFLICTING_STAGE_KEY_PREFIXES))
