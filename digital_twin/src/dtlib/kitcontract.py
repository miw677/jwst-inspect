"""Build the Kit application contract the container programs start against, with the exposure declared on both branches and read back."""

from __future__ import annotations

from typing import Any

from programs.exposure import DENOISER_ENABLED_PATH, HISTOGRAM_ENABLED_PATH, LIVE_PREFIX, RENDERMODE_PATH, ExposureSettings, defaults_path

# The reference lane. Verified on every retained sidecar and never a knob: the comparison's slow side is fixed.
RENDERER = "PathTracing"
REFERENCE_RENDERER = RENDERER
# The fast lane a contract records when its caller names none. RTX Real-Time is held once the build is told to offer
# it, measured on 2026-09-25: with the flag absent or false the live branch reports RealTimePathTracing. A stage that
# pairs lanes passes its own lane knob (DT_PAIRED_FAST_RENDER_MODE in paired_render_v1), so a sidecar's label is the
# lane that stage rendered and never an environment variable read at import.
FAST_RENDER_MODE = "RaytracedLighting"
RT_MODE_ENABLED_PATH = "/persistent/rtx/modes/rt/enabled"
# Modes this build only offers when a launch flag says so; declared for the caller rather than left to be discovered.
MODE_LAUNCH_SETTINGS = {"RaytracedLighting": {RT_MODE_ENABLED_PATH: True}}
MULTI_GPU_PATH = "/renderer/multiGpu/enabled"
TRANSIENT_PREFIX = "/rtx-transient/"


def build(
    *,
    exposure: ExposureSettings,
    denoiser: bool,
    experience: str,
    required: tuple[str, ...] = ("omni.replicator.core",),
    optional: tuple[str, ...] = (),
    extension_folders: tuple[str, ...] = (),
    settings_expected_extra: tuple[dict[str, Any], ...] = (),
    stage_settle_updates: int | None = None,
    samples_per_pixel_per_frame: int | None = None,
    launch_settings: dict[str, Any] | None = None,
    renderer: str = REFERENCE_RENDERER,
    fast_render_mode: str = FAST_RENDER_MODE,
    launch_config: dict[str, Any] | None = None,
    readback_paths: tuple[str, ...] = (),
    lane: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the contract dict: launch settings on the command line and the same values declared for the startup readback."""
    if not isinstance(denoiser, bool):
        raise TypeError(f"denoiser must be a bool, got {type(denoiser).__name__}")
    if not experience:
        raise ValueError("experience (the .kit file path) must be set")
    if not renderer:
        raise ValueError("renderer must name a render mode; the lane a frame was rendered in is what every sidecar records")
    settings_expected: list[dict[str, Any]] = [{"path": MULTI_GPU_PATH, "value": False}]
    settings_expected.extend({"path": path, "value": value} for path, value in exposure.carb_items())
    settings_expected.append({"path": HISTOGRAM_ENABLED_PATH, "value": False})
    settings_expected.append({"path": DENOISER_ENABLED_PATH, "value": denoiser})
    for extra in settings_expected_extra:
        if set(extra) != {"path", "value"}:
            raise ValueError(f"settings_expected_extra entries need exactly path and value, got {sorted(extra)}")
        settings_expected.append({"path": str(extra["path"]), "value": extra["value"]})
    extra_args = [*exposure.extra_args(), f"--{HISTOGRAM_ENABLED_PATH}=false", f"--{defaults_path(HISTOGRAM_ENABLED_PATH)}=false"]
    # the lane travels the same both-branch path as every other declared setting, and carries whatever flag this
    # build needs before it will offer that lane; an explicit launch_settings entry from the caller still wins
    declared = {RENDERMODE_PATH: renderer, **MODE_LAUNCH_SETTINGS.get(renderer, {}), **dict(launch_settings or {})}
    for path, value in declared.items():
        # a stage open re-applies /rtx-defaults over /rtx, so each renderer setting is written to both branches;
        # /rtx-transient has no defaults twin, and a setting outside /rtx (a /persistent branch, say) has none either
        text = str(value).lower() if isinstance(value, bool) else str(value)
        extra_args.append(f"--{path}={text}")
        if path.startswith(f"{LIVE_PREFIX}/") and not path.startswith(TRANSIENT_PREFIX):
            extra_args.append(f"--{defaults_path(path)}={text}")
        settings_expected.append({"path": path, "value": value})
    launch: dict[str, Any] = {"renderer": renderer, "denoiser": denoiser, "extra_args": extra_args}
    # SimulationApp configuration keys (anti_aliasing, for one) are applied by the launcher after the command line,
    # so a lane that needs one declares it here; the reserved keys stay the contract's own
    reserved = set(launch) | {"headless", "multi_gpu", "max_gpu_count", "samples_per_pixel_per_frame"}
    clashing = sorted(set(launch_config or {}) & reserved)
    if clashing:
        raise ValueError(f"launch_config may not override the contract's own launch keys {clashing}")
    launch.update(dict(launch_config or {}))
    contract: dict[str, Any] = {
        "experience": experience,
        "required_extensions": list(dict.fromkeys(required)),
        "optional_extensions": list(dict.fromkeys(optional)),
        "extension_folders": list(extension_folders),
        "launch": launch,
        "readback_paths": list(dict.fromkeys(readback_paths)),
        "lane": dict(lane or {}),
        "fast_render_mode": fast_render_mode,
        "reference_renderer": REFERENCE_RENDERER,
        "settings_expected": settings_expected,
        "exposure": exposure.as_dict(),
        "denoiser": denoiser,
        "launch_settings": declared,
    }
    if stage_settle_updates is not None:
        contract["stage_settle_updates"] = int(stage_settle_updates)
    if samples_per_pixel_per_frame is not None:
        contract["samples_per_pixel_per_frame"] = int(samples_per_pixel_per_frame)
    return contract
