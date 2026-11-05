"""Build the Kit application contract the container programs start against, with the exposure declared on both branches and read back."""

from __future__ import annotations

from typing import Any

from programs.exposure import DENOISER_ENABLED_PATH, HISTOGRAM_ENABLED_PATH, RENDERMODE_PATH, ExposureSettings, defaults_path

RENDERER = "PathTracing"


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
) -> dict[str, Any]:
    """Return the contract dict: launch settings on the command line and the same values declared for the startup readback."""
    if not isinstance(denoiser, bool):
        raise TypeError(f"denoiser must be a bool, got {type(denoiser).__name__}")
    if not experience:
        raise ValueError("experience (the .kit file path) must be set")
    settings_expected: list[dict[str, Any]] = [{"path": RENDERMODE_PATH, "value": RENDERER}]
    settings_expected.extend({"path": path, "value": value} for path, value in exposure.carb_items())
    settings_expected.append({"path": HISTOGRAM_ENABLED_PATH, "value": False})
    settings_expected.append({"path": DENOISER_ENABLED_PATH, "value": denoiser})
    for extra in settings_expected_extra:
        if set(extra) != {"path", "value"}:
            raise ValueError(f"settings_expected_extra entries need exactly path and value, got {sorted(extra)}")
        settings_expected.append({"path": str(extra["path"]), "value": extra["value"]})
    extra_args = [*exposure.extra_args(), f"--{HISTOGRAM_ENABLED_PATH}=false", f"--{defaults_path(HISTOGRAM_ENABLED_PATH)}=false"]
    contract: dict[str, Any] = {
        "experience": experience,
        "required_extensions": list(dict.fromkeys(required)),
        "optional_extensions": list(dict.fromkeys(optional)),
        "extension_folders": list(extension_folders),
        "launch": {"renderer": RENDERER, "denoiser": denoiser, "extra_args": extra_args},
        "settings_expected": settings_expected,
        "exposure": exposure.as_dict(),
        "denoiser": denoiser,
    }
    if stage_settle_updates is not None:
        contract["stage_settle_updates"] = int(stage_settle_updates)
    if samples_per_pixel_per_frame is not None:
        contract["samples_per_pixel_per_frame"] = int(samples_per_pixel_per_frame)
    return contract
