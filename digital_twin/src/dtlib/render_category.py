"""Shared vocabulary for classifying captured renders."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Final, Literal

RenderCategory = Literal["mission_physics", "controlled_variation", "presentation"]
RENDER_CATEGORIES: Final[tuple[RenderCategory, ...]] = (
    "mission_physics",
    "controlled_variation",
    "presentation",
)
DEFAULT_RENDER_CATEGORY: Final[RenderCategory] = "presentation"
MISSION_PHYSICS_RENDER_CATEGORY: Final[RenderCategory] = "mission_physics"
# the one prim a presentation gallery fill is authored at, by the capture program alone
GALLERY_FILL_PRIM: Final[str] = "/World/PresentationGalleryFill"


def validate_render_category(value: str) -> RenderCategory:
    """Return an allowed render category or fail before capture starts."""
    if value == "mission_physics":
        return value
    if value == "controlled_variation":
        return value
    if value == "presentation":
        return value
    raise ValueError(f"render_category must be one of {RENDER_CATEGORIES}, got {value!r}")


def validate_mission_physics_sidecar(sidecar: Mapping[str, object], lighting_presets: Mapping[str, object] | None = None) -> None:
    """Reject presentation lighting, sun variants, and per-view exposure in mission samples; with the target's lighting presets, also any variant a non-mission preset declares."""
    category = sidecar.get("render_category")
    if not isinstance(category, str) or validate_render_category(category) != MISSION_PHYSICS_RENDER_CATEGORY:
        raise ValueError(f"mission sample requires render_category={MISSION_PHYSICS_RENDER_CATEGORY!r}, got {category!r}")

    if "gallery_fill_intensity" not in sidecar:
        raise ValueError("mission sample sidecar is missing gallery_fill_intensity")
    fill_intensity = sidecar["gallery_fill_intensity"]
    if isinstance(fill_intensity, bool) or not isinstance(fill_intensity, int | float) or not math.isfinite(fill_intensity) or fill_intensity < 0:
        raise ValueError(f"mission sample sidecar has invalid gallery_fill_intensity {fill_intensity!r}")
    if fill_intensity > 0:
        raise ValueError(f"mission sample cannot contain gallery fill (intensity {fill_intensity:g})")

    variant = sidecar.get("variant")
    variant_set = variant.get("set", "") if isinstance(variant, Mapping) else variant
    if variant is not None and "sun" in str(variant_set).casefold():
        raise ValueError(f"mission sample cannot contain a sun variant: {variant!r}")
    if variant is not None and lighting_presets is not None:
        reason = non_mission_variant(variant, lighting_presets)
        if reason:
            raise ValueError(f"mission sample cannot contain {reason}: {variant!r}")

    if "view_exposure_override" not in sidecar:
        raise ValueError("mission sample sidecar is missing view_exposure_override")
    if sidecar["view_exposure_override"] is not None:
        raise ValueError(f"mission sample cannot contain per-view exposure: {sidecar['view_exposure_override']!r}")
    exposure = sidecar.get("exposure")
    if not isinstance(exposure, Mapping) or exposure.get("scope") != "set":
        raise ValueError("mission sample requires exposure scope 'set', not per-view exposure")


def non_mission_variant(variant: object, lighting_presets: Mapping[str, object]) -> str | None:
    """Why a lighting variant is not mission physics under the target's declared presets, or None when it is."""
    selection = variant.get("selection") if isinstance(variant, Mapping) else None
    variant_set = variant.get("set") if isinstance(variant, Mapping) else variant
    presets = lighting_presets.get("presets") or {}
    presentation = lighting_presets.get("presentation_presets") or {}
    for name, entry in presentation.items():
        if isinstance(entry, Mapping) and entry.get("variant_set") and entry["variant_set"] == variant_set:
            return f"the variant set of presentation preset {name!r}"
    entry = presets.get(selection) if isinstance(presets, Mapping) else None
    if isinstance(entry, Mapping) and entry.get("category") != MISSION_PHYSICS_RENDER_CATEGORY:
        return f"preset {selection!r}, declared {entry.get('category')!r}"
    return None
