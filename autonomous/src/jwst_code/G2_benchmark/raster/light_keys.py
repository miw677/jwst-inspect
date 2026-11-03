"""Name each L0 light of a capture scene by its light key: the one owner of the light prim path -> key mapping.

The RTX calibration names its single-light cases by these keys, the Raster renders light subsets by them and the
light fit reports per key: 'dome', 'sun', the six InspectionFill distant lights 'fill_pos_x' ... 'fill_neg_z' and the
four Inspector floodlights 'lamp_left_top' ... 'lamp_right_bottom'. A path is matched by its suffix below the
Environment or Inspector root, so one key names the same light in the capture manifest, the flattened source scene and
the Raster material stage. Plain Python: no numpy, Isaac or pxr.
"""
from __future__ import annotations

from collections.abc import Iterable


# ========================================================================================================
# KEYS: THE 12 L0 LIGHTS IN RTX CASE ORDER
# ========================================================================================================
LIGHT_ROLES = (
    ("dome", "/Environment/StarDome"),
    ("sun", "/Environment/Sun"),
    ("fill_pos_x", "/Environment/InspectionFillPositiveX"),
    ("fill_neg_x", "/Environment/InspectionFillNegativeX"),
    ("fill_pos_y", "/Environment/InspectionFillPositiveY"),
    ("fill_neg_y", "/Environment/InspectionFillNegativeY"),
    ("fill_pos_z", "/Environment/InspectionFillPositiveZ"),
    ("fill_neg_z", "/Environment/InspectionFillNegativeZ"),
    ("lamp_left_top", "/LeftArmPivot/Arm/Floodlights/Top/Pan/Tilt/Light"),
    ("lamp_left_bottom", "/LeftArmPivot/Arm/Floodlights/Bottom/Pan/Tilt/Light"),
    ("lamp_right_top", "/RightArmPivot/Arm/Floodlights/Top/Pan/Tilt/Light"),
    ("lamp_right_bottom", "/RightArmPivot/Arm/Floodlights/Bottom/Pan/Tilt/Light"),
)
LIGHT_KEYS = tuple(key for key, _ in LIGHT_ROLES)
FILL_KEYS = tuple(key for key in LIGHT_KEYS if key.startswith("fill_"))
LAMP_KEYS = tuple(key for key in LIGHT_KEYS if key.startswith("lamp_"))


# ========================================================================================================
# MAPPING: ONE PATH, A COMPLETE LIGHT SET, A REQUESTED SUBSET
# ========================================================================================================
def light_key(path: str) -> str | None:
    """Return the key of one light prim path, or None for a path that is not an L0 light."""
    keys = [key for key, suffix in LIGHT_ROLES if str(path).endswith(suffix)]
    return keys[0] if len(keys) == 1 else None


def light_paths_by_key(paths: Iterable[str]) -> dict[str, str]:
    """Name every path of a complete L0 light set by its key; refuse unknown, duplicate or missing lights."""
    found: dict[str, str] = {}
    for path in paths:
        key = light_key(path)
        if key is None or key in found:
            raise ValueError(f"Unexpected or duplicate L0 light: {path}")
        found[key] = path
    missing = [key for key in LIGHT_KEYS if key not in found]
    if missing:
        raise ValueError(f"L0 lights missing: {missing}")
    return {key: found[key] for key in LIGHT_KEYS}


def require_keys(keys: Iterable[str]) -> tuple[str, ...]:
    """Return requested light keys as a tuple; refuse an empty request, a repeated key or an unknown key."""
    requested = tuple(keys)
    unknown = [key for key in requested if key not in LIGHT_KEYS]
    if unknown:
        raise ValueError(f"Unknown light keys {unknown}; choose from {', '.join(LIGHT_KEYS)}")
    if not requested or len(set(requested)) != len(requested):
        raise ValueError(f"Light keys must be one or more distinct keys: {list(requested)}")
    return requested


def select_light_paths(keys: Iterable[str], paths: Iterable[str]) -> dict[str, str]:
    """Return {key: path} in request order for the requested keys among the given light paths.

    Refuses unknown or repeated keys and a key that matches none or more than one of the paths.
    """
    requested = require_keys(keys)
    available = list(paths)
    selected = {}
    for key in requested:
        matches = [path for path in available if light_key(path) == key]
        if len(matches) != 1:
            raise ValueError(f"Light {key} matches {len(matches)} of the available lights {available}")
        selected[key] = matches[0]
    return selected
