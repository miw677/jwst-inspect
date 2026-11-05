"""Decode complete numeric coordinates without casting provider range bounds to packed integers."""

import numpy as np


def decode_coordinate(variable):
    if variable.ndim != 1 or getattr(variable, "_Unsigned", "false") != "false":
        raise ValueError("coordinate requires review of dimensions or unsigned packing")
    variable.set_auto_maskandscale(False)
    raw = np.asarray(variable[:], dtype=np.float64)
    invalid = ~np.isfinite(raw)
    for name in ("_FillValue", "missing_value"):
        if name in variable.ncattrs():
            invalid |= np.isin(raw, np.atleast_1d(variable.getncattr(name)))
    bounds = getattr(variable, "valid_range", [getattr(variable, "valid_min", None), getattr(variable, "valid_max", None)])
    if bounds[0] is not None:
        invalid |= raw < float(bounds[0])
    if bounds[1] is not None:
        invalid |= raw > float(bounds[1])
    result = raw * getattr(variable, "scale_factor", 1.0) + getattr(variable, "add_offset", 0.0)
    if np.any(invalid) or not np.all(np.isfinite(result)):
        raise ValueError(f"coordinate contains missing or invalid values: {variable.name}")
    return result
