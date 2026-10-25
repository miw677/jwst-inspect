"""Map the Raster's mesh labels to the Group 2 family IDs that the RTX component GT uses.

The family table itself lives in interface.group2.component_gt (numpy only, no Isaac imports), so Raster masks and
RT/PT ground truth share one owner. A mesh's own semantics:labels:class value is a fine label; the extractor writes
'UNLABELLED' for meshes without one (all Inspector meshes, whose labels sit on ancestor prims), and those pixels
become IGNORE_ID exactly as unlabelled pixels do in the RTX GT. Any other label must be a known fine label.
"""
from __future__ import annotations

import numpy as np

from interface.group2.component_gt import FAMILY_IDS, FINE_TO_FAMILY, IGNORE_ID


UNLABELLED = ("UNLABELLED", "unlabelled")


def family_id(label: str) -> int:
    """Return the uint8 family ID of one mesh label: a family 1-9, or IGNORE_ID for an unlabelled mesh."""
    if label in UNLABELLED:
        return IGNORE_ID
    if label not in FINE_TO_FAMILY:
        raise ValueError(f"Unmapped Raster mesh label: {label}")
    return FAMILY_IDS[FINE_TO_FAMILY[label]]


def class_family_lut(classes: dict[str, int]) -> np.ndarray:
    """Return a uint8 lookup from the extractor's 1-based class IDs to family IDs; index 0 is background (0)."""
    ids = list(classes.values())
    if any(type(value) is not int or value <= 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Raster class table must hold unique positive class IDs")
    lut = np.zeros(max(ids, default=0) + 1, dtype=np.uint8)
    for label, class_id in classes.items():
        lut[class_id] = family_id(label)
    return lut
