"""Host-side material-id map for a captured view: renderer instance ids resolve to USD prim paths, then to the material each prim binds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np  # id buffer relabelling
from pxr import Usd, UsdShade  # host-side stage open and bound-material resolution

BACKGROUND_NAME = "background"
UNBOUND_NAME = "unbound"
# Replicator leaves pixels no prim covers at instance id 0; every other id must resolve through idToLabels.
BACKGROUND_ID = 0


def bound_materials(stage_path: Path, prim_paths: list[str]) -> dict[str, str]:
    """Resolve the bound material name per prim path from the composed stage; a prim with no binding reads as unbound."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    names: dict[str, str] = {}
    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError(f"renderer instance path {path!r} is not a prim in {stage_path}; the capture and the stage disagree")
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        names[path] = material.GetPrim().GetName() if material else UNBOUND_NAME
    return names


def view_material_map(stage_path: Path, ids: np.ndarray, id_to_labels: dict[Any, Any]) -> dict[str, Any]:
    """Turn one view's instance-id buffer into a material index image plus its name table, background at index 0."""
    id_array = np.asarray(ids)
    if id_array.ndim == 3:
        id_array = id_array[..., 0]
    if id_array.ndim != 2:
        raise ValueError(f"expected a 2-d instance id buffer, got shape {id_array.shape}")
    id_to_path = {int(key): str(value) for key, value in id_to_labels.items()}
    present, inverse = np.unique(id_array, return_inverse=True)
    present_ids = [int(value) for value in present.tolist()]
    unmapped = [i for i in present_ids if i != BACKGROUND_ID and i not in id_to_path]
    if unmapped:
        raise ValueError(f"instance ids {unmapped} are in the buffer but not in idToLabels; the capture labels are incomplete")
    material_of_path = bound_materials(stage_path, sorted({id_to_path[i] for i in present_ids if i != BACKGROUND_ID}))
    names = [BACKGROUND_NAME, *sorted(set(material_of_path.values()))]
    index_of_name = {name: i for i, name in enumerate(names)}
    index_of_id = np.array([0 if i == BACKGROUND_ID else index_of_name[material_of_path[id_to_path[i]]] for i in present_ids], dtype=np.int32)
    index = index_of_id[inverse].reshape(id_array.shape)
    counts = np.bincount(index.ravel(), minlength=len(names))
    print(f"[MATERIAL map] stage={Path(stage_path).name} ids={len(present_ids)} prims={len(material_of_path)} materials={len(names) - 1} background_px={int(counts[0]):,}", flush=True)
    return {
        "index": index,
        "names": names,
        "pixels_per_material": {name: int(counts[i]) for i, name in enumerate(names)},
        "prims_resolved": len(material_of_path),
        "materials_bound": len({n for n in material_of_path.values() if n != UNBOUND_NAME}),
        "stage": str(stage_path),
    }
