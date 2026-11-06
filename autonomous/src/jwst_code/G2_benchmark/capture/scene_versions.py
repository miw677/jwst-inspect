"""Group 1's later scene versions as changes to a capture's flattened scene (v2, which the team's asset lock pinned when
the captures were made), read from each version's DERIVATION.json: v3 tags the measured materials' MDL detail-normal
image inputs colorSpace raw (RTX had read them as sRGB); v4, derived from v3, also rebinds the silver-MLI blanket
parts to black Kapton MLI. Published paths are matched by their suffix under the capture's own root, and every match
must be unique; a part bound to anything but what the record says it changes from is refused.

One owner for both renderers: raster.scene_version_check applies the changes to its RTX session, and
capture.material_stage --scene-version to the Raster's material stage, so a Raster frame and an RTX frame of the same
version see the same scene.
"""
from __future__ import annotations

import json
from pathlib import Path

from G2_benchmark.capture.source_index import file_sha256

SCENES = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions")
# Each version's derivations on top of the captures' v2, in order.
DERIVATIONS = {"v2": (), "v3": ("v3",), "v4": ("v3", "v4")}


def corrections(version: str, scenes=SCENES) -> dict:
    """The changes that turn v2 into version: tagged inputs and rebinds, with the derivation files they came from."""
    if version not in DERIVATIONS:
        raise ValueError(f"Unknown scene version {version!r}; expected one of {sorted(DERIVATIONS)}")
    tagged, rebinds, sources = [], [], []
    for name in DERIVATIONS[version]:
        path = Path(scenes) / name / "DERIVATION.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        tagged += record.get("tagged_inputs", [])
        rebinds += record.get("corrections", [])
        sources.append({"version": name, "path": str(path), "sha256": file_sha256(path)})
    return {"version": version, "tagged_inputs": tagged, "rebinds": rebinds, "derivations": sources}


def unique_suffix(paths: list[str], published: str) -> str:
    """The one capture prim path that ends with a published path (its /World prefix dropped)."""
    suffix = published[len("/World"):] if published.startswith("/World/") else published
    hits = [p for p in paths if p.endswith(suffix)]
    if len(hits) != 1:
        raise ValueError(f"{published}: {len(hits)} prims end with {suffix} in the capture's scene")
    return hits[0]


def apply(stage, changes: dict) -> list[dict]:
    """Author the changes in the stage's current edit target (tags first, then rebinds); return each one applied
    with what it changed from and to."""
    paths = [str(prim.GetPath()) for prim in stage.Traverse()]
    applied = []
    for tag in changes["tagged_inputs"]:
        material, rest = tag["path"].split("{", 1)
        shader = rest.split("}", 1)[1].split(".inputs:")[0]
        prim_path = unique_suffix(paths, f"{material}/{shader}")
        attribute = stage.GetPrimAtPath(prim_path).GetAttribute(f"inputs:{tag['input']}")
        if not attribute or not attribute.IsValid():
            raise ValueError(f"{prim_path} has no inputs:{tag['input']}")
        before = attribute.GetColorSpace()
        attribute.SetColorSpace("raw")
        applied.append({"kind": "tag raw", "prim": prim_path, "input": tag["input"], "from": before, "to": "raw"})
    for correction in changes["rebinds"]:
        prim_path = unique_suffix(paths, correction["prim"])
        target = unique_suffix(paths, correction["to"])
        relationship = stage.GetPrimAtPath(prim_path).GetRelationship("material:binding")
        if not relationship:
            raise ValueError(f"{prim_path} has no material:binding")
        before = [str(t) for t in relationship.GetTargets()]
        if not before or not before[0].endswith(correction["from"][len("/World"):]):
            raise ValueError(f"{prim_path} is bound to {before}, not {correction['from']}")
        relationship.SetTargets([target])
        applied.append({"kind": "rebind", "prim": prim_path, "from": before, "to": target})
    return applied
