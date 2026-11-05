"""Deliberately broken inputs for the release acceptance gate, each derived from a real package and wrong in one named way.

A fixture never copies or edits the package it is derived from. A broken stage is a wrapper layer that sublayers the
real root and authors the one fault over it; a broken manifest is a rewritten copy of the real one. Each function
returns the path the gate should be pointed at in place of the real input.
"""

from __future__ import annotations

import csv
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom

STAGE_METADATA = ("defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "startTimeCode", "endTimeCode")


def wrapper(root: Path, destination: Path) -> Sdf.Layer:
    """Start a layer that sublayers a root unchanged and repeats its stage metadata, for one fault to be authored over."""
    source = Sdf.Layer.FindOrOpen(str(root))
    if source is None:
        raise FileNotFoundError(f"cannot open {root}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(destination))
    layer.subLayerPaths.append(str(Path(root).resolve()))
    for key in STAGE_METADATA:
        if source.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
    return layer


def unlabelled_mesh(root: Path, destination: Path, *, parent: str, name: str = "UnlabelledFixtureMesh") -> Path:
    """A stage identical to the root except for one extra mesh that carries no semantic class."""
    layer = wrapper(root, destination)
    layer.Save()
    stage = Usd.Stage.Open(str(destination))
    if not stage.GetPrimAtPath(parent):
        raise ValueError(f"{parent} is not a prim of {root}")
    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(parent).AppendChild(name))
    mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()
    return destination


def stage_metadata(root: Path, destination: Path, **changes: object) -> Path:
    """A stage identical to the root except for the named stage metadata; a value of None removes the entry."""
    unknown = sorted(set(changes) - set(STAGE_METADATA))
    if unknown or not changes:
        raise ValueError(f"stage metadata to change must be among {STAGE_METADATA}, got {sorted(changes)}")
    layer = wrapper(root, destination)
    for key, value in changes.items():
        if value is None:
            layer.pseudoRoot.ClearInfo(key)
        else:
            layer.pseudoRoot.SetInfo(key, value)
    layer.Save()
    return destination


def scaled(root: Path, destination: Path, *, prim: str, factor: float) -> Path:
    """A stage identical to the root except that one prim and everything under it is uniformly scaled."""
    if factor <= 0.0 or factor == 1.0:
        raise ValueError(f"a scale fixture needs a positive factor other than one, got {factor}")
    layer = wrapper(root, destination)
    layer.Save()
    stage = Usd.Stage.Open(str(destination))
    target = stage.GetPrimAtPath(prim)
    if not target or not target.IsA(UsdGeom.Xformable):
        raise ValueError(f"{prim} is not a transformable prim of {root}")
    UsdGeom.Xformable(target).AddScaleOp(opSuffix="gateFixture").Set(Gf.Vec3f(factor, factor, factor))
    stage.GetRootLayer().Save()
    return destination


def manifest_without(manifest: Path, destination: Path, *, column: str, rows: int = 1) -> tuple[Path, list[str]]:
    """A copy of a manifest with one provenance column blanked on its first rows; returns the copy and the paths it blanked."""
    table = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    if not table or column not in table[0]:
        raise ValueError(f"{manifest} has no column {column!r}")
    if not 0 < rows <= len(table):
        raise ValueError(f"rows to blank must be between 1 and {len(table)}, got {rows}")
    blanked = []
    for row in table[:rows]:
        row[column] = ""
        blanked.append(row["path"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temporary.replace(destination)
    return destination, blanked


def truth_labelled(root: Path, destination: Path, *, prim: str, labels: dict[str, str]) -> Path:
    """A stage identical to the root except that one prim carries the given semantic label attributes, as a labelled stage would."""
    if not labels:
        raise ValueError("a truth-label fixture needs at least one label attribute")
    layer = wrapper(root, destination)
    layer.Save()
    stage = Usd.Stage.Open(str(destination))
    target = stage.GetPrimAtPath(prim)
    if not target:
        raise ValueError(f"{prim} is not a prim of {root}")
    for name, value in labels.items():
        target.CreateAttribute(name, Sdf.ValueTypeNames.TokenArray).Set([value])
    stage.GetRootLayer().Save()
    return destination


def truth_document_moved(document: Path, destination: Path, *, field: str) -> Path:
    """A copy of a truth document whose truth list also sits under a top-level field of the given name, outside the truth holder."""
    import json

    content = json.loads(document.read_text(encoding="utf-8"))
    holders = [value for value in content.values() if isinstance(value, dict)]
    if field in content or len(holders) != 1 or len(holders[0]) != 1:
        raise ValueError(f"{document} cannot take a second truth field named {field!r}")
    content[field] = next(iter(holders[0].values()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def layer_with(layer: Path, destination: Path, *, drop: tuple[str, ...] = (), knobs: dict[str, object] | None = None, top: dict[str, object] | None = None) -> Path:
    """A copy of a target layer with named knobs removed, knob values replaced or added, or top-level entries changed."""
    import yaml

    content = yaml.safe_load(layer.read_text(encoding="utf-8"))
    absent = [key for key in drop if key not in content["knobs"]]
    if absent or not (drop or knobs or top):
        raise ValueError(f"a layer fixture needs a change to make, and cannot drop knobs the layer lacks: {absent}")
    for key in drop:
        del content["knobs"][key]
    for key, new in (knobs or {}).items():
        entry = content["knobs"].get(key)
        if isinstance(entry, dict):
            entry["value"] = new
        else:
            content["knobs"][key] = new
    content.update(top or {})
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    temporary.replace(destination)
    return destination


def text_replaced(source: Path, destination: Path, *, old: str, new: str) -> Path:
    """A copy of a text file with one passage, which must occur exactly once, replaced."""
    text = source.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError(f"{old!r} occurs {text.count(old)} times in {source}, not once")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(text.replace(old, new), encoding="utf-8")
    temporary.replace(destination)
    return destination


def json_with(source: Path, destination: Path, **values: object) -> Path:
    """A copy of a JSON object with top-level entries replaced."""
    import json

    content = json.loads(source.read_text(encoding="utf-8"))
    absent = sorted(set(values) - set(content))
    if absent or not values:
        raise ValueError(f"a JSON fixture replaces entries the source has; {source} lacks {absent}")
    content.update(values)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def frame_graph_with(source: Path, destination: Path, *, frame: str, parent: str | None = None, remove: bool = False) -> Path:
    """A copy of a frame graph with one named frame removed or hung from another parent."""
    import json

    content = json.loads(source.read_text(encoding="utf-8"))
    named = [entry for entry in content["frames"] if entry["name"] == frame]
    if len(named) != 1 or remove == (parent is not None):
        raise ValueError(f"a frame-graph fixture removes or reparents one frame that exists once; {frame!r} occurs {len(named)} times")
    if remove:
        content["frames"] = [entry for entry in content["frames"] if entry["name"] != frame]
    else:
        named[0]["parent"] = parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def contract_with(contract: Path, destination: Path, *, target: str | None = None, release: str | None = None, frame_source: tuple[str, str] | None = None) -> Path:
    """A copy of a mission contract naming another release for a target, or citing another source for one frames entry."""
    import yaml

    content = yaml.safe_load(contract.read_text(encoding="utf-8"))
    if (target is None) != (release is None) or not (target or frame_source):
        raise ValueError("a contract fixture names a release for a target, or a source for a frames entry, or both")
    if target:
        content["mission"]["targets"][target]["release"] = release
    if frame_source:
        content["frames_and_time"][frame_source[0]]["source"] = frame_source[1]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    temporary.replace(destination)
    return destination


def yaml_with(source: Path, destination: Path, edit) -> Path:
    """A copy of a YAML document after `edit` has changed its loaded content in place."""
    import yaml

    content = yaml.safe_load(source.read_text(encoding="utf-8"))
    before = yaml.safe_dump(content, sort_keys=False)
    edit(content)
    after = yaml.safe_dump(content, sort_keys=False)
    if after == before:
        raise ValueError(f"the edit left {source} unchanged, so the fixture would be a copy")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(after, encoding="utf-8")
    temporary.replace(destination)
    return destination


def manifest_edited(manifest: Path, destination: Path, edit) -> Path:
    """A copy of a manifest whose rows `edit` rewrites; it must change them, so the fixture cannot pass by accident."""
    table = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    edited = edit([dict(entry) for entry in table])
    if edited == table:
        raise ValueError(f"the edit left {manifest} unchanged")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(edited)
    temporary.replace(destination)
    return destination


def manifest_with(manifest: Path, destination: Path, *, column: str, value: str, rows: int = 1) -> tuple[Path, list[str]]:
    """A copy of a manifest with one column set to another value on its first rows; returns the copy and the paths it changed."""
    table = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    if not table or column not in table[0]:
        raise ValueError(f"{manifest} has no column {column!r}")
    if not 0 < rows <= len(table) or all(row[column] == value for row in table[:rows]):
        raise ValueError(f"a manifest fixture changes between 1 and {len(table)} rows to a value they do not already carry")
    changed = []
    for row in table[:rows]:
        row[column] = value
        changed.append(row["path"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temporary.replace(destination)
    return destination, changed
