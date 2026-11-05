"""Re-gate a published package as shipped: where its frames came from, what its root composes, and how far its frames sit from renders of that root.

Read-only against the package. The layer walk resolves a stage's composition graph as it resolved when it rendered,
remapping paths that were relocated since and refusing to compare a partial graph; the decomposition measures a
frame difference per semantic class against a floor taken on the same pixels.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pxr import Sdf

# Metadata whose winning opinion depends on layer strength, so two layers that both author one disagree by order.
ORDER_SENSITIVE_PRIM_KEYS = ("active", "specifier", "typeName", "instanceable", "kind", "variantSelections", "hidden")


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Hex sha256 of a file read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Graph:
    """A stage's composition graph: each layer by name, where it resolved, and every arc that did not."""

    start: Path
    layers: dict[str, Path] = field(default_factory=dict)
    remaps: list[dict[str, str]] = field(default_factory=list)
    unresolved: list[dict[str, str]] = field(default_factory=list)
    # a second file sharing a layer's name; layers are keyed by name, so it would otherwise vanish from the graph unseen
    collisions: list[dict[str, str]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.unresolved


def resolve_asset(asset: str, anchor: Path, relocations: tuple[tuple[str, str], ...]) -> tuple[Path | None, str]:
    """Where one asset path resolves: as written, at a relocated copy, private to another account, or nowhere."""
    candidate = Path(asset) if asset.startswith("/") else anchor.parent / asset
    candidate = Path(str(candidate.resolve(strict=False)))
    try:
        if candidate.is_file():
            return candidate, "as_written"
    except PermissionError:
        # another account's private file may exist; this member can compose it either way no more than if it did not
        return None, "private"
    for old, new in relocations:
        if str(candidate).startswith(old):
            moved = Path(new + str(candidate)[len(old):])
            if moved.is_file():
                return moved, "relocated"
    return None, "unresolved"


def walk(start: Path, relocations: tuple[tuple[str, str], ...] = ()) -> Graph:
    """Every layer a stage composes through sublayers, references and payloads, with relocated paths remapped."""
    # a sidecar names the stage where it sat when it rendered, so the start is resolved like any arc
    first, how = resolve_asset(str(start), Path(start), relocations)
    graph = Graph(start=first if first is not None else Path(start))
    if first is None:
        graph.unresolved.append({"from": "<start>", "asset": str(start), "reason": how})
        return graph
    if how == "relocated":
        graph.remaps.append({"from": "<start>", "asset": str(start), "to": str(first)})
    stack = [first]
    while stack:
        path = stack.pop()
        if path.name in graph.layers:
            if graph.layers[path.name] != path:
                graph.collisions.append({"name": path.name, "kept": str(graph.layers[path.name]), "also": str(path)})
            continue
        graph.layers[path.name] = path
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            graph.unresolved.append({"from": path.name, "asset": str(path), "reason": "could_not_open"})
            continue
        for asset in layer.GetCompositionAssetDependencies():
            if not asset:
                continue
            target, how = resolve_asset(asset, path, relocations)
            if target is None:
                graph.unresolved.append({"from": path.name, "asset": asset, "reason": how})
                continue
            if how == "relocated":
                graph.remaps.append({"from": path.name, "asset": asset, "to": str(target)})
            stack.append(target)
    return graph


def compare_graphs(root: Graph, other: Graph) -> dict[str, Any]:
    """What a package root composes that another stage does not, and whether the layers both compose are the same bytes."""
    if not root.complete or not other.complete:
        raise ValueError(f"refusing to compare partial graphs: root unresolved={len(root.unresolved)} other unresolved={len(other.unresolved)}")
    shared = sorted(set(root.layers) & set(other.layers))
    differing = [name for name in shared if sha256_file(root.layers[name]) != sha256_file(other.layers[name])]
    return {
        "root_only": sorted(set(root.layers) - set(other.layers) - {root.start.name}),
        "other_only": sorted(set(other.layers) - set(root.layers) - {other.start.name}),
        "shared": len(shared),
        "shared_bytes_differ": differing,
    }


def sublayer_order(path: Path) -> list[str]:
    """The sublayer names of one layer, strongest first."""
    # hold the layer: its sublayer list is a proxy that expires with it
    layer = Sdf.Layer.FindOrOpen(str(path))
    return [Path(item).name for item in list(layer.subLayerPaths)]


def order_overlap(first: Path, second: Path) -> dict[str, int]:
    """Opinions two layers both author with different values, which only their strength order can decide."""
    def opinions(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
        layer = Sdf.Layer.FindOrOpen(str(path))
        props: dict[str, Any] = {}
        prims: dict[str, dict[str, str]] = {}

        def visit(spec_path: Sdf.Path) -> None:
            if spec_path.IsPropertyPath():
                spec = layer.GetPropertyAtPath(spec_path)
                props[str(spec_path)] = getattr(spec, "default", None)
            elif spec_path.IsPrimPath():
                spec = layer.GetPrimAtPath(spec_path)
                prims[str(spec_path)] = {key: str(spec.GetInfo(key)) for key in ORDER_SENSITIVE_PRIM_KEYS if spec.HasInfo(key)}

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        return props, prims

    props_a, prims_a = opinions(first)
    props_b, prims_b = opinions(second)
    shared_props = set(props_a) & set(props_b)
    shared_prims = set(prims_a) & set(prims_b)
    prim_conflicts = sum(1 for p in shared_prims for key in set(prims_a[p]) & set(prims_b[p]) if prims_a[p][key] != prims_b[p][key])
    return {
        "properties_first": len(props_a),
        "properties_second": len(props_b),
        "properties_both": len(shared_props),
        "properties_both_differ": sum(1 for p in shared_props if props_a[p] != props_b[p]),
        "prims_both": len(shared_prims),
        "prim_metadata_conflicts": prim_conflicts,
    }


def frame_provenance(sidecar: Path, package_root: Path) -> str:
    """Whether a shipped frame was rendered from the package's own root or from some other stage, by the file its sidecar names."""
    stage = Path(json.loads(Path(sidecar).read_text(encoding="utf-8")).get("stage", ""))
    # a pre-promotion render names the root inside the gate's run tree, never inside the published version, so the file name decides
    return "package_root" if stage.name == package_root.name else "upstream_stage"


def class_mad(xp: Any, candidate: Any, reference: Any, semantic: Any, names: dict[int, str], min_pixels: int) -> dict[str, tuple[float, int]]:
    """Mean absolute RGB difference per semantic class, on that class's pixels in the reference's segmentation."""
    diff = xp.abs(candidate.astype(xp.float32) - reference.astype(xp.float32)).mean(axis=2)
    out: dict[str, tuple[float, int]] = {}
    for class_id, name in names.items():
        mask = semantic == class_id
        count = int(mask.sum())
        if count >= min_pixels:
            out[name] = (float(diff[mask].mean()), count)
    return out


def relocate_layer(source: Path, destination: Path, rewrites: dict[str, str]) -> list[dict[str, str]]:
    """Export one layer to a new path with named composition arcs pointed elsewhere; the source is never modified."""
    layer = Sdf.Layer.FindOrOpen(str(source))
    if layer is None:
        raise FileNotFoundError(f"cannot open {source}")
    copy = Sdf.Layer.CreateAnonymous(".usda")
    copy.TransferContent(layer)
    applied = []
    for old, new in rewrites.items():
        if old in copy.GetCompositionAssetDependencies():
            copy.UpdateCompositionAssetDependency(old, new)
            applied.append({"from": old, "to": new})
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not copy.Export(str(destination)):
        raise OSError(f"export failed: {destination}")
    return applied


def relocate_graph(start: Path, relocations: tuple[tuple[str, str], ...], out_dir: Path) -> tuple[Path, list[dict[str, str]]]:
    """Copy every layer of a graph that carries a relocated arc, pointing arcs at relocated originals or at each other's copies, so the copy composes as written."""
    graph = walk(start, relocations)
    if not graph.complete:
        raise ValueError(f"refusing to relocate a partial graph: {graph.unresolved}")
    # the start's own relocation is where the walk began, not an arc a copy has to rewrite
    carriers = sorted({item["from"] for item in graph.remaps if item["from"] != "<start>"})
    copies = {name: Path(out_dir) / name for name in carriers}
    applied: list[dict[str, str]] = []
    for name in carriers:
        rewrites = {}
        for item in graph.remaps:
            if item["from"] != name or item["from"] == "<start>":
                continue
            target = Path(item["to"])
            # an arc onto another carrier must land on that carrier's copy, or the copy still reaches a dangling layer
            rewrites[item["asset"]] = str(copies[target.name]) if target.name in copies else str(target)
        for row in relocate_layer(graph.layers[name], copies[name], rewrites):
            applied.append({"layer": name, **row})
    if graph.start.name not in copies:
        raise ValueError(f"{graph.start.name} carries no relocated arc; render the original instead")
    return copies[graph.start.name], applied


def author_selection(root: Path, prim_path: str, variant_set: str, selection: str, destination: Path) -> Path:
    """Write a stage that sublayers a root unchanged and authors one variant selection, so the root opens already in that variant."""
    source = Sdf.Layer.FindOrOpen(str(root))
    if source is None:
        raise FileNotFoundError(f"cannot open {root}")
    path = Sdf.Path(prim_path)
    if not path.IsAbsolutePath() or path.IsPropertyPath():
        raise ValueError(f"variant prim must be an absolute prim path, got {prim_path!r}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.subLayerPaths.append(str(Path(root).resolve()))
    # stage metadata comes from the root layer of whatever is opened, so the wrapper repeats the root's own
    for key in ("defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "startTimeCode", "endTimeCode"):
        if source.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
    spec = None
    for prefix in path.GetPrefixes():
        spec = Sdf.PrimSpec(layer if spec is None else spec, prefix.name, Sdf.SpecifierOver)
    spec.variantSelections[variant_set] = selection
    if not layer.Export(str(destination)):
        raise OSError(f"export failed: {destination}")
    return destination


def knock_in(start: Path, root: Path, names: list[str], out_dir: Path) -> tuple[Path, list[dict[str, str]]]:
    """Copy a stage with the named sublayers of a root inserted after the same neighbour the root composes them after; sources are never modified."""
    root_layer = Sdf.Layer.FindOrOpen(str(root))
    if root_layer is None:
        raise FileNotFoundError(f"cannot open {root}")
    root_paths = list(root_layer.subLayerPaths)
    root_names = [Path(p).name for p in root_paths]
    subs: dict[Path, list[Path]] = {}
    parent: dict[Path, Path] = {}

    def visit(path: Path) -> None:
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise FileNotFoundError(f"cannot open {path}")
        subs[path] = [Path(layer.ComputeAbsolutePath(s)) for s in list(layer.subLayerPaths)]
        for child in subs[path]:
            if child.suffix == ".usda" and child not in subs:
                parent[child] = path
                visit(child)

    visit(Path(start))
    inserted = []
    for name in sorted(names, key=root_names.index):
        at = root_names.index(name)
        if at == 0:
            raise ValueError(f"{name} is the root's strongest sublayer; it has no neighbour to be placed after")
        neighbour = root_names[at - 1]
        holder = next((h for h, children in subs.items() if neighbour in [c.name for c in children]), None)
        if holder is None:
            raise ValueError(f"no layer under {Path(start).name} sublayers {neighbour}, the neighbour {name} follows in the root")
        source = Path(root_layer.ComputeAbsolutePath(root_paths[at]))
        subs[holder].insert([c.name for c in subs[holder]].index(neighbour) + 1, source)
        inserted.append({"layer": name, "after": neighbour, "into": holder.name, "source": str(source)})
    # a changed layer and every layer between it and the start are copied, each pointing at the copy beneath it
    changed = {Path(start)}
    for row in inserted:
        node = next(h for h in subs if h.name == row["into"])
        while True:
            changed.add(node)
            if node == Path(start):
                break
            node = parent[node]
    copies = {path: Path(out_dir) / path.name for path in changed}
    for path in changed:
        layer = Sdf.Layer.FindOrOpen(str(path))
        copy = Sdf.Layer.CreateAnonymous(".usda")
        copy.TransferContent(layer)
        for dep in list(copy.GetCompositionAssetDependencies()):
            absolute = layer.ComputeAbsolutePath(dep)
            if absolute != dep:
                copy.UpdateCompositionAssetDependency(dep, absolute)
        copy.subLayerPaths[:] = [str(copies.get(child, child)) for child in subs[path]]
        copies[path].parent.mkdir(parents=True, exist_ok=True)
        if not copy.Export(str(copies[path])):
            raise OSError(f"export failed: {copies[path]}")
    return copies[Path(start)], inserted


def strength_order(start: Path, relocations: tuple[tuple[str, str], ...] = ()) -> list[str]:
    """Every sublayer a stage composes, strongest first, with nested sublayers expanded where they sit."""
    order: list[str] = []

    def expand(path: Path) -> None:
        layer = Sdf.Layer.FindOrOpen(str(path))
        for asset in list(layer.subLayerPaths):
            target, how = resolve_asset(asset, path, relocations)
            if target is None:
                raise ValueError(f"sublayer {asset} of {path.name} is {how}; refusing a partial order")
            order.append(target.name)
            expand(target)

    first, how = resolve_asset(str(start), Path(start), relocations)
    if first is None:
        raise ValueError(f"stage {start} is {how}; refusing a partial order")
    expand(first)
    return order


def swapped_pairs(first: list[str], second: list[str]) -> list[tuple[str, str]]:
    """Layer pairs both orders contain whose relative strength differs between them."""
    shared = [name for name in first if name in second]
    rank = {name: second.index(name) for name in shared}
    return [(a, b) for i, a in enumerate(shared) for b in shared[i + 1:] if rank[a] > rank[b]]


def content_signature(graph: Graph) -> str:
    """A digest of what a graph composes, blind to the directories its arcs point into and nothing else."""
    parts = []
    for name in sorted(graph.layers):
        path = graph.layers[name]
        if path.suffix == ".usda":
            # two stages that differ only in which run directory an arc names compose the same content
            text = re.sub(r"@[^@]*/([^/@]+)@", r"@\1@", Sdf.Layer.FindOrOpen(str(path)).ExportToString())
            parts.append(f"{name}:{hashlib.sha256(text.encode()).hexdigest()}")
        else:
            parts.append(f"{name}:{sha256_file(path)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def composition_identity(package_dir: Path) -> str:
    """What a package's root composes, by the sha256 its own manifest records for the root and every file under layers/, textures included."""
    import csv

    package_dir = Path(package_dir)
    roots = list(package_dir.glob("*.usda"))
    if len(roots) != 1:
        raise ValueError(f"{package_dir} has {len(roots)} root layers, expected one")
    # a root composes ./layers relative to where it sits, so byte-identical roots in two packages can compose two scenes
    with (package_dir / "asset_manifest.csv").open(encoding="utf-8") as handle:
        rows = sorted((r["path"], r["sha256"]) for r in csv.DictReader(handle) if r["path"] == roots[0].name or r["path"].startswith("layers/"))
    if not rows:
        raise ValueError(f"{package_dir} manifest records neither its root nor any layer")
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def sealed_named_stage(named: str, package_dir: Path) -> Path | None:
    """Where a stage a sealed package's sidecar names sits inside that package's own sealed attempt, or None when it is not there."""
    attempt_dir = Path(package_dir).parents[2]
    marker = f"/{attempt_dir.parent.name}/"
    if marker not in named:
        return None
    path = attempt_dir / named.split(marker, 1)[1]
    return path if path.is_file() else None


def seal_of(package_dir: Path) -> Path | None:
    """The seal record a package sits under in records, or None for a package that was never sealed."""
    for parent in Path(package_dir).parents:
        if (parent / "seal.json").is_file() and (parent / "manifest.csv").is_file():
            return parent
    return None


def package_fixity(package_dir: Path) -> dict[str, int]:
    """Every row of a package's own manifest checked against the bytes on disk, through the seal's record when the package was sealed.

    Sealing rewrites private paths to an account-neutral token after a package's manifest was written, so a sealed
    file is intact when its bytes match the seal's hash and the package manifest's hash is the seal's source hash.
    """
    import csv

    package_dir = Path(package_dir)
    seal = seal_of(package_dir)
    sealed: dict[str, tuple[str, str]] = {}
    if seal is not None:
        with (seal / "manifest.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sealed[str(seal / row["path"])] = (row["sha256"], row["source_sha256"])
    counts = {"rows": 0, "missing": 0, "mismatched": 0, "rewritten_by_seal": 0, "unsealed_rows": 0}
    with (package_dir / "asset_manifest.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            counts["rows"] += 1
            target = package_dir / row["path"]
            if not target.is_file():
                counts["missing"] += 1
                continue
            actual = sha256_file(target)
            if seal is None:
                counts["mismatched"] += actual != row["sha256"]
                continue
            record = sealed.get(str(target))
            if record is None:
                counts["unsealed_rows"] += 1
                counts["mismatched"] += actual != row["sha256"]
                continue
            seal_sha, source_sha = record
            if actual != seal_sha or row["sha256"] != source_sha:
                counts["mismatched"] += 1
            elif seal_sha != source_sha:
                counts["rewritten_by_seal"] += 1
    return counts
