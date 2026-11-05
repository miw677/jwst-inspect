"""Compose several anomaly scenes of record into one scene: select their truth records by rule, copy their isolated layers, merge shared host holes, check isolation and interference, and carry each record with its provenance, approval state and gaps."""

from __future__ import annotations

import copy
import itertools
import json
import re
import shutil
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom  # layer specs, roots and host topology

from dtlib import anomaly_scene as scene_lib  # digests, atomic writes and roots

HOLES_PROPERTY = "holeIndices"
MDL_EXPORT = re.compile(r"^export material (\w+)\(", re.M)


def mdl_blocks(text: str) -> tuple[str, dict[str, str]]:
    """The header and each exported material block of a generated MDL module, keyed by material name."""
    starts = [(m.start(), m.group(1)) for m in MDL_EXPORT.finditer(text)]
    if not starts:
        raise RuntimeError("MDL module exports no material")
    ends = [s for s, _ in starts[1:]] + [len(text)]
    return text[:starts[0][0]], {name: text[s:e].rstrip("\n") + "\n\n" for (s, name), e in zip(starts, ends, strict=True)}


def merge_mdl(scene_file: Path, incoming: Path) -> None:
    """Union two generated MDL modules that share a header and agree on every material both export, writing the union in place."""
    head_a, blocks_a = mdl_blocks(scene_file.read_text(encoding="utf-8"))
    head_b, blocks_b = mdl_blocks(incoming.read_text(encoding="utf-8"))
    if head_a != head_b:
        raise RuntimeError(f"{scene_file.name}: module headers differ between {scene_file} and {incoming}")
    clash = sorted(n for n in blocks_a.keys() & blocks_b.keys() if blocks_a[n] != blocks_b[n])
    if clash:
        raise RuntimeError(f"{scene_file.name}: materials {clash} differ between {scene_file} and {incoming}")
    merged = head_a + "".join(blocks_a.values()) + "".join(b for n, b in blocks_b.items() if n not in blocks_a)
    temporary = scene_file.with_name(scene_file.name + ".tmp")
    temporary.write_text(merged.rstrip("\n") + "\n", encoding="utf-8")
    temporary.replace(scene_file)


def source_in_scene(source_file: Path, scene_file: Path) -> bool:
    """Whether a copied file still carries its source: the same bytes, or for an MDL module every exported material of the source verbatim."""
    if scene_lib.sha256_file(source_file) == scene_lib.sha256_file(scene_file):
        return True
    if source_file.suffix != ".mdl":
        return False
    head_s, blocks_s = mdl_blocks(source_file.read_text(encoding="utf-8"))
    head_c, blocks_c = mdl_blocks(scene_file.read_text(encoding="utf-8"))
    return head_s == head_c and all(blocks_c.get(n) == b for n, b in blocks_s.items())


def verify_copies(copied: dict[str, list[dict]], scene_root: Path, attempts: dict[str, Path]) -> list[dict]:
    """Recheck every copied file against its source once all records are copied, refreshing each row's digest; returns the rows that no longer carry their source."""
    failed = []
    for lab, rows in copied.items():
        for row in rows:
            source_file, scene_file = attempts[lab] / row["source"], scene_root / row["scene_file"]
            row["sha256"] = scene_lib.sha256_file(scene_file)
            row["identical_to_source"] = row["sha256"] == scene_lib.sha256_file(source_file)
            row["source_in_scene"] = source_in_scene(source_file, scene_file)
            if not row["source_in_scene"]:
                failed.append({"label": lab, **row})
    return failed


def find_key(node, key: str):
    """The first value under a key anywhere in a nested record."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = find_key(value, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def run_report(attempt: Path) -> dict:
    """The execution report and attempt record of one anomaly-scene attempt."""
    record = json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))
    reports = sorted((attempt / "outputs/runs").glob("*/reports/run_summary.json"))
    if len(reports) != 1:
        raise RuntimeError(f"{attempt.name} holds {len(reports)} execution reports, expected one")
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    return {"attempt_id": record["attempt_id"], "experiment": record.get("experiment"), "commit": record["source"]["commit"], "slurm_job": report.get("slurm_job_id"), "run_mode": report.get("run_mode"),
            "execution_passed": bool(report.get("execution_passed")), "report": str(reports[0].relative_to(attempt))}


def damaged_roots(scene_root: Path) -> dict[str, list[str]]:
    """Each damaged root of a source scene with the scene-relative layer files it sublayers, cameras and the pinned stage left out."""
    roots = {}
    for path in sorted(scene_root.glob("anomaly_scene*.usda")):
        layer = Sdf.Layer.FindOrOpen(str(path))
        # a source's realized-holes layer derives from its declared holes; the combined scene realizes its own
        roots[path.name] = [p for p in layer.subLayerPaths if p.startswith("./layers/") and not Path(p).name.startswith(REALIZED_HOLES_PREFIX)]
    return roots


def source_candidates(attempt: Path) -> list[dict]:
    """Every truth record an anomaly-scene attempt wrote, with its scene folder, views, lighting presets and the damaged root that carries its layer."""
    report = run_report(attempt)
    rows = []
    for truth_path in sorted((attempt / "outputs/scenes").glob("*/truth/simulator_truth.json")):
        scene_root = truth_path.parents[1]
        roots = damaged_roots(scene_root)
        views = json.loads((scene_root / "views.json").read_text(encoding="utf-8"))
        lighting_path = scene_root / "lighting_presets.json"
        for record in json.loads(truth_path.read_text(encoding="utf-8"))["simulator_truth"]["damage_labels"]:
            main = record.get("damage_layer", {}).get("layer")
            # a record that names no damage layer belongs to the scene's only damaged root
            carrying = [name for name, layers in roots.items() if any(Path(p).name == main for p in layers)] if main else (list(roots) if len(roots) == 1 else [])
            if len(carrying) != 1:
                raise RuntimeError(f"{attempt.name}/{scene_root.name} record {record['anomaly_key']}: {len(carrying)} damaged roots carry layer {main}")
            rows.append({"attempt": attempt, "provenance": report, "scene": scene_root.name, "scene_root": scene_root, "truth_path": truth_path, "truth_sha256": scene_lib.sha256_file(truth_path),
                         "record": record, "views": views, "lighting": json.loads(lighting_path.read_text(encoding="utf-8")) if lighting_path.is_file() else None,
                         "root": carrying[0], "layers": [Path(p).name for p in roots[carrying[0]]], "band": band_of(record, scene_root.name)})
    return rows


def band_of(record: dict, scene_name: str) -> str | None:
    """The recurrence band of a record carrying a severity draw, read from the record or else from its scene name."""
    if find_key(record.get("physical", {}), "distribution_draw") is None:
        return None
    band = find_key(record, "band_id") or find_key(record, "band")
    if isinstance(band, dict):
        band = band.get("id")
    if band:
        return str(band)
    stem = scene_name.rsplit("_p", 1)[0]
    return stem


def select(candidates: list[dict], percentile: float, scene_record: str, families: set[str] | None, draws: str = "nearest") -> tuple[list[dict], list[dict]]:
    """Records the combined scene draws: per family class and band the draw nearest the percentile, or every draw, and per scene and family class the primary record or every record."""
    chosen, rejected = [], []
    pool = [c for c in candidates if not families or c["record"]["family_class"] in families]
    rejected += [{**c, "rejected_by": "family filter"} for c in candidates if c not in pool]
    drawn = [c for c in pool if c["band"] is not None]
    for (_family, _band), group in itertools.groupby(sorted(drawn, key=lambda c: (c["record"]["family_class"], c["band"])), key=lambda c: (c["record"]["family_class"], c["band"])):
        group = list(group)
        if draws == "all":
            chosen += group
            continue
        best = min(group, key=lambda c: (abs(float(c["record"]["physical"]["distribution_draw"]["percentile"]) - percentile), c["record"].get("global_anomaly_id", 0)))
        chosen.append(best)
        rejected += [{**c, "rejected_by": f"percentile rule: band {c['band']} draw p{c['record']['physical']['distribution_draw']['percentile']:g} not nearest p{percentile:g}"} for c in group if c is not best]
    plain = [c for c in pool if c["band"] is None]
    for (_attempt, _scene, _family), group in itertools.groupby(sorted(plain, key=lambda c: (str(c["attempt"]), c["scene"], c["record"]["family_class"], c["record"].get("global_anomaly_id", 0))),
                                                              key=lambda c: (str(c["attempt"]), c["scene"], c["record"]["family_class"])):
        group = list(group)
        keep = group if scene_record == "all" else group[:1]
        chosen += keep
        rejected += [{**c, "rejected_by": f"scene record rule {scene_record}: {c['scene']} primary record is {group[0]['record']['anomaly_key']}"} for c in group if c not in keep]
    return chosen, rejected


def layer_facts(path: Path) -> dict:
    """The prims a layer defines, the opinions it authors outside them, the host holes among those, and the relative assets it names."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    paths = []
    layer.Traverse(layer.pseudoRoot.path, paths.append)
    prim_paths = sorted((p for p in paths if p.IsPrimPath()), key=lambda p: p.pathElementCount)
    owned = []
    for p in prim_paths:
        if layer.GetPrimAtPath(p).specifier == Sdf.SpecifierDef and not any(p.HasPrefix(o) for o in owned):
            owned.append(p)
    holes, outside, assets = {}, [], set()
    for p in paths:
        if not p.IsPropertyPath():
            continue
        prop = layer.GetPropertyAtPath(p)
        value = getattr(prop, "default", None)
        if isinstance(value, Sdf.AssetPath) and value.path.startswith("."):
            assets.add(value.path)
        if any(p.GetPrimPath().HasPrefix(o) for o in owned):
            continue
        if p.name == HOLES_PROPERTY:
            holes[str(p.GetPrimPath())] = sorted(int(v) for v in value)
        else:
            outside.append(str(p))
    return {"layer": Path(path).name, "sha256": scene_lib.sha256_file(path), "owned": [str(o) for o in owned], "holes": holes, "other_outside": outside, "assets": sorted(assets),
            "subtree_root": layer.customLayerData.get("subtree_root"), "host_prim": layer.customLayerData.get("host_prim")}


def copy_scene_files(source: dict, scene_root: Path) -> list[dict]:
    """Copy one record's layers and the relative assets they name into the combined scene; a name that already holds different bytes is refused, except generated MDL modules, which are unioned when they agree on every shared material."""
    rows = []
    for name in source["layers"]:
        src = source["scene_root"] / "layers" / name
        files = [(src, scene_root / "layers" / name)]
        for asset in layer_facts(src)["assets"]:
            target = (scene_root / "layers" / asset).resolve()
            if scene_root.resolve() not in target.parents:
                raise RuntimeError(f"{name} names asset {asset} outside the scene folder")
            files.append(((src.parent / asset).resolve(), target))
        for a, b in files:
            b.parent.mkdir(parents=True, exist_ok=True)
            if b.exists() and scene_lib.sha256_file(b) != scene_lib.sha256_file(a):
                if b.suffix != ".mdl":
                    raise RuntimeError(f"{b.relative_to(scene_root)} already holds different bytes than {a}")
                merge_mdl(b, a)
            if not b.exists():
                # data only, so the composed scene stays writable when its sources are sealed read-only records
                shutil.copyfile(a, b)
            rows.append({"source": str(Path(a).resolve().relative_to(Path(source["attempt"]).resolve())), "scene_file": str(Path(b).resolve().relative_to(scene_root.resolve())), "sha256": scene_lib.sha256_file(b),
                         "identical_to_source": scene_lib.sha256_file(a) == scene_lib.sha256_file(b)})
    return rows


def host_face_counts(stage_path: Path, hosts: list[str]) -> dict[str, int]:
    """Face count of each host mesh in the pinned stage."""
    stage = Usd.Stage.Open(str(stage_path))
    return {h: len(UsdGeom.Mesh(stage.GetPrimAtPath(h)).GetFaceVertexCountsAttr().Get()) for h in hosts}


def interference(facts: dict[str, list[dict]], host_faces: dict[str, int]) -> list[dict]:
    """Pairwise checks between the layers of different anomalies: overlapping defined subtrees, colliding opinions outside them, and host faces both replace."""
    rows = []
    for (ka, la), (kb, lb) in itertools.combinations(facts.items(), 2):
        for fa, fb in itertools.product(la, lb):
            nested = [(a, b) for a in fa["owned"] for b in fb["owned"] if Sdf.Path(a).HasPrefix(Sdf.Path(b)) or Sdf.Path(b).HasPrefix(Sdf.Path(a))]
            colliding = sorted(set(fa["other_outside"]) & set(fb["other_outside"]))
            for host in sorted(set(fa["holes"]) & set(fb["holes"])):
                shared = sorted(set(fa["holes"][host]) & set(fb["holes"][host]))
                rows.append({"anomaly_a": ka, "layer_a": fa["layer"], "anomaly_b": kb, "layer_b": fb["layer"], "check": "shared host holes", "host": host, "faces_a": len(fa["holes"][host]), "faces_b": len(fb["holes"][host]),
                             "host_faces": host_faces.get(host), "shared_faces": len(shared), "whole_host_a": len(fa["holes"][host]) == host_faces.get(host), "whole_host_b": len(fb["holes"][host]) == host_faces.get(host),
                             "status": "CONFLICT" if shared else "MERGE"})
            rows.append({"anomaly_a": ka, "layer_a": fa["layer"], "anomaly_b": kb, "layer_b": fb["layer"], "check": "defined subtrees and outside opinions", "host": None, "nested_subtrees": len(nested), "colliding_opinions": len(colliding),
                         "status": "CONFLICT" if nested or colliding else "PASS", "detail": json.dumps({"nested": nested[:4], "colliding": colliding[:4]})})
    return rows


def resolve_conflicts(keys: list[str], families: dict[str, str], rows: list[dict], priority: list[str]) -> tuple[list[str], dict[str, str]]:
    """Drop, conflict by conflict, the anomaly whose family comes later in the priority order; returns the drawn keys and the reason each dropped key was dropped."""
    rank = {f: i for i, f in enumerate(priority)}
    dropped = {}
    for row in rows:
        if row["status"] != "CONFLICT" or row["anomaly_a"] in dropped or row["anomaly_b"] in dropped:
            continue
        a, b = row["anomaly_a"], row["anomaly_b"]
        if families[a] not in rank or families[b] not in rank:
            raise RuntimeError(f"conflict between {a} ({families[a]}) and {b} ({families[b]}) has no priority: {priority}")
        loser, winner = (b, a) if rank[families[a]] <= rank[families[b]] else (a, b)
        dropped[loser] = f"{row['check']} on {row['host'] or 'the stage'} with {winner} ({families[winner]}): {row.get('shared_faces', row.get('nested_subtrees'))} shared"
    return [k for k in keys if k not in dropped], dropped


def merged_holes(facts: dict[str, list[dict]]) -> dict[str, list[int]]:
    """The union of every drawn layer's holes on each host it shares with another layer."""
    per_host = {}
    for layers in facts.values():
        for f in layers:
            for host, faces in f["holes"].items():
                per_host.setdefault(host, []).append(set(faces))
    return {host: sorted(set().union(*sets)) for host, sets in per_host.items() if len(sets) > 1}


def write_holes_layer(path: Path, holes: dict[str, list[int]], data: dict) -> Path:
    """A layer that authors only the merged hole list of each shared host, so composing several anomaly layers keeps every one of their holes."""
    path = Path(path)
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    layer.customLayerData = data
    for host, faces in sorted(holes.items()):
        spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(host))
        spec.specifier = Sdf.SpecifierOver
        attr = Sdf.AttributeSpec(spec, HOLES_PROPERTY, Sdf.ValueTypeNames.IntArray)
        attr.default = list(faces)
    for prim in [layer.GetPrimAtPath(p) for p in _ancestors(holes)]:
        prim.specifier = Sdf.SpecifierOver
    layer.Save()
    return path


REALIZED_HOLES_PREFIX = "holes_realized"


def write_realized_holes_layer(path: Path, holes: dict[str, list[int]], source_stage: Usd.Stage, data: dict) -> Path:
    """A layer that removes every declared hole face from its host's topology, carrying the host's face-varying and uniform primvars and face subsets onto the kept faces and clearing the hole list, so no renderer reads hole indices on a cut film."""
    import numpy as np

    path = Path(path)
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    layer.customLayerData = data
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(Usd.EditTarget(layer))
    for host, faces in sorted(holes.items()):
        source = UsdGeom.Mesh(source_stage.GetPrimAtPath(host))
        if not source:
            raise RuntimeError(f"hole host {host} is not a mesh of the source stage")
        counts = np.asarray(source.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(source.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        existing = np.asarray(source.GetHoleIndicesAttr().Get() or [], dtype=np.int64)
        removed = np.unique(np.r_[existing, np.asarray(faces, dtype=np.int64)])
        if removed.size and (removed.min() < 0 or removed.max() >= len(counts)):
            raise RuntimeError(f"hole faces of {host} fall outside its {len(counts)} faces")
        keep = np.ones(len(counts), dtype=bool)
        keep[removed] = False
        corners = np.repeat(keep, counts)
        renumber = np.cumsum(keep) - 1
        over = stage.OverridePrim(host)
        mesh = UsdGeom.Mesh(over)
        mesh.CreateFaceVertexCountsAttr().Set(counts[keep].tolist())
        mesh.CreateFaceVertexIndicesAttr().Set(indices[corners].tolist())
        mesh.CreateHoleIndicesAttr().Set([])
        if source.GetNormalsAttr().HasAuthoredValue() and source.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            mesh.CreateNormalsAttr().Set(np.asarray(source.GetNormalsAttr().Get())[corners].tolist())
        elif source.GetNormalsAttr().HasAuthoredValue() and source.GetNormalsInterpolation() == UsdGeom.Tokens.uniform:
            mesh.CreateNormalsAttr().Set(np.asarray(source.GetNormalsAttr().Get())[keep].tolist())
        for primvar in UsdGeom.PrimvarsAPI(source.GetPrim()).GetPrimvarsWithAuthoredValues():
            interpolation = primvar.GetInterpolation()
            if interpolation not in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.uniform):
                continue
            mask = corners if interpolation == UsdGeom.Tokens.faceVarying else keep
            target = UsdGeom.PrimvarsAPI(over).CreatePrimvar(primvar.GetPrimvarName(), primvar.GetTypeName(), interpolation)
            if primvar.IsIndexed():
                # an indexed primvar keeps its value table; only its per-element indices follow the kept faces
                target.SetIndices(np.asarray(primvar.GetIndices(), dtype=np.int64)[mask].tolist())
            else:
                target.Set(np.asarray(primvar.Get())[mask].tolist())
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(source.GetPrim())):
            if subset.GetElementTypeAttr().Get() != UsdGeom.Tokens.face:
                continue
            members = np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int64)
            UsdGeom.Subset(stage.OverridePrim(subset.GetPath())).CreateIndicesAttr().Set(renumber[members[keep[members]]].tolist())
    for prim in [layer.GetPrimAtPath(p) for p in _ancestors(holes)]:
        prim.specifier = Sdf.SpecifierOver
    layer.Save()
    return path


def realized_holes_check(root: Path, holes: dict[str, list[int]], source_stage: Usd.Stage) -> dict:
    """The composed scene keeps no hole indices on any mesh, and each declared host lost exactly its declared faces."""
    stage = Usd.Stage.Open(str(root))
    with_holes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and len(UsdGeom.Mesh(p).GetHoleIndicesAttr().Get() or [])]
    wrong = {}
    for host, faces in holes.items():
        before = len(UsdGeom.Mesh(source_stage.GetPrimAtPath(host)).GetFaceVertexCountsAttr().Get())
        existing = set(UsdGeom.Mesh(source_stage.GetPrimAtPath(host)).GetHoleIndicesAttr().Get() or [])
        after = len(UsdGeom.Mesh(stage.GetPrimAtPath(host)).GetFaceVertexCountsAttr().Get())
        if before - after != len(existing | set(faces)):
            wrong[host] = {"faces_before": before, "faces_after": after, "declared": len(existing | set(faces))}
    status = "PASS" if not with_holes and not wrong else "FAIL"
    return {"root": Path(root).name, "meshes_with_hole_indices": with_holes, "hosts": {h: len(v) for h, v in holes.items()}, "mismatched": wrong, "status": status}


def _ancestors(holes: dict[str, list[int]]) -> list[Sdf.Path]:
    """The ancestor prim paths of every host, which the holes layer holds as overs."""
    out = set()
    for host in holes:
        for p in Sdf.Path(host).GetPrefixes()[:-1]:
            out.add(p)
    return sorted(out)


def holes_layer_check(path: Path, expected: dict[str, list[int]]) -> dict:
    """The holes layer defines nothing and authors exactly the merged hole list of each declared host."""
    facts = layer_facts(path)
    wrong = {h: (len(facts["holes"].get(h, [])), len(v)) for h, v in expected.items() if facts["holes"].get(h) != list(v)}
    extra = sorted(set(facts["holes"]) - set(expected))
    status = "PASS" if not facts["owned"] and not facts["other_outside"] and not wrong and not extra else "FAIL"
    return {"layer": facts["layer"], "defined_prims": facts["owned"], "other_outside": facts["other_outside"], "hosts": {h: len(v) for h, v in expected.items()}, "mismatched": wrong, "undeclared_hosts": extra, "status": status}


def footprints(record: dict, source_entry: dict | None) -> dict[str, dict]:
    """The footprints a source scene measured for one record, as truth overrides for measure_pair: named footprints, a tear opening centred on the layer-1 mesh the source view met first and measured over every layer-1 mesh, or coating loss with relief."""
    if "footprints" in record:
        return {name: {k: v for k, v in fp.items() if k != "meaning"} for name, fp in record["footprints"].items()}
    if "layer1_meshes" in record:
        mesh = (source_entry or {}).get("measured_mesh") or next(iter(record["layer1_meshes"]))
        return {"opening": dict(record["layer1_meshes"][mesh])}
    out = {"coating_loss": {}}
    relief = record.get("physical", {}).get("relief_footprint_m")
    if relief:
        out["relief"] = {"characteristic_size_m": relief}
    return out


def source_verdict(source_entry: dict | None, footprint: str, channel: str = "render_rgb"):
    """The source run's observable flag for one footprint and channel, None where it measured none."""
    if not source_entry:
        return None
    return source_entry.get("channels", {}).get(channel, {}).get(f"{footprint}_observable")


def combined_record(source: dict, gid: int, key: str, seed: int, scene_pin: dict, content_label: str, family_cfg: dict, layer_rows: list[dict], extra_gaps: list[dict]) -> dict:
    """A source truth record re-keyed for the combined scene, with the source run's provenance, its approval state and every named gap; observability joins after the captures."""
    record = copy.deepcopy(source["record"])
    record.pop("observability", None)
    record.update(global_anomaly_id=gid, anomaly_key=key, seed=seed, rng_seed=seed + gid, content_label=content_label, status="authored",
                  scene_pin={k: scene_pin[k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")})
    record["combined"] = {"source": {**source["provenance"], "scene": source["scene"], "root": source["root"], "anomaly_key": source["record"]["anomaly_key"], "global_anomaly_id": source["record"]["global_anomaly_id"],
                                     "truth": str(source["truth_path"].relative_to(source["attempt"])), "truth_sha256": source["truth_sha256"], "content_label": source["record"].get("content_label")},
                          "approval": family_cfg.get("approval"), "gaps": list(family_cfg.get("gaps", [])) + list(extra_gaps), "layers": layer_rows}
    return record


def not_drawn_record(source: dict | None, gid: int, target: str, family_class: str, reason: str, decision: str | None, evidence: dict | None, family_cfg: dict | None) -> dict:
    """A truth row for a family the combined scene carries without drawing, with its reason, the decision and evidence behind it, and its source run when one exists."""
    record = scene_lib.not_applicable({"global_anomaly_id": gid, "family_class": family_class}, target, None, reason)
    record.update(status="not_drawn", decision=decision, evidence=evidence, approval=(family_cfg or {}).get("approval"), gaps=(family_cfg or {}).get("gaps", []))
    if source is not None:
        record["source"] = {**source["provenance"], "scene": source["scene"], "anomaly_key": source["record"]["anomaly_key"], "truth": str(source["truth_path"].relative_to(source["attempt"])), "truth_sha256": source["truth_sha256"],
                            "family": source["record"].get("family"), "centroid_world_m": source["record"].get("centroid_world_m"), "characteristic_size_m": source["record"].get("characteristic_size_m")}
    return record
