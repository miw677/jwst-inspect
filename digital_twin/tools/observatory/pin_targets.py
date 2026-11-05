"""Repin one reconstructed target of the observatory adapter to a published scene version and a published flight stage, reading every pin from their bytes."""

import argparse
import json
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdUtils

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from observatory.common import atomic_json, sha256  # noqa: E402

METADATA = ("asset_manifest.csv", "coordinate_frames.md", "semantic_labels_v1.json", "acceptance_report.json", "scene_contract.yaml", "scene_contract_v1.yaml")
SHARED_RAW = Path("/data/shared/raw")
SHARED_ASSETS = Path("/data/shared/assets")


def pinned(path):
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def pinned_version(path):
    """True for a file inside another published deliverable's pinned folder, /data/shared/assets/<group>/<deliverable>/versions/<id>/..."""
    try:
        parts = Path(path).relative_to(SHARED_ASSETS).parts
    except ValueError:
        return False
    return len(parts) > 4 and parts[2] == "versions" and parts[0] not in ("_workstation", "_quarantine")


def published(path, version_root):
    """A dependency inside the scene's own version, another deliverable's pinned version or the shared raw tree; anything else (a current pointer, a candidate, a legacy alias, private scratch) is refused."""
    path = Path(path)
    if not (path.is_relative_to(version_root) or path.is_relative_to(SHARED_RAW) or pinned_version(path)):
        raise ValueError(f"dependency {path} is outside {version_root}, a pinned published version and {SHARED_RAW}")
    return path


def json_value(value):
    if isinstance(value, Gf.Quatd | Gf.Quatf):
        return [value.GetReal(), *value.GetImaginary()]
    if isinstance(value, Gf.Vec3d | Gf.Vec3f):
        return list(value)
    if hasattr(value, "__len__") and not isinstance(value, str):
        return [str(item) for item in value]
    return value


def alignment_attributes(stage_path, prim_path):
    stage = Usd.Stage.Open(str(stage_path))
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"flight stage {stage_path} has no {prim_path}")
    rows = []
    for attribute in sorted(prim.GetAuthoredAttributes(), key=lambda item: item.GetName()):
        rows.append(
            {
                "name": attribute.GetName(),
                "type": str(attribute.GetTypeName()),
                "custom": attribute.IsCustom(),
                "variability": "uniform" if attribute.GetVariability() == Sdf.VariabilityUniform else "varying",
                "value": json_value(attribute.Get()),
            }
        )
    return rows


def repin(target, release, flight_stage):
    release, flight_stage = Path(release).resolve(), Path(flight_stage).resolve()
    version_root = release.parent
    if version_root.parent.name != "versions":
        raise ValueError(f"release {release} is not inside a pinned versions/<id> folder")
    layers, _, _ = UsdUtils.ComputeAllDependencies(str(release))
    paths = sorted({published(Path(layer.realPath), version_root) for layer in layers})
    stage = Usd.Stage.Open(str(release))
    for inactive in target["inactive_asset_prims"]:
        if not stage.GetPrimAtPath(Sdf.Path(target["source_root"]).AppendPath(inactive["path"])):
            raise ValueError(f"inactive asset prim {inactive['path']} is absent from {release}")
        inactive["source"] = str(flight_stage)
    prim_path = target["alignment"]["source_prim"]
    target["source"] = pinned(release)
    target["layers"] = [pinned(path) for path in paths]
    target["release_metadata"] = [pinned(version_root / name) for name in METADATA if (version_root / name).is_file()]
    target["alignment"] = {"source_layer": pinned(flight_stage), "source_prim": prim_path, "attributes": alignment_attributes(flight_stage, prim_path)}
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "config/observatory/reconstructed_targets.json")
    parser.add_argument("--target", required=True, help="target name in the adapter configuration, JWST or Roman")
    parser.add_argument("--release", required=True, type=Path, help="root layer of the published scene: .../<deliverable>/versions/<id>/<name>.usda")
    parser.add_argument("--flight-stage", required=True, type=Path, help="published flight stage whose GeometryAlignment prim carries the registration")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    target = next((item for item in config["targets"] if item["name"] == args.target), None)
    if target is None:
        raise SystemExit(f"refused: {args.config} has no target {args.target}")
    print(f"Repinning target={args.target} release={args.release} flight_stage={args.flight_stage}", flush=True)
    repin(target, args.release, args.flight_stage)
    atomic_json(args.config, config)
    print(
        f"Repinned target={args.target} layers={len(target['layers'])} metadata={len(target['release_metadata'])} alignment_attributes={len(target['alignment']['attributes'])} config={args.config} sha256={sha256(args.config)[:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
