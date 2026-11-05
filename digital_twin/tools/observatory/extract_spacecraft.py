"""Adapt pinned reconstructed releases without loading the predecessor demo."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils, Vt

study = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dtlib import scratch
from observatory.common import atomic_json, sha256, utc


def verify_file(record):
    path = Path(record["path"])
    actual = sha256(path)
    if path.stat().st_size != record["bytes"] or actual != record["sha256"]:
        raise ValueError(f"pinned source changed path={path} expected={record['sha256']} detected={actual}")
    return path


def typed_value(attribute):
    value = attribute["value"]
    if attribute["type"] == "quatd":
        return Gf.Quatd(value[0], Gf.Vec3d(*value[1:]))
    if attribute["type"] == "double3":
        return Gf.Vec3d(*value)
    if attribute["type"] == "token[]":
        return Vt.TokenArray(value)
    return value


def compose_target(target, config):
    """Resolve pinned layer copies and preserve inherited registration separately."""
    layers = {str(verify_file(row)): Sdf.Layer.FindOrOpen(row["path"]) for row in target["layers"]}
    for row in target["release_metadata"]:
        verify_file(row)
    source = str(verify_file(target["source"]))
    remaps = {}
    for relocation in target["dependency_remaps"]:
        replacement = verify_file(relocation["replacement"])
        if relocation["source"]["sha256"] != relocation["replacement"]["sha256"]:
            raise ValueError("dependency relocation must preserve source bytes")
        remaps[relocation["source"]["path"]] = str(replacement)
    copies = {path: Sdf.Layer.CreateAnonymous(Path(path).name) for path in layers}
    for path, original in layers.items():
        copies[path].TransferContent(original)

        def resolve(asset, original=original):
            if not asset:
                return asset
            resolved = Sdf.ComputeAssetPathRelativeToLayer(original, asset)
            relocated = remaps.get(resolved, resolved)
            return copies[relocated].identifier if relocated in copies else relocated

        UsdUtils.ModifyAssetPaths(copies[path], resolve)
    release = Usd.Stage.Open(copies[source])
    if release.GetCompositionErrors():
        raise ValueError(f"release composition failed: {release.GetCompositionErrors()}")
    if UsdGeom.GetStageMetersPerUnit(release) != config["meters_per_unit"] or UsdGeom.GetStageUpAxis(release) != config["up_axis"]:
        raise ValueError(f"release stage convention differs from the pinned adapter: {target['name']}")
    if not release.GetPrimAtPath(target["source_root"]):
        raise ValueError(f"release root is absent: {target['source_root']}")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, config["meters_per_unit"])
    UsdGeom.SetStageUpAxis(stage, config["up_axis"])
    alignment = UsdGeom.Xform.Define(stage, config["output_root"]).GetPrim()
    stage.SetDefaultPrim(alignment)
    for attribute in target["alignment"]["attributes"]:
        dtype = Sdf.ValueTypeNames.Find(attribute["type"])
        if not dtype:
            raise ValueError(f"unknown pinned alignment type: {attribute['type']}")
        variability = Sdf.VariabilityUniform if attribute["variability"] == "uniform" else Sdf.VariabilityVarying
        alignment.CreateAttribute(attribute["name"], dtype, custom=attribute["custom"], variability=variability).Set(typed_value(attribute))
    asset_path = config["output_root"] + "/" + config["asset_child"]
    asset = stage.DefinePrim(asset_path, "Xform")
    asset.GetReferences().AddReference(copies[source].identifier, target["source_root"])
    for inactive in target["inactive_asset_prims"]:
        path = Sdf.Path(asset_path).AppendPath(inactive["path"])
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"configured presentation override has no source prim: {path}")
        prim.SetActive(False)
    if stage.GetCompositionErrors():
        raise ValueError(f"adapter composition failed: {stage.GetCompositionErrors()}")
    return stage.Flatten()


def dependencies(path, mdl_roots):
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    runtime_modules = []
    for dependency in sorted(unresolved):
        resolved = next((base / dependency for base in mdl_roots if (base / dependency).is_file()), None)
        if resolved is None:
            raise ValueError(f"unresolved dependency={dependency}; set OBS_RUNTIME_MDL_ROOT to the pinned native material directories")
        runtime_modules.append({"module": dependency, "runtime_path": str(resolved), "sha256": sha256(resolved)})
    retained = sorted({str(Path(asset).resolve()) for asset in assets})
    return [{"path": asset, "bytes": Path(asset).stat().st_size, "sha256": sha256(asset)} for asset in retained], runtime_modules


def release_provenance(target):
    manifests = [row for row in target["release_metadata"] if Path(row["path"]).name == "asset_manifest.csv"]
    rows = []
    for manifest in manifests:
        with Path(manifest["path"]).open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    return {
        "release_metadata": target["release_metadata"],
        "license_statements": sorted({row["license"] for row in rows if row.get("license")}),
        "source_statements": sorted({row["source"] for row in rows if row.get("source")}),
        "qualification": "Inherited release provenance and model-discrepancy reports remain authoritative; extraction is not a new scientific or redistribution acceptance.",
    }


def extract_targets(config_path, output, mdl_roots):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    if config["schema"] != "observatory-reconstructed-targets-v1":
        raise ValueError("unsupported reconstructed-target configuration")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"asset output is not empty; use a fresh private candidate directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for target in config["targets"]:
        name = target["name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("target name must be a filename component")
        print(f"Adapting reconstructed target={name} source={target['source']['path']} sha256={target['source']['sha256']}", flush=True)
        flat = compose_target(target, config)
        destination = output / f"{name}.usdc"
        temporary = output / f".{name}.partial.usdc"
        flat.Export(str(temporary))
        assets, runtime_modules = dependencies(temporary, mdl_roots)
        os.replace(temporary, destination)
        record = {
            "body": name,
            "source": target["source"]["path"],
            "source_sha256": target["source"]["sha256"],
            "source_root": target["source_root"],
            "source_layers": target["layers"],
            "dependency_remaps": target["dependency_remaps"],
            "alignment": target["alignment"],
            "presentation_overrides": target["inactive_asset_prims"],
            "stage_convention": {"meters_per_unit": config["meters_per_unit"], "up_axis": config["up_axis"], "default_prim": config["output_root"]},
            "adapter_config": str(config_path.resolve()),
            "adapter_config_sha256": sha256(config_path),
            "extracted_at": utc(),
            "output": str(destination.resolve()),
            "sha256": sha256(destination),
            "assets": assets,
            "runtime_modules": runtime_modules,
            "provenance": release_provenance(target),
            "processing": "compose pinned reconstructed release through hash-identical dependency relocations; apply recorded mission registration and presentation ownership; flatten with explicit SI stage metadata",
        }
        records.append(record)
        print(f"Adapted reconstructed target={name} output={destination} sha256={record['sha256']} assets={len(assets)}", flush=True)
    atomic_json(output / "manifest.json", records)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=study / "config/observatory/reconstructed_targets.json")
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    output = args.output_directory or args.attempt / "outputs/assets"
    if not any(output.resolve().is_relative_to(private.resolve()) for private in scratch.private_scratches(os.environ["USER"])) or not output.resolve().is_relative_to(args.attempt.resolve()):
        raise ValueError("asset output must be inside the selected private scratch attempt")
    roots = [Path(value) for value in os.environ.get("OBS_RUNTIME_MDL_ROOT", "").split(os.pathsep) if value]
    extract_targets(args.config, output, roots)


if __name__ == "__main__":
    main()
