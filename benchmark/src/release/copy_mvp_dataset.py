#!/usr/bin/env python3
"""Copy a verified MVP inventory into a new shared dataset directory."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    inventory = args.inventory.resolve()
    dest = args.destination.absolute()
    spec = json.loads((inventory / "release.json").read_text())
    verified = json.loads((inventory / "verification.json").read_text())
    if dest != Path(spec["shared_dataset_root"]) or dest.parent.resolve() != Path("/data/shared/datasets"):
        raise ValueError("Destination must equal the versioned shared path in the frozen release")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Refusing existing destination: {dest}")
    if verified["spec_sha256"] != digest(inventory / "release.json"):
        raise ValueError("Inventory spec changed after verification")
    for name, expected in json.loads((inventory / "package_manifest.json").read_text()).items():
        p = inventory / name
        if not p.resolve().is_relative_to(inventory) or digest(p) != expected:
            raise ValueError(f"Inventory hash mismatch: {name}")
    rows = list(csv.DictReader((inventory / "artifacts.tsv").open(), delimiter="\t"))
    if len(rows) != verified["selected_artifacts"]:
        raise ValueError("Artifact count differs from verified inventory")
    stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.incoming-", dir=dest.parent))
    print(f"Staging {len(rows)} artifacts at {stage}", flush=True)
    data = stage / "dataset"
    data.mkdir()
    source = Path(spec["dataset_root"])
    for i, row in enumerate(rows, 1):
        name = row["artifact"]
        if Path(name).name != name or (data / name).exists():
            raise ValueError(f"Unsafe/duplicate artifact: {name}")
        target = data / name
        shutil.copyfile(source / name, target)
        if target.stat().st_size != int(row["size_bytes"]) or digest(target) != row["sha256"]:
            raise ValueError(f"Destination hash/size mismatch: {name}")
        target.chmod(0o444)
        if i % 4000 == 0:
            print(f"Copied and hash-verified {i}/{len(rows)} artifacts", flush=True)
    for p in inventory.iterdir():
        if p.is_dir():
            shutil.copytree(p, stage / p.name)
        else:
            shutil.copyfile(p, stage / p.name)
    for name, expected in json.loads((inventory / "package_manifest.json").read_text()).items():
        if digest(stage / name) != expected:
            raise ValueError(f"Copied inventory hash mismatch: {name}")
    frame_id = rows[0]["frame_id"]
    frame = json.loads((data / f"frame_{frame_id}.json").read_text())
    contract = frame["dataset_contract"]
    mapping = {
        "scope": "Locator mappings only; original frame/pair metadata remains byte-identical",
        "pair_rgb_rule": "For selected frame N, use dataset/rgb_rt_N.png and dataset/rgb_pt_N.png; verify artifacts.tsv",
        "semantic_contract": {"recorded": contract["semantic_contract"],
                              "consumer": "frozen/semantic_contract/semantic_labels_v1.json",
                              "sha256": spec["pins"]["semantic_contract"]["sha256"]},
        "material_library": {"recorded": contract["material_library"], "sha256": contract["material_sha256"],
                             "consumer": None, "purpose": "Historical rendering provenance; not needed for image/model consumption"},
        "source_scene": {"recorded": contract["source_scene"], "sha256": contract["scene_sha256"],
                         "consumer": None, "purpose": "Historical scene identity; simulator replay is outside this copy"},
        "retained_run_manifest": spec["pins"]["run_manifest"],
    }
    (stage / "path_mappings.json").write_text(json.dumps(mapping, indent=2) + "\n")
    receipt = {
        "schema": "benchmark-mvp-copy-receipt-v1", "release": spec["release_id"],
        "destination": str(dest), "source": str(source),
        "frames": verified["selected_frames"], "artifacts": len(rows),
        "artifact_bytes": verified["artifact_bytes"], "destination_hashes_verified": len(rows),
        "split_counts": verified["counts"], "excluded_frames": verified["excluded_frames"],
        "artifact_manifest_sha256": digest(stage / "artifacts.tsv"),
        "release_spec_sha256": digest(stage / "release.json"),
        "source_package_manifest_sha256": digest(stage / "package_manifest.json"),
        "asset_publication": False,
        "note": "User-authorized shared dataset copy; later cross-group integration is outside MVP scope",
    }
    (stage / "COPY_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    metadata = {str(p.relative_to(stage)): digest(p) for p in sorted(stage.rglob("*"))
                if p.is_file() and not p.is_relative_to(data)}
    (stage / "metadata_hashes.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for p in stage.rglob("*"):
        p.chmod(0o555 if p.is_dir() else 0o444)
    stage.chmod(0o555)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Destination appeared during copy: {dest}; staging retained at {stage}")
    os.rename(stage, dest)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
