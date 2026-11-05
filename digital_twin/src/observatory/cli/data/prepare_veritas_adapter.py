"""Build a fresh immutable VERITAS adapter from the pinned source package and the current engineering specification, then point current.json at it; with --design the exterior is the rebuilt inspector_microsat_v2."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, sha256, utc
from observatory.veritas_asset import build_adapter


def current_adapter(root):
    """The adapter pointer an attempt currently selects; refuses an attempt that never built one so a stale id can never be assumed."""
    pointer = Path(root) / "outputs/assets/veritas/current.json"
    if not pointer.is_file():
        raise FileNotFoundError(f"no VERITAS adapter recorded at {pointer}; run python -m observatory.data prepare veritas_adapter --attempt {root}")
    record = json.loads(pointer.read_text())
    if record.get("schema") != "observatory-veritas-adapter-pointer-v1" or not Path(record["manifest"]).is_file():
        raise ValueError(f"VERITAS adapter pointer at {pointer} is invalid or its manifest is gone")
    return record


def verify_manifest_files(directory, record):
    """Every retained byte the manifest names must still hash the same."""
    rows = [(record["stage"], record["stage_sha256"]), (record["engineering"], record["engineering_sha256"])]
    rows += [(row["path"], row["sha256"]) for row in record["textures"]]
    for path, digest in rows:
        if sha256(Path(directory) / path) != digest:
            raise ValueError(f"adapter file changed: {path}")


def main(root, specification, design=None, materials=None, payload=None):
    started = time.perf_counter()
    spec = json.loads(specification.read_text())
    appearance_identity = None
    if design is not None:
        from observatory.inspector_asset import build_identity

        materials = materials or study / "config/observatory/inspector_materials_v2.json"
        appearance_identity = build_identity(Path(spec["source"]["path"]), specification, design, materials, payload)
    assets = root / "outputs/assets/veritas"
    pointer = assets / "current.json"
    if pointer.exists():
        current = json.loads(pointer.read_text())
        same = current.get("specification_sha256") == sha256(specification) and current.get("implementation_sha256") == sha256(study / "src/observatory/veritas_asset.py")
        same = same and current.get("appearance_identity") == appearance_identity
        if same and Path(current["manifest"]).is_file():
            cached_manifest = Path(current["manifest"])
            if sha256(cached_manifest) != current["manifest_sha256"]:
                raise ValueError("current VERITAS manifest bytes changed")
            verify_manifest_files(cached_manifest.parent, json.loads(cached_manifest.read_text()))
            print(f"[adapter hit] manifest={current['manifest']} created_at={current['created_at']} specification={current['specification_sha256'][:12]} appearance={str(appearance_identity)[:12]}", flush=True)
            return current
        print(f"[adapter miss] previous={current.get('manifest')} reason=specification, implementation or appearance identity changed", flush=True)
    else:
        print(f"[adapter miss] pointer={pointer} reason=no adapter recorded", flush=True)
    directory = assets / uuid.uuid4().hex
    print(f"VERITAS adapter build source={spec['source']['path']} specification={specification} design={design} destination={directory}", flush=True)
    if design is None:
        result = build_adapter(spec["source"]["path"], directory, specification)
    else:
        from observatory.inspector_asset import build_inspector_asset

        result = build_inspector_asset(Path(spec["source"]["path"]), directory, specification, design, materials, payload)
    engineering = json.loads(Path(result["engineering"]).read_text())
    record = {
        "schema": "observatory-veritas-adapter-pointer-v1",
        "manifest": str(directory / "manifest.json"),
        "manifest_sha256": sha256(directory / "manifest.json"),
        "engineering": result["engineering"],
        "engineering_sha256": sha256(result["engineering"]),
        "engineering_schema": engineering["schema"],
        "specification": str(specification),
        "specification_sha256": sha256(specification),
        "implementation_sha256": sha256(study / "src/observatory/veritas_asset.py"),
        "appearance_identity": appearance_identity,
        "design": str(design) if design else None,
        "materials": str(materials) if materials else None,
        "payload": {key: str(value) for key, value in payload.items()} if payload else None,
        "dry_mass_kg": engineering["dry"]["mass_kg"],
        "initial_wet_mass_kg": engineering["initial_wet"]["mass_kg"],
        "stores": engineering["stores"],
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
    }
    atomic_json(pointer, record)
    print(
        f"VERITAS adapter ready manifest={record['manifest']} dry_mass_kg={record['dry_mass_kg']:.3f} wet_mass_kg={record['initial_wet_mass_kg']:.3f} stores={list(record['stores'])} elapsed_s={record['elapsed_s']:.1f} pointer={pointer}",
        flush=True,
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--specification", type=Path, default=study / "config/observatory/veritas_engineering.json")
    parser.add_argument("--design", type=Path, help="select the rebuilt exterior: config/observatory/inspector_design_v2.json")
    parser.add_argument("--materials", type=Path, help="material family configuration accompanying --design")
    parser.add_argument("--payload-design", type=Path, help="add the v3 payload: config/observatory/inspector_design_v3.json, with --payload-engineering")
    parser.add_argument("--payload-engineering", type=Path, help="the published inspector_microsat v3 record (versions/v3/engineering_v3.json) whose selection, spot power and mass lumps the payload takes")
    parser.add_argument("--braking-design", type=Path, help="add the v4 braking ports: config/observatory/inspector_braking_v4.json, with the v3 payload")
    args = parser.parse_args()
    if args.materials is not None and args.design is None:
        parser.error("--materials requires --design")
    if (args.payload_design is None) != (args.payload_engineering is None) or (args.payload_design is not None and args.design is None):
        parser.error("--payload-design and --payload-engineering go together, with --design")
    if args.braking_design is not None and args.payload_design is None:
        parser.error("--braking-design requires --payload-design and --payload-engineering")
    payload = {"design": args.payload_design.resolve(), "engineering": args.payload_engineering.resolve()} if args.payload_design else None
    if args.braking_design is not None:
        payload["braking"] = args.braking_design.resolve()
    main(args.attempt.resolve(), args.specification.resolve(), args.design.resolve() if args.design else None, args.materials.resolve() if args.materials else None, payload)
