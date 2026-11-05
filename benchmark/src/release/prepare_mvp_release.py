#!/usr/bin/env python3
"""Verify and assemble the frozen scene-v1 development MVP inventory."""
import argparse
import collections
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-data", action="store_true",
                        help="Rehash every selected dataset artifact; otherwise check inventory and sizes.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    spec = json.loads(args.spec.read_text())
    out = args.output.resolve()
    allowed = [Path("/data/scratch") / __import__("getpass").getuser(),
               Path("/data/groups/benchmark/runs")]
    require(any(out.is_relative_to(p) for p in allowed), "Output must be a fresh authorized attempt directory")
    require(not out.exists(), f"Refusing existing output: {out}")
    pins = {}
    for name, ref in spec["pins"].items():
        path = repo / ref["path"] if ref["kind"] == "repository" else Path(ref["path"])
        require(path.is_file() and digest(path) == ref["sha256"], f"Hash mismatch: {name}: {path}")
        pins[name] = path
    splits = json.loads(pins["split"].read_text())
    split_meta = json.loads(pins["split_metadata"].read_text())
    require(dict(collections.Counter(splits.values())) == spec["selection"]["counts"], "Split counts drift")
    require(set(splits.values()) <= {"train", "val", "test"}, "Unknown split role")
    require(digest(pins["split"]) == split_meta["files"]["splits.json"], "Split metadata binding drift")
    require(set(split_meta["excluded_frames"]) == set(spec["selection"]["excluded_frames"]), "Exclusion drift")
    for name in ("nominal_sharded", "nominal_full"):
        report = json.loads(pins[name].read_text())
        frames = {r["frame"]: r for r in report["frames"]}
        require(len(frames) == len(report["frames"]) == spec["selection"]["original_frames"], "Duplicate/missing nominal records")
        bad = {k for k, v in frames.items() if v["status"] != "pass"}
        require(bad == set(spec["selection"]["excluded_frames"]), f"Nominal exclusion disagreement: {name}")
        require(set(splits) == set(frames) - bad, f"Split differs from passing frames: {name}")
    source_identity = json.loads(pins["candidate_identity"].read_text())
    require(source_identity == spec["candidate_identity"], "Candidate identity drift")
    require(source_identity["split_identity"] is None, "Historical split identity was modified")
    schema = json.loads(pins["dataset_schema"].read_text())
    require(bool(schema), "Empty dataset schema")
    rows, seen = [], set()
    all_counts = collections.Counter()
    with pins["artifact_manifest"].open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name = row["artifact"]
            require(Path(name).name == name and name not in seen, f"Unsafe/duplicate artifact: {name}")
            seen.add(name)
            all_counts[row["frame_id"]] += 1
            if row["frame_id"] in splits:
                row["split"] = splits[row["frame_id"]]
                rows.append(row)
    require(len(all_counts) == spec["selection"]["original_frames"], "Original manifest frame count drift")
    require(set(all_counts.values()) == {spec["selection"]["artifacts_per_frame"]}, "Artifact completeness drift")
    require(len(rows) == len(splits) * spec["selection"]["artifacts_per_frame"], "Selected artifact count drift")
    dataset = Path(spec["dataset_root"])
    for i, row in enumerate(rows, 1):
        path = dataset / row["artifact"]
        require(path.is_file() and path.stat().st_size == int(row["size_bytes"]), f"Missing/changed size: {path}")
        if args.verify_data:
            require(digest(path) == row["sha256"], f"Artifact hash mismatch: {path}")
        if i % 4000 == 0:
            print(f"Checked {i}/{len(rows)} artifacts; full_hash={args.verify_data}", flush=True)
    scoring = json.loads(pins["scoring_profile"].read_text())
    for seed in spec["model_seeds"]:
        metrics = json.loads(pins[f"seed_{seed}_metrics"].read_text())
        for key in ("taxonomy", "renderer", "img", "core_classes"):
            require(metrics[key] == scoring[key], f"Scoring mismatch: seed={seed} field={key}")
        require(metrics["development_only"] is True, "Unexpected model scope")
        require(metrics["splits"] == spec["selection"]["counts"], "Model split counts drift")
        require(metrics["split_source"] == "splits.json:" + spec["pins"]["split"]["sha256"][:12], "Model split binding drift")
        require(not metrics["core_classes_missing"], "Missing core class in retained result")
    out.mkdir(parents=True)
    shutil.copyfile(args.spec, out / "release.json")
    for name in ("data_card.md", "publication.md"):
        shutil.copyfile(args.spec.parent / name, out / name)
    for name, path in pins.items():
        if spec["pins"][name]["kind"] == "repository" or name.startswith("seed_") and name.endswith("_checkpoint") or name == "split":
            dest = out / "frozen" / name / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            require(digest(dest) == spec["pins"][name]["sha256"], f"Copy mismatch: {name}")
    with (out / "artifacts.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame_id", "artifact", "size_bytes", "sha256", "split"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "release": spec["release_id"], "status": "verified_development_inventory",
        "selected_frames": len(splits), "selected_artifacts": len(rows),
        "counts": spec["selection"]["counts"], "excluded_frames": len(spec["selection"]["excluded_frames"]),
        "artifact_bytes": sum(int(r["size_bytes"]) for r in rows),
        "dataset_hashes_recomputed": args.verify_data,
        "metadata_and_checkpoint_pins_verified": len(pins),
        "data_copied": False, "published": False,
        "scope": "Selected nominal records and frozen development scoring; no new quality assessment or model evaluation",
        "source_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "spec_sha256": digest(args.spec),
    }
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    files = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "package_manifest.json").write_text(json.dumps(files, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
