"""Build or check a provisional A3b untimed image handoff; never claim receiver approval."""
import argparse
import copy
import getpass
import hashlib
from types import ModuleType
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from PIL import Image

PROFILE = "a3b_independent_views_v0_provisional"
CONTRACTS = (
    "observation_candidate_v0_draft.schema.json",
    "temporal_proposal_v0_draft.schema.json",
    "field_privilege_register_v2.json",
    "field_definition_inventory_v2_draft.json",
    "inspector_sensor_reference_v1.json",
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def within(root, relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(),
            "Bundle paths must be nonempty and relative")
    root = Path(root).resolve()
    path = root / relative
    require(not path.is_symlink() and path.resolve().is_relative_to(root),
            "Bundle path escapes its root or is a symlink")
    return path


def load_source(path):
    """Execute reviewed source without reading or writing bytecode caches."""
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def load_validator(bundle):
    module = load_source(bundle / "receiver/validate_a3_draft.py")
    module.INTERFACE = bundle / "contracts"
    return module


def validate_calibration(bundle, mapping):
    """Recompute source-derived calibration using the generation conversion rules."""
    contract = load_source(bundle / "receiver/inspector_camera_contract.py")
    expected = contract.load_contract(
        bundle / "calibration/inspector_spec.yaml", mapping["stage_meters_per_unit"],
        mount=mapping["mount_reference"]["name"])
    # The original source path is audit provenance; relocation must remain valid.
    for key, value in expected.items():
        if key != "source":
            require(mapping.get(key) == value, "Calibration disagrees with pinned specification: " + key)


def check(bundle, expected_manifest=None):
    """Read every image; validate the provisional contract and all recorded bytes."""
    bundle = Path(bundle).resolve()
    manifest_path = bundle / "manifest.json"
    manifest_hash = digest(manifest_path)
    if expected_manifest:
        require(manifest_hash == expected_manifest, "Unexpected manifest SHA256")
    manifest = read(manifest_path)
    require(manifest["profile"] == PROFILE, "Unsupported handoff profile")
    require(manifest["receiver_acceptance"] == "pending" and manifest["contract_agreement"] == "proposed_for_handoff", "Bundle cannot assert receiver acceptance")
    require(manifest["frames"] == 10 and manifest["renderer"] in ("rt", "pt"), "Expected ten frames and a named renderer")
    files = manifest["files"]
    required = {"samples.json", "source_mapping.json", "README.md",
                "receiver/a3b_handoff.py", "receiver/validate_a3_draft.py",
                "receiver/inspector_camera_contract.py",
                "calibration/inspector_spec.yaml", "calibration/inspector_camera_mapping.json"}
    required.update("contracts/" + name for name in CONTRACTS)
    require(required <= set(files), "Manifest omits required bundle files")
    actual_files = {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()}
    require(actual_files == set(files) | {"manifest.json"}, "Unlisted or missing bundle files")
    for name, expected in files.items():
        require(digest(within(bundle, name)) == expected, "Payload hash mismatch: " + name)
    # Only load the bundled validator after verifying its recorded bytes.
    validator = load_validator(bundle)
    mapping = read(bundle / "calibration/inspector_camera_mapping.json")
    require(mapping["source_sha256"] == digest(bundle / "calibration/inspector_spec.yaml"),
            "Calibration source hash mismatch")
    validate_calibration(bundle, mapping)
    source = read(bundle / "source_mapping.json")
    samples = read(bundle / "samples.json")
    require(len(samples) == len(source["frames"]) == 10, "Expected ten samples and source mappings")
    require(source["generation_status"] == "completed" and source["new_render"] is False,
            "Incorrect original generation status")
    seen = set()
    for index, (sample, origin) in enumerate(zip(samples, source["frames"])):
        require(set(sample) == {"observation", "temporal"}, "Unexpected sample fields")
        observation = sample["observation"]
        validator.validate_observation(observation)
        validator.validate_temporal(sample["temporal"])
        require(sample["temporal"]["profile"] == "independent_views", "No authored times on actual images")
        sample_id = observation["routing"]["sample_id"]
        require(sample_id not in seen and sample_id == origin["sample_id"], "Sample identity mismatch")
        seen.add(sample_id)
        require(observation["routing"]["renderer"] == manifest["renderer"], "Renderer mismatch")
        rgb = observation["model_inputs"]["rgb"]
        require(rgb["asset_ref"] == f"rgb_{manifest['renderer']}_{index:04d}.png", "Image/frame mismatch")
        relative = "images/" + rgb["asset_ref"]
        require(relative == origin["image"] and files[relative] == origin["image_sha256"],
                "Source mapping disagrees with image")
        require(origin["frame_index"] == index, "Source frame index mismatch")
        checkpoint = read(within(bundle, origin["checkpoint"]))
        require(checkpoint["frame_id"] == index and
                checkpoint["artifacts"][rgb["asset_ref"]] == origin["image_sha256"] and
                checkpoint["artifacts"][f"frame_{index:04d}.json"] == origin["frame_sha256"],
                "Original checkpoint disagrees with selected image")
        with Image.open(within(bundle, relative)) as image:
            image.load()
            require(image.mode in ("RGB", "RGBA"), "Unsupported image encoding")
            require(image.size == tuple(mapping["resolution"]) == (rgb["width"], rgb["height"]),
                    "Image dimensions disagree with pinned camera")
            require(rgb["encoding"] == ("rgb8" if image.mode == "RGB" else "rgba8"),
                    "Image encoding mismatch")
    return {
        "profile": PROFILE, "status": "pass", "frames_loaded": 10,
        "manifest_sha256": manifest_hash, "files_verified": len(files),
        "image_availability": "available", "sensor_timing": "not_emitted",
        "pose_estimates": "not_supplied", "receiver_acceptance": "pending",
        "operational_ready": False, "image_quality_assessed": False,
    }


def build(repo, attempt, output, renderer):
    """Package the first ten frames from one completed inspector-camera attempt."""
    repo, attempt, output = Path(repo).resolve(), Path(attempt).resolve(), Path(output).resolve()
    require(renderer in ("rt", "pt"), "Choose RT or PT explicitly")
    trial = read(attempt / "fresh30/result.json")
    require("|COMPLETED|0:0|" in trial["accounting"] and trial["launch"]["status"] == "pass",
            "Source run did not complete successfully")
    run = Path(trial["run"]).resolve()
    require(run.is_relative_to(attempt), "Source run must belong to selected attempt")
    for name in ("nominal_validation.json", "schema_validation.json"):
        require(read(run / name)["status"] == "pass", "Source output validation failed")
    source_bundle = attempt / "fresh30/bundle"
    source_hashes = read(source_bundle / "source_hashes.json")
    for name in ("inspector_spec.yaml", "inspector_camera_mapping.json"):
        require(digest(source_bundle / name) == source_hashes[name], "Pinned source mismatch: " + name)
    mapping = read(source_bundle / "inspector_camera_mapping.json")
    require(mapping["source_sha256"] == digest(source_bundle / "inspector_spec.yaml"),
            "Mapping references another inspector specification")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "contracts", "calibration", "receiver", "audit/checkpoints"):
        (output / folder).mkdir(parents=True)
    for name in CONTRACTS:
        shutil.copy2(repo / "benchmark/interface" / name, output / "contracts" / name)
    for name in ("inspector_spec.yaml", "inspector_camera_mapping.json"):
        shutil.copy2(source_bundle / name, output / "calibration" / name)
    shutil.copy2(repo / "benchmark/src/validation/validate_a3_draft.py",
                 output / "receiver/validate_a3_draft.py")
    shutil.copy2(repo / "benchmark/src/generation/inspector_camera_contract.py",
                 output / "receiver/inspector_camera_contract.py")
    shutil.copy2(Path(__file__), output / "receiver/a3b_handoff.py")
    examples = read(repo / "benchmark/interface/fixtures/a3_draft.json")
    samples, origins = [], []
    for index in range(10):
        name = f"rgb_{renderer}_{index:04d}.png"
        image_path = run / "dataset" / name
        checkpoint_path = run / "dataset" / f"checkpoint_{index:04d}.json"
        checkpoint = read(checkpoint_path)
        require(checkpoint["frame_id"] == index and checkpoint["artifacts"][name] == digest(image_path),
                "Selected RGB failed original checkpoint verification")
        frame_path = run / "dataset" / f"frame_{index:04d}.json"
        require(checkpoint["artifacts"][frame_path.name] == digest(frame_path),
                "Source frame metadata failed checkpoint verification")
        frame = read(frame_path)
        require(frame["frame_id"] == index, "Source frame identity mismatch")
        shutil.copy2(image_path, output / "images" / name)
        checkpoint_relative = f"audit/checkpoints/{checkpoint_path.name}"
        shutil.copy2(checkpoint_path, output / checkpoint_relative)
        with Image.open(image_path) as image:
            width, height = image.size
            require(image.mode in ("RGB", "RGBA"), "Unsupported source image")
            encoding = "rgb8" if image.mode == "RGB" else "rgba8"
        packet = copy.deepcopy(examples["observation"])
        sample_id = run.name + f"/frame-{index:04d}"
        packet["routing"].update(sample_id=sample_id, renderer=renderer)
        packet["model_inputs"]["rgb"].update(asset_ref=name, width=width, height=height, encoding=encoding)
        samples.append({"observation": packet, "temporal": copy.deepcopy(examples["independent_views"])})
        origins.append({"sample_id": sample_id, "frame_index": index, "image": "images/" + name,
                        "image_sha256": digest(image_path), "frame_sha256": digest(frame_path),
                        "checkpoint": checkpoint_relative, "dataset_contract": frame["dataset_contract"]})
    write(output / "samples.json", samples)
    write(output / "source_mapping.json", {
        "generation_status": "completed", "new_render": False, "source_attempt": str(attempt),
        "source_run": str(run), "gpu_job": trial["job_id"],
        "generation_execution": read(attempt / "execution_manifest.json"),
        "source_bundle_hashes_sha256": digest(source_bundle / "source_hashes.json"),
        "packager_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "frames": origins,
    })
    (output / "README.md").write_text(
        "# Provisional Group 3 handoff: ten independent views\n\n"
        "This is a review proposal, not an approved timed G2-16 mission packet. "
        "Actual RGB is available; sensor acquisition/arrival times, episodes and estimates are not supplied. "
        "The temporal sidecar describes absence of a timed stream, not absence of the image. "
        "No demonstration timestamps or simulator truth are used as model inputs.\n\n"
        "samples.json contains ten observation/temporal pairs. Resolve each RGB asset_ref under images/. "
        "Only decoded RGB pixels are candidate model input; routing, timing, calibration, contracts and audit "
        "files stay outside model tensors. RT/PT is a proposal, not granted permission. "
        "The reference mounts were not applied to a flown inspector.\n\n"
        "source_mapping.json preserves original paths as audit strings; the checker does not need those paths. "
        "Original checkpoint sidecars list other source-run payloads; only the selected RGB is packaged. "
        "Hashes verify this saved sample, not byte-identical regeneration.\n\n"
        "Run under a CPU Slurm allocation with Python, Pillow, jsonschema and PyYAML. Use a trusted copy of the checker "
        "from the reviewed source commit; alternatively verify this package's manifest hash through the handoff "
        "channel before running bundled code. The checker does not install dependencies.\n\n"
        "python receiver/a3b_handoff.py check --bundle . --expected-manifest <SHA256> "
        "--receipt /data/scratch/$USER/a3b-receipt.json --purpose receiver_smoke\n\n"
        "Write the receipt outside this bundle. It records actor, code, command, inputs and verdict. "
        "A Group 2 self-check is not Group 3 consumption or acceptance. "
        "Group 3 should return its receipt and proposed contract changes; prior agreement is not needed "
        "to inspect this package. No image-quality assessment runs.\n")
    write(output / "manifest.json", {
        "profile": PROFILE, "frames": 10, "renderer": renderer,
        "receiver_acceptance": "pending", "contract_agreement": "proposed_for_handoff",
        "files": {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()},
    })
    return check(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--repo", type=Path, required=True)
    build_parser.add_argument("--attempt", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument("--renderer", choices=("rt", "pt"), required=True)
    check_parser = sub.add_parser("check")
    check_parser.add_argument("--bundle", type=Path, required=True)
    check_parser.add_argument("--expected-manifest")
    check_parser.add_argument("--receipt", type=Path, required=True)
    check_parser.add_argument("--purpose", choices=("producer_self_check", "receiver_smoke"), required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Use a CPU Slurm allocation")
    if args.command == "build":
        print(json.dumps(build(args.repo, args.attempt, args.output, args.renderer), indent=2))
        return
    receipt = args.receipt.resolve()
    if receipt.is_relative_to(args.bundle.resolve()):
        parser.error("Write the receipt outside the immutable input bundle")
    if receipt.exists():
        parser.error("Choose a fresh receipt path")
    result = {
        "actor": getpass.getuser(), "purpose": args.purpose,
        "groups": subprocess.check_output(["id", "-nG"], text=True).strip().split(),
        "utc": datetime.now(timezone.utc).isoformat(), "slurm_job": os.environ["SLURM_JOB_ID"],
        "command": sys.argv, "checker_sha256": digest(__file__), "bundle": str(args.bundle.resolve()),
        "receiver_acceptance": "pending", "operational_ready": False,
    }
    try:
        result.update(check(args.bundle, args.expected_manifest))
    except Exception as exc:
        result.update(status="fail", error=str(exc))
    write(receipt, result)
    print(json.dumps(result, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
