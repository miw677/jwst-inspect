"""Verify a complete external release or delegate inference to its pinned CLI.

Verification uses only the standard library. It does not load tensors, infer,
download artifacts, import a trainer, or claim cross-device numerical parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

SELECTED_MANIFEST_SHA256 = "626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9"
REQUIRED_FILES = frozenset({
    "weights", "trainer_source", "taxonomy", "selection_record",
    "model_code", "inference_code", "cli_code", "parity_receipt",
})


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contained_file(root: Path, record: dict) -> Path:
    """Resolve an immutable member without allowing parent, drive or symlink escape."""
    if set(record) != {"path", "sha256"}:
        raise ValueError("Expected a path and SHA256 file record")
    name, digest = record["path"], record["sha256"]
    if not isinstance(name, str) or not isinstance(digest, str):
        raise ValueError("File identity fields must be strings")
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
        raise ValueError("Only contained portable relative paths are accepted")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Expected a lowercase SHA256")
    path = (root / name).resolve()
    path.relative_to(root.resolve())
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Missing or modified release file: {name}")
    return path


def verify_bundle(bundle: Path, manifest_sha256: str = SELECTED_MANIFEST_SHA256) -> dict:
    """Verify all eight required files, including historical provenance source."""
    root = bundle.resolve()
    manifest_path = root / "manifest.json"
    if sha256(manifest_path) != manifest_sha256:
        raise ValueError("Manifest differs from the external immutable pin")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "unet-portable-inference-v1":
        raise ValueError("Unsupported release schema")
    files = manifest.get("files", {})
    if set(files) != REQUIRED_FILES:
        raise ValueError("Complete eight-file release inventory is required")
    paths = {key: contained_file(root, record) for key, record in files.items()}
    return {"manifest": manifest, "manifest_sha256": manifest_sha256, "paths": paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "infer"):
        command = commands.add_parser(name)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--manifest-sha256", default=SELECTED_MANIFEST_SHA256)
        if name == "infer":
            command.add_argument("--image", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    release = verify_bundle(args.bundle, args.manifest_sha256)
    if args.command == "verify":
        print(json.dumps({"byte_integrity_passed": True, "files": len(release["paths"]),
                          "manifest_sha256": release["manifest_sha256"],
                          "model_id": release["manifest"]["model_id"],
                          "inference_or_tensor_load_performed": False}))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    # Execute the complete external bundle's code, preserving its path/hash guard.
    subprocess.run([
        sys.executable, str(release["paths"]["cli_code"]),
        "--manifest", str(args.bundle.resolve() / "manifest.json"),
        "--manifest-sha256", args.manifest_sha256,
        "--image", str(args.image.resolve()), "--output", str(args.output.resolve()),
        "--device", args.device,
    ], check=True)


if __name__ == "__main__":
    main()
