"""Build the rasterized-arm interface: certificates from sealed run records into the interface folder DT_RASTER_ARM_INTERFACE names, and the publication bundle verbatim from a commit.

certificates: copy each scene's fixture certificate and edge table from its sealed lane_fixtures_v1 record and its
display gain table from its sealed raster_tradeoff_v1 record into <interface>/certificates/<scene>/, with a
manifest of every file's sha256 and source. A record path under private scratch is refused.
bundle: write the capture program, its pinned environment and builder, the lane catalogue, the contract and the
certificates exactly as a commit holds them into a publication source directory, with REPRODUCE.json naming that commit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
INTERFACE = Path(os.environ.get("DT_RASTER_ARM_INTERFACE", "interface/raster_arm_v2"))
RECORDS = Path(os.environ.get("DT_RECORDS_RUNS", "/data/groups/digital_twin/records/runs"))
PRIVATE = re.compile(r"^/(data/scratch2?|home)/")
BUNDLE_FILES = {
    "src/programs/nvdiffrast_capture.py": "programs/nvdiffrast_capture.py",
    "environment/raster-nvdiffrast.requirements.lock": "environment/raster-nvdiffrast.requirements.lock",
    "tools/build_raster_env.sh": "tools/build_raster_env.sh",
    "tools/raster_env_freeze.py": "tools/raster_env_freeze.py",
    "config/lanes/raster_lanes_v1.yaml": "config/raster_lanes_v1.yaml",
}


def sha256_of(path: Path) -> str:
    """Streamed sha256 of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sealed_run(record: Path, run_id: str) -> Path:
    """The run directory inside a sealed record, refusing anything outside the records tree or without its seal."""
    record = record.resolve()
    if PRIVATE.match(str(record)) or RECORDS.resolve() not in record.parents:
        raise SystemExit(f"refused: {record} is not a sealed record under {RECORDS}")
    if not (record / "seal.json").is_file():
        raise SystemExit(f"refused: {record} carries no seal.json")
    run = record / "attempt" / "outputs" / "runs" / run_id
    if not (run / "reports").is_dir():
        raise SystemExit(f"refused: {run} has no reports directory")
    return run


def certificates(args: argparse.Namespace) -> int:
    """Copy each scene's certificate, edge table and display gains into the interface folder with a manifest."""
    out = PACKAGE_ROOT / INTERFACE / "certificates"
    rows = []
    for spec in args.scene:
        scene, fixtures_record, fixtures_run, tradeoff_record, tradeoff_run = spec.split(",")
        fixtures = sealed_run(Path(fixtures_record), fixtures_run)
        tradeoff = sealed_run(Path(tradeoff_record), tradeoff_run)
        target = out / scene
        target.mkdir(parents=True, exist_ok=True)
        print(f"[CERT start] scene={scene} fixtures={fixtures} tradeoff={tradeoff}", flush=True)
        for source, name in ((fixtures / "reports" / "fixture_certificate.json", "fixture_certificate.json"), (fixtures / "reports" / "certificate.csv", "certificate.csv"), (tradeoff / "reports" / "display_gain.csv", "display_gain.csv"), (tradeoff / "reports" / "normal_inputs_equality.csv", "normal_inputs_equality.csv")):
            if not source.is_file():
                raise SystemExit(f"refused: {source} is missing")
            shutil.copyfile(source, target / name)
            rows.append({"path": f"{scene}/{name}", "bytes": (target / name).stat().st_size, "sha256": sha256_of(target / name), "source": str(source)})
            print(f"[CERT copy] {scene}/{name} sha256={rows[-1]['sha256'][:16]} source={source}", flush=True)
        certificate = json.loads((target / "fixture_certificate.json").read_text(encoding="utf-8"))
        print(f"[CERT scene] scene={scene} release={certificate['release']['path']} reference_gain_ratio={certificate.get('reference_gain_ratio')} lanes={len(certificate.get('lanes') or [])}", flush=True)
    with (out / "MANIFEST.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256", "source"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[CERT done] files={len(rows)} manifest={out / 'MANIFEST.csv'}", flush=True)
    return 0


def git_bytes(commit: str, path: str) -> bytes:
    """One file exactly as the commit holds it."""
    return subprocess.run(["git", "-C", str(PACKAGE_ROOT), "show", f"{commit}:digital_twin/{path}"], check=True, capture_output=True).stdout


def bundle(args: argparse.Namespace) -> int:
    """Write the publication source directory verbatim from one commit, with its reproduction record."""
    commit = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "rev-parse", args.commit], check=True, capture_output=True, text=True).stdout.strip()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty")
    # --full-tree makes the path and the names relative to the repository root, not to this package directory
    listed = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "ls-tree", "-r", "--name-only", "--full-tree", commit, "--", f"digital_twin/{INTERFACE}"], check=True, capture_output=True, text=True).stdout.split()
    files = {**BUNDLE_FILES, **{p.removeprefix("digital_twin/"): p.removeprefix(f"digital_twin/{INTERFACE}/") for p in listed}}
    if not listed:
        raise SystemExit(f"refused: commit {commit} holds nothing under digital_twin/{INTERFACE}")
    print(f"[BUNDLE start] commit={commit} files={len(files)} interface_files={len(listed)} out={out}", flush=True)
    for source, name in sorted(files.items()):
        data = git_bytes(commit, source)
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
        print(f"[BUNDLE file] {name} bytes={len(data)} from={source}", flush=True)
    inputs = []
    for scene_dir in sorted((out / "certificates").iterdir()):
        if scene_dir.is_dir():
            release = json.loads((scene_dir / "fixture_certificate.json").read_text(encoding="utf-8"))["release"]
            inputs.append({"path": release["path"], "sha256": release["sha256"]})
    reproduce = {
        "schema": "jwst-asset-reproduce-v1",
        "repository": "jwst-inspect/jwst_inspect",
        "commit": commit,
        "entry_point": f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && DT_RASTER_ARM_INTERFACE={INTERFACE} python tools/build_raster_arm_interface.py bundle --commit {commit} --out <empty directory>",
        "environment": "kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; the capture program runs in the environment tools/build_raster_env.sh builds from environment/raster-nvdiffrast.requirements.lock",
        "run_record": f"git:{commit}",
        "inputs": inputs,
        "note": args.note,
    }
    (out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=2) + "\n", encoding="utf-8")
    print(f"[BUNDLE done] commit={commit} files={len(files) + 1} inputs={len(inputs)} reproduce={out / 'REPRODUCE.json'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cert = sub.add_parser("certificates", help="copy certificates and display gains from sealed records into the interface folder")
    cert.add_argument("--scene", action="append", required=True, help="scene,fixtures_record,fixtures_run,tradeoff_record,tradeoff_run")
    pack = sub.add_parser("bundle", help="write the publication source directory verbatim from one commit")
    pack.add_argument("--commit", required=True)
    pack.add_argument("--out", required=True)
    pack.add_argument("--note", default="")
    args = parser.parse_args(argv)
    return certificates(args) if args.command == "certificates" else bundle(args)


if __name__ == "__main__":
    sys.exit(main())
