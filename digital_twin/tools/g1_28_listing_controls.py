"""Real-data controls for the G1-28 listing and licence rows: copy a published release, inject one defect of each kind the rows must refuse into the copy, judge the copy, and pass only when every injected defect is named."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from programs import provenance_check  # noqa: E402

SEED = int(os.environ.get("DT_SEED", "50"))
ESCAPING_PATH = os.environ.get("DT_G128_CONTROL_ESCAPING_PATH", "../outside_package.usda")
UNLISTED_NAME = os.environ.get("DT_G128_CONTROL_UNLISTED_NAME", "unlisted_control.txt")
DIFFERING_LICENCE = os.environ.get("DT_G128_CONTROL_DIFFERING_LICENCE", "public domain")
PLACEHOLDER_LICENCE = os.environ.get("DT_G128_CONTROL_PLACEHOLDER_LICENCE", "unknown")


def inject(copy: Path, rng: random.Random) -> dict[str, str]:
    """Write one duplicated, escaping, missing and unlisted listing defect and one differing and one placeholder licence into the copy, chosen among derived rows by the seeded generator."""
    manifest = copy / "asset_manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields, table = list(reader.fieldnames or []), list(reader)
    derived = sorted((entry for entry in table if provenance_check.DERIVED.match((entry.get("source") or "").strip()) and (copy / entry["path"]).is_file()), key=lambda entry: entry["path"])
    duplicate, missing, differing, placeholder = rng.sample(derived, 4)
    table.append(dict(duplicate))
    table.append({**duplicate, "path": ESCAPING_PATH})
    (copy / missing["path"]).unlink()
    (copy / UNLISTED_NAME).write_text("G1-28 control: shipped and deliberately not listed\n", encoding="utf-8")
    differing["license"], placeholder["license"] = DIFFERING_LICENCE, PLACEHOLDER_LICENCE
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    return {"duplicated": duplicate["path"], "escaping": ESCAPING_PATH, "missing": missing["path"], "unlisted": UNLISTED_NAME, "differing": differing["path"], "placeholder": placeholder["path"]}


def main(argv: list[str] | None = None) -> int:
    """Copy, inject, judge and write controls.json; exit 1 when any injected defect goes unnamed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="the published release the copy is taken from")
    parser.add_argument("--provenance", type=Path, required=True, help="the target's release_provenance.yaml")
    parser.add_argument("--work", type=Path, required=True, help="directory the mutated copy is written under")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    copy = args.work / f"{args.package.parent.parent.name}_{args.package.name}_control"
    print(f"[G128 CONTROLS start] package={args.package} copy={copy} seed={SEED}", flush=True)
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(args.package, copy, symlinks=True)
    for path in copy.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)
    copy.chmod(0o700)
    injected = inject(copy, random.Random(SEED))
    print(f"[G128 CONTROLS injected] {json.dumps(injected)}", flush=True)
    report = provenance_check.check_package(copy, provenance=yaml.safe_load(args.provenance.read_text(encoding="utf-8")))
    rows = {line["check"].rsplit(".", 1)[-1]: line for line in report["rows"]}
    listing, licence = rows["manifest_lists_each_file_once"], rows["licences_are_disposed"]
    expected = {
        "duplicated": (listing, f"{injected['duplicated']} listed 2 times"),
        "escaping": (listing, f"{injected['escaping']} leaves the package"),
        "missing": (listing, f"{injected['missing']} listed and not shipped"),
        "unlisted": (listing, f"{injected['unlisted']} shipped and not listed"),
        "differing": (licence, f"{injected['differing']}: states {DIFFERING_LICENCE!r}"),
        "placeholder": (licence, f"{injected['placeholder']}: licence {PLACEHOLDER_LICENCE!r} names no licence"),
    }
    controls = [{"defect": kind, "path": injected[kind], "row": line["check"], "row_status": line["status"], "named": any(text in detail for detail in line.get("detail") or [])} for kind, (line, text) in expected.items()]
    for control in controls:
        print(f"[G128 CONTROL {'DETECTED' if control['named'] else 'MISSED'}] defect={control['defect']} path={control['path']} row={control['row']} status={control['row_status']}", flush=True)
    result = {"package": str(args.package), "seed": SEED, "injected": injected, "controls": controls, "listing_measured": listing["measured"], "licence_measured": licence["measured"], "all_detected": all(c["named"] for c in controls), "elapsed_s": round(time.perf_counter() - started, 2)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(copy)
    print(f"[G128 CONTROLS done] all_detected={result['all_detected']} listing={listing['measured']} licence={licence['measured']} out={args.out} elapsed_s={result['elapsed_s']}", flush=True)
    return 0 if result["all_detected"] else 1


if __name__ == "__main__":
    sys.exit(main())
