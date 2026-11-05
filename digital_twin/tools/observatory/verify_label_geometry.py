"""Label geometry correspondence of retained captures: `sizes` tabulates every boundable prim's diameter from the scene USD (an interpreter with pxr), `check` back-projects each capture's instances inside an allocation and judges their spans against that table."""

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import atomic_json, sha256
from observatory.label_geometry import capture_label_geometry, knobs, table_sizes

SOURCE = Path(__file__).resolve().parents[2] / "src/observatory/label_geometry.py"


def write_sizes(args):
    from pxr import Usd

    from observatory.label_geometry import sizes_table

    started = time.perf_counter()
    print(f"label geometry sizes scene={args.scene}", flush=True)
    table = sizes_table(Usd.Stage.Open(str(args.scene)))
    atomic_json(args.out, {"schema": "observatory-label-geometry-sizes-v1", "scene": str(args.scene), "scene_sha256": sha256(args.scene), "utc": datetime.now(UTC).isoformat(),
                           "source_sha256": sha256(SOURCE), "prims": len(table), "sizes": table})
    print(f"label geometry sizes prims={len(table)} elapsed_s={time.perf_counter() - started:.1f} out={args.out}", flush=True)
    return 0


def captures(args):
    """Capture directories named directly, then every frame of each named sequence in frame order."""
    rows = [(None, None, Path(path)) for path in args.capture]
    for sequence in args.sequence:
        record = json.loads((Path(sequence) / "manifest.json").read_text())
        rows += [(record["id"], frame["index"], Path(frame["manifest"]).parent) for frame in record["frames"]]
    if not rows:
        raise SystemExit("name at least one --capture or --sequence")
    return rows


def run_check(args):
    started = time.perf_counter()
    table = json.loads(args.sizes.read_text())
    sizes = table_sizes(table["sizes"])
    args.out.mkdir(parents=True, exist_ok=True)
    todo = captures(args)
    print(f"label geometry starts captures={len(todo)} sizes={args.sizes} scene={table['scene']} backend={args.backend} knobs={knobs()} out={args.out}", flush=True)
    rows, failed = [], 0
    for number, (sequence, index, directory) in enumerate(todo, 1):
        result = capture_label_geometry(directory, sizes, backend=args.backend)
        worst = result["worst"] or {}
        failed += result["status"] != "passed"
        rows.append({"sequence": sequence, "frame": index, "capture": str(directory), "status": result["status"], "checked": result["checked_instances"],
                     "violations": len(result["violations"]), "unsized": len(result["unsized"]), "worst_ratio": worst.get("ratio"), "worst_path": worst.get("path"),
                     "worst_width_m": worst.get("width_m"), "worst_diameter_m": worst.get("diameter_m")})
        if result["status"] != "passed" or number % 50 == 0 or number == len(todo):
            print(f"label geometry {number}/{len(todo)} status={result['status']} checked={result['checked_instances']} violations={len(result['violations'])} "
                  f"unsized={len(result['unsized'])} worst_ratio={worst.get('ratio', float('nan')):.3f} worst={worst.get('path')} capture={directory.name}", flush=True)
            atomic_json(args.out / "detail" / f"{directory.name}.json", result)
    frames_csv = args.out / "label_geometry_frames.csv"
    with frames_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ratios = [row["worst_ratio"] for row in rows if row["worst_ratio"] is not None]
    receipt = {
        "schema": "observatory-label-geometry-v1", "utc": datetime.now(UTC).isoformat(), "sizes": {"path": str(args.sizes), "sha256": sha256(args.sizes)}, "scene": table["scene"],
        "backend": args.backend, "knobs": knobs(), "captures": len(rows), "failed": failed,
        "worst_ratio_min": min(ratios) if ratios else None, "worst_ratio_max": max(ratios) if ratios else None,
        "frames_csv": {"path": str(frames_csv), "sha256": sha256(frames_csv)}, "elapsed_s": time.perf_counter() - started, "verifier_sha256": sha256(SOURCE),
    }
    atomic_json(args.out / "receipt.json", receipt)
    print(f"label geometry completed captures={len(rows)} failed={failed} worst_ratio_range={receipt['worst_ratio_min']}..{receipt['worst_ratio_max']} "
          f"elapsed_s={receipt['elapsed_s']:.1f} receipt={args.out / 'receipt.json'}", flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sizes = commands.add_parser("sizes", help="tabulate prim diameters from a scene USD")
    sizes.add_argument("--scene", type=Path, required=True)
    sizes.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("check", help="judge retained captures against a sizes table")
    check.add_argument("--sizes", type=Path, required=True)
    check.add_argument("--capture", action="append", default=[], help="retained capture directory (repeatable)")
    check.add_argument("--sequence", action="append", default=[], help="retained sequence directory; every frame is checked (repeatable)")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--backend", default="cuda", choices=("cuda", "numpy-test"))
    args = parser.parse_args()
    return write_sizes(args) if args.command == "sizes" else run_check(args)


if __name__ == "__main__":
    sys.exit(main())
