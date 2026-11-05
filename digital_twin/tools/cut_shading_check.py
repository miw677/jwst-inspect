#!/usr/bin/env python3
"""Count and size the RGB and normals changes a damage makes outside its dilated mask and beyond its labelled patch, healthy against damaged render, for every view of one or more scene runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

import cupy as cp  # noqa: E402

from dtlib import cut_shading as cs  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path, help="scene attempt root, working or the attempt folder of its sealed record")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    print(f"[CUT SHADING start] runs={len(args.run)} rgb_level={cs.RGB_LEVEL} normal_level={cs.NORMAL_LEVEL} dilate_px={cs.DILATE_PX} patch_token={cs.PATCH_TOKEN} device={cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}", flush=True)
    rows = []
    for run in args.run:
        found = cs.check(run)
        if not found:
            raise SystemExit(f"refused: {run} has no healthy and damaged renders beside a damage mask")
        rows += found
        print(f"[CUT SHADING run] run={run} rows={len(found)} rgb_outside_total={sum(r['rgb_changed_outside_px'] for r in found)} rgb_beyond_patch_total={sum(r['rgb_changed_beyond_patch_px'] for r in found)} max_outside={max(r['rgb_abs_max_outside'] for r in found)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(args.out)
    args.out.with_suffix(".json").write_text(json.dumps({"levels": {"rgb": cs.RGB_LEVEL, "normals": cs.NORMAL_LEVEL, "dilate_px": cs.DILATE_PX, "patch_token": cs.PATCH_TOKEN}, "runs": [str(r) for r in args.run], "rows": len(rows)}, indent=2) + "\n", encoding="utf-8")
    print(f"[CUT SHADING done] rows={len(rows)} out={args.out} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
