#!/usr/bin/env python
"""Judge every texture wired into a shader normal input on one or more stages and write the verdicts as CSV."""

from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import json
import time
from pathlib import Path

from pxr import Usd

from dtlib import normal_maps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    with (args.out / "normal_map_audit.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["stage", *[f.name for f in dataclasses.fields(normal_maps.NormalMapRow)]]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for stage_path in args.stage:
            start = time.perf_counter()
            print(f"[NORMALS open] stage={stage_path} spread_max={normal_maps.GRAYSCALE_SPREAD_MAX} below_max={normal_maps.BELOW_SURFACE_FRACTION_MAX}", flush=True)
            rows = normal_maps.audit(Usd.Stage.Open(str(stage_path)))
            for row in rows:
                writer.writerow({"stage": str(stage_path), **dataclasses.asdict(row)})
            counts = dict(collections.Counter(r.verdict for r in rows))
            summary.append({"stage": str(stage_path), "inputs": len(rows), "verdicts": counts, "passed": not normal_maps.defects(rows)})
            print(f"[NORMALS done] stage={stage_path.name} inputs={len(rows)} verdicts={counts} elapsed_s={time.perf_counter() - start:.1f}", flush=True)
    (args.out / "normal_map_audit.json").write_text(json.dumps({"thresholds": {"spread_max": normal_maps.GRAYSCALE_SPREAD_MAX, "below_max": normal_maps.BELOW_SURFACE_FRACTION_MAX}, "stages": summary}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
