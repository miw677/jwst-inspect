"""Render the Storm drop and keep lanes twice on one preset of a raster_tradeoff_v1 attempt and compare repeat against repeat and drop against keep on the radiance buffers; run from the package root inside a GPU grant with PYTHONPATH=src."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from dtlib import lanes, raster

ATTEMPT = Path(sys.argv[1])
PRESET = os.environ.get("DT_DIAG_PRESET", "sunshield_backlit")
REPEATS = int(os.environ.get("DT_DIAG_REPEATS", "2"))
CATALOGUE = lanes.load_catalogue(Path("config/lanes/raster_lanes_v1.yaml"))
OUT = ATTEMPT / "outputs" / "diagnostics" / "storm_repeat" / PRESET
print(f"[DIAG start] attempt={ATTEMPT.name} preset={PRESET} repeats={REPEATS} out={OUT} job={os.environ.get('SLURM_JOB_ID')}", flush=True)
buffers = {}
for lane_id in ("storm_preview", "storm_preview_normals"):
    held = ATTEMPT / "outputs" / "captures" / "repeat_0" / PRESET / lane_id
    report = json.loads((held / "storm_capture.json").read_text(encoding="utf-8"))
    record = json.loads((Path(report["stage"]).with_suffix(".json")).read_text(encoding="utf-8"))
    views = json.loads((held / "views.json").read_text(encoding="utf-8"))
    near, far = report["captures"][0]["clipping_range"]
    buffers[(lane_id, "run_of_record")] = {c["view"]: np.load(held / c["buffers"]["HdrColor"]["path"]) for c in report["captures"]}
    for repeat in range(REPEATS):
        out_dir = OUT / f"{lane_id}__repeat_{repeat}"
        result = raster.capture_storm(CATALOGUE[lane_id], stage=Path(report["stage"]), views=views, out_dir=out_dir, width=report["width"], height=report["height"], clipping=(near, far), radiance_scale=float(record["radiance_scale"]))
        if not result.ok:
            raise SystemExit(f"storm capture failed: {result.reason} log={result.log_path}")
        buffers[(lane_id, f"repeat_{repeat}")] = {c["view"]: np.load(out_dir / c["buffers"]["HdrColor"]["path"]) for c in result.payload["captures"]}
        print(f"[DIAG capture] lane={lane_id} repeat={repeat} views={len(views)} out={out_dir}", flush=True)


def differing(a, b):
    """Pixels that differ between two sets of radiance buffers, summed over the views they share."""
    return int(sum(int((np.abs(a[v][..., :3] - b[v][..., :3]).max(-1) > 0).sum()) for v in a))


pairs = [(("storm_preview", "repeat_0"), ("storm_preview", "repeat_1")), (("storm_preview_normals", "repeat_0"), ("storm_preview_normals", "repeat_1")), (("storm_preview", "run_of_record"), ("storm_preview", "repeat_0")), (("storm_preview", "repeat_0"), ("storm_preview_normals", "repeat_0")), (("storm_preview", "run_of_record"), ("storm_preview_normals", "run_of_record"))]
rows = [{"a": "/".join(a), "b": "/".join(b), "views": len(buffers[a]), "differing_pixels": differing(buffers[a], buffers[b])} for a, b in pairs]
for row in rows:
    print(f"[DIAG pair] {row['a']} vs {row['b']} views={row['views']} differing_pixels={row['differing_pixels']}", flush=True)
(OUT / "storm_repeat.json").write_text(json.dumps({"attempt": str(ATTEMPT), "preset": PRESET, "job": os.environ.get("SLURM_JOB_ID"), "pairs": rows}, indent=2) + "\n", encoding="utf-8")
print(f"[DIAG done] report={OUT / 'storm_repeat.json'}", flush=True)
