"""Consumer check of the published rasterized arm: render certified fixture views with the published capture program and compare every buffer with the certified run's digests.

The capture program is deterministic, so the published copy, run in the environment its lock builds, must reproduce
the certified frames bit for bit: same stage, same views, same frame and clipping. Each scene's certified capture is
read from its sealed lane_fixtures_v1 record; nothing is read from the repository's own copy of the program. Runs on
an allocated device; the report lands in the given attempt root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RASTER_PYTHON = os.environ.get("DT_RASTER_ENV_PYTHON", f"/data/scratch/{os.environ.get('USER', 'unknown')}/envs/raster-nvdiffrast/bin/python")
TIMED_RENDERS = int(os.environ.get("DT_RASTER_ARM_CHECK_TIMED_RENDERS", "1"))


def check_scene(interface: Path, record: Path, lane: str, repeat: int, out: Path, python: str) -> dict:
    """Render one scene's certified views with the published program and compare each buffer's digest."""
    certified_dir = record / "attempt" / "outputs" / "captures" / f"repeat_{repeat}" / lane
    certified = json.loads((certified_dir / "nvdiffrast_capture.json").read_text(encoding="utf-8"))
    near, far = certified["captures"][0]["clipping_range"]
    out_dir = out / record.name / lane
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "nvdiffrast_capture.json"
    argv = [python, str(interface / "programs" / "nvdiffrast_capture.py"), "--stage", certified["stage"], "--views", str(certified_dir / "views.json"), "--out-dir", str(out_dir), "--report", str(report), "--width", str(certified["width"]), "--height", str(certified["height"]), "--clipping", f"{near},{far}", "--timed-renders", str(TIMED_RENDERS)]
    print(f"[CHECK start] record={record.name} lane={lane} repeat={repeat} views={len(certified['captures'])} px={certified['width']}x{certified['height']} stage={certified['stage']}", flush=True)
    started = time.perf_counter()
    with (out_dir / "nvdiffrast_capture.log").open("w", encoding="utf-8") as log, subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"}) as process:
        for line in process.stdout:
            log.write(line)
            if line.startswith(("[NVDR view]", "[NVDR done]", "[NVDR start]")):
                print(line.rstrip(), flush=True)
        returncode = process.wait()
    if returncode != 0 or not report.is_file():
        raise SystemExit(f"the published program failed on {record.name}: returncode={returncode} log={out_dir / 'nvdiffrast_capture.log'}")
    rendered = {c["view"]: c for c in json.loads(report.read_text(encoding="utf-8"))["captures"]}
    rows = []
    for capture in certified["captures"]:
        for name, buffer in capture["buffers"].items():
            got = rendered.get(capture["view"], {}).get("buffers", {}).get(name, {}).get("sha256")
            rows.append({"view": capture["view"], "buffer": name, "certified_sha256": buffer["sha256"], "published_sha256": got, "match": got == buffer["sha256"]})
    result = {"record": str(record), "lane": lane, "repeat": repeat, "stage": certified["stage"], "views": len(certified["captures"]), "buffers": len(rows), "matches": sum(r["match"] for r in rows), "elapsed_s": round(time.perf_counter() - started, 1), "report": str(report), "rows": rows}
    print(f"[CHECK done] record={record.name} lane={lane} buffers={result['buffers']} matches={result['matches']} elapsed_s={result['elapsed_s']}", flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interface", type=Path, required=True, help="the published interface version directory")
    parser.add_argument("--scene", action="append", required=True, help="sealed_record,lane: a certified capture of one lane in a sealed lane_fixtures_v1 record")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="attempt root the renders and report are written to")
    parser.add_argument("--python", default=RASTER_PYTHON)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("the consumer check renders on an allocated device; run it inside a Slurm allocation")
    program = args.interface / "programs" / "nvdiffrast_capture.py"
    if not program.is_file():
        raise SystemExit(f"no published capture program at {program}")
    print(f"[CHECK run] interface={args.interface} program={program} python={args.python} job={os.environ['SLURM_JOB_ID']} scenes={len(args.scene)}", flush=True)
    results = [check_scene(args.interface, Path(record), lane, args.repeat, args.out / "outputs", args.python) for record, lane in (s.split(",") for s in args.scene)]
    publication = args.interface / "PUBLICATION.json"
    manifest_sha256 = json.loads(publication.read_text(encoding="utf-8")).get("manifest_sha256") if publication.is_file() else None
    summary = {"schema": "raster-arm-consumer-check-v1", "interface": str(args.interface), "manifest_sha256": manifest_sha256, "program": str(program), "program_sha256": hashlib.sha256(program.read_bytes()).hexdigest(), "python": args.python, "slurm_job_id": os.environ["SLURM_JOB_ID"], "scenes": results, "passed": all(r["matches"] == r["buffers"] for r in results)}
    path = args.out / "outputs" / "consumer_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[CHECK {'PASSED' if summary['passed'] else 'FAILED'}] scenes={len(results)} buffers={sum(r['buffers'] for r in results)} matches={sum(r['matches'] for r in results)} report={path}", flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
