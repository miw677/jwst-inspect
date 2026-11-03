"""We turn the per-frame render timings that capture writes into frames.jsonl into per-frame and per-episode cost tables (H.4 item 5, feeding I.5)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from r2p_harness.knobs import knob_float

FRAMES_FILE = "frames.jsonl"
COST_KEY = "render_cost"
FRAME_COLUMNS = (
    "source", "episode_id", "frame_id", "control_step", "realtime_s", "pathtraced_s", "pathtraced_over_realtime",
    "samples_per_pixel", "width", "height", "realtime_renderer", "pathtraced_renderer",
    "pt_wait", "pathtraced_progression", "pathtraced_total_spp", "pathtraced_wait_updates",
)
# the D6 evidence a capture records beside its timings since the path-traced wait existed; an older frame leaves them empty
D6_KEYS = ("pt_wait", "pathtraced_progression", "pathtraced_total_spp", "pathtraced_wait_updates")
EPISODE_COLUMNS = (
    "source", "episode_id", "frames", "samples_per_pixel", "width", "height",
    "realtime_mean_s", "realtime_median_s", "realtime_p95_s",
    "pathtraced_mean_s", "pathtraced_median_s", "pathtraced_p95_s", "pathtraced_total_s",
    "pathtraced_over_realtime_median",
)


def frame_costs(frames_path: Path) -> list[dict]:
    """We return one row per committed frame of FRAMES_PATH, refusing a frame without timings or with a non-finite or negative time."""
    rows = []
    with Path(frames_path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            frame = json.loads(line)
            cost = frame.get(COST_KEY)
            if not isinstance(cost, dict):
                raise ValueError(f"render_cost: {frames_path} line {number} (frame_id={frame.get('frame_id')}) has no {COST_KEY!r}; it was captured before H.4 timing existed")
            realtime, pathtraced = float(cost["realtime_s"]), float(cost["pathtraced_s"])
            for name, value in (("realtime_s", realtime), ("pathtraced_s", pathtraced)):
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"render_cost: {frames_path} line {number} has {name}={value}")
            width, height = cost["resolution"]
            rows.append({
                "source": Path(frames_path).as_posix(), "episode_id": str(frame["episode_id"]),
                "frame_id": int(frame["frame_id"]), "control_step": int(frame["control_step"]),
                "realtime_s": realtime, "pathtraced_s": pathtraced,
                "pathtraced_over_realtime": pathtraced / realtime if realtime > 0 else "",
                "samples_per_pixel": int(cost["samples_per_pixel"]), "width": int(width), "height": int(height),
                "realtime_renderer": str(cost["realtime_renderer"]), "pathtraced_renderer": str(cost["pathtraced_renderer"]),
                **{key: "" if cost.get(key) is None else cost[key] for key in D6_KEYS},
            })
    return rows


def episode_costs(rows: list[dict]) -> list[dict]:
    """We summarise frame rows per (source, episode), refusing an episode whose frames mix render settings."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["episode_id"]), []).append(row)
    quantile = knob_float("R2P_RENDER_COST_QUANTILE", 0.95)
    summaries = []
    for (source, episode_id), members in groups.items():
        settings = {(m["samples_per_pixel"], m["width"], m["height"]) for m in members}
        if len(settings) != 1:
            raise ValueError(f"render_cost: episode {episode_id} of {source} mixes render settings {sorted(settings)}")
        spp, width, height = settings.pop()
        rt = [m["realtime_s"] for m in members]
        pt = [m["pathtraced_s"] for m in members]
        ratios = [m["pathtraced_over_realtime"] for m in members if m["pathtraced_over_realtime"] != ""]
        summaries.append({
            "source": source, "episode_id": episode_id, "frames": len(members),
            "samples_per_pixel": spp, "width": width, "height": height,
            "realtime_mean_s": sum(rt) / len(rt), "realtime_median_s": _quantile(rt, 0.5), "realtime_p95_s": _quantile(rt, quantile),
            "pathtraced_mean_s": sum(pt) / len(pt), "pathtraced_median_s": _quantile(pt, 0.5), "pathtraced_p95_s": _quantile(pt, quantile),
            "pathtraced_total_s": sum(pt),
            "pathtraced_over_realtime_median": _quantile(ratios, 0.5) if ratios else "",
        })
    return summaries


def _quantile(values: list[float], q: float) -> float:
    """We return the linearly interpolated Q quantile (numpy's default method) of a non-empty list."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def find_frames(paths: list[Path]) -> list[Path]:
    """We expand each path to frames.jsonl files: a file is taken as is, a directory is searched recursively."""
    found = []
    for path in paths:
        path = Path(path)
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            found.extend(sorted(path.rglob(FRAMES_FILE)))
        else:
            raise FileNotFoundError(f"render_cost: {path} does not exist")
    if not found:
        raise FileNotFoundError(f"render_cost: no {FRAMES_FILE} under {[p.as_posix() for p in paths]}")
    return found


def write_tables(rows: list[dict], summaries: list[dict], out_dir: Path) -> dict:
    """We write render_cost_frames.csv and render_cost_episodes.csv into OUT_DIR, refusing to overwrite, and return their sha256 digests."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, columns, table in (("render_cost_frames.csv", FRAME_COLUMNS, rows), ("render_cost_episodes.csv", EPISODE_COLUMNS, summaries)):
        path = out_dir / name
        if path.exists():
            raise FileExistsError(f"render_cost: {path} already exists")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(table)
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def main(argv=None) -> int:
    """We build the two cost tables from one or more capture outputs."""
    parser = argparse.ArgumentParser(description="Per-frame rasterized and path-traced render cost from capture frames.jsonl")
    parser.add_argument("paths", nargs="+", type=Path, help="frames.jsonl files or directories to search")
    parser.add_argument("--out", type=Path, required=True, help="directory for render_cost_frames.csv and render_cost_episodes.csv")
    args = parser.parse_args(argv)
    sources = find_frames(args.paths)
    rows = [row for source in sources for row in frame_costs(source)]
    summaries = episode_costs(rows)
    digests = write_tables(rows, summaries, args.out)
    for summary in summaries:
        print(f"render_cost episode_id={summary['episode_id']} frames={summary['frames']} spp={summary['samples_per_pixel']} size={summary['width']}x{summary['height']} pt_median_s={summary['pathtraced_median_s']:.3f} rt_median_s={summary['realtime_median_s']:.3f} source={summary['source']}", flush=True)
    print(f"render_cost done sources={len(sources)} frames={len(rows)} episodes={len(summaries)} out={args.out} sha256={digests}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
