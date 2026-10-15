"""We turn the per-frame render timings that capture writes into frames.jsonl into per-frame and per-episode cost tables (H.4 item 5, feeding I.5).

Each time is the capture cost of one renderer for one frame: the renderer settings switch, the viewport frames the display waits for, readback and PNG encode and decode, with physics frozen. It is not one render at the configured samples per pixel, and the shared overhead compresses the path-traced over rasterized ratio; a projection should call it capture cost per frame. Failed captures (failed_NNNN.json beside frames.jsonl) keep the time they burned, so a cost projection sees it. Manual photos are excluded, as records.py excludes them from the paired frame records.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from r2p_harness.knobs import knob_float

FRAMES_FILE = "frames.jsonl"
FAILED_GLOB = "failed_*.json"
COST_KEY = "render_cost"
CAPTURE_KIND_KEY = "capture_kind"
CAPTURE_MANUAL = "manual"
COMMITTED, FAILED = "committed", "failed"
FRAME_COLUMNS = (
    "source", "episode_id", "frame_id", "control_step", "realtime_s", "pathtraced_s", "pathtraced_over_realtime",
    "samples_per_pixel", "width", "height", "realtime_renderer", "pathtraced_renderer", "capture_status",
)
EPISODE_COLUMNS = (
    "source", "episode_id", "frames", "samples_per_pixel", "width", "height",
    "realtime_mean_s", "realtime_median_s", "realtime_p95_s",
    "pathtraced_mean_s", "pathtraced_median_s", "pathtraced_p95_s", "pathtraced_total_s",
    "pathtraced_over_realtime_median", "tail_quantile", "failed_frames", "failed_s",
)


def tail_quantile() -> float:
    """We read R2P_RENDER_COST_QUANTILE, the quantile the *_p95_s columns hold, refusing a value outside [0, 1]."""
    q = knob_float("R2P_RENDER_COST_QUANTILE", 0.95)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"render_cost: R2P_RENDER_COST_QUANTILE={q} must lie in [0, 1]")
    return q


def _time(cost: dict, name: str, where: str, *, required: bool) -> float | str:
    """We return one renderer's seconds from COST, "" when a failed capture never timed it, refusing non-finite or negative times."""
    value = cost.get(name)
    if value is None and not required:
        return ""
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"render_cost: {where} has {name}={value}")
    return value


def _row(source: Path, frame: dict, cost: dict, status: str, where: str) -> dict:
    """We build one frame-table row from a record and its render_cost dict."""
    required = status == COMMITTED
    realtime, pathtraced = _time(cost, "realtime_s", where, required=required), _time(cost, "pathtraced_s", where, required=required)
    width, height = cost["resolution"]
    ratio = pathtraced / realtime if realtime != "" and pathtraced != "" and realtime > 0 else ""
    return {
        "source": Path(source).as_posix(), "episode_id": str(frame["episode_id"]),
        "frame_id": int(frame["frame_id"]), "control_step": int(frame["control_step"]),
        "realtime_s": realtime, "pathtraced_s": pathtraced, "pathtraced_over_realtime": ratio,
        "samples_per_pixel": int(cost["samples_per_pixel"]), "width": int(width), "height": int(height),
        "realtime_renderer": str(cost["realtime_renderer"]), "pathtraced_renderer": str(cost["pathtraced_renderer"]),
        "capture_status": status,
    }


def frame_costs(frames_path: Path) -> list[dict]:
    """We return one row per committed automatic frame of FRAMES_PATH, refusing a frame without timings or with a non-finite or negative time, and skipping manual photo rows with a notice."""
    rows, manual = [], 0
    with Path(frames_path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            frame = json.loads(line)
            if frame.get(CAPTURE_KIND_KEY) == CAPTURE_MANUAL:
                manual += 1
                continue
            cost = frame.get(COST_KEY)
            if not isinstance(cost, dict):
                raise ValueError(f"render_cost: {frames_path} line {number} (frame_id={frame.get('frame_id')}) has no {COST_KEY!r}; it was captured before H.4 timing existed")
            rows.append(_row(frames_path, frame, cost, COMMITTED, f"{frames_path} line {number}"))
    if manual:
        print(f"render_cost notice {frames_path} holds {manual} manual photo rows, excluded as records.py excludes them", flush=True)
    return rows


def failed_costs(frames_path: Path) -> list[dict]:
    """We return one row per failed automatic capture recorded beside FRAMES_PATH, with whatever renderer times it burned before failing ("" for a renderer it never reached)."""
    rows = []
    for path in sorted(Path(frames_path).parent.glob(FAILED_GLOB)):
        record = json.loads(path.read_text(encoding="utf-8"))
        cost = record.get(COST_KEY)
        if record.get(CAPTURE_KIND_KEY) == CAPTURE_MANUAL or not isinstance(cost, dict):
            continue
        rows.append(_row(frames_path, record, cost, FAILED, str(path)))
    return rows


def episode_costs(rows: list[dict]) -> list[dict]:
    """We summarise frame rows per (source, episode) over committed frames, add the time failed captures burned, and refuse an episode whose frames mix render settings."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["episode_id"]), []).append(row)
    quantile = tail_quantile()
    summaries = []
    for (source, episode_id), members in groups.items():
        settings = {(m["samples_per_pixel"], m["width"], m["height"]) for m in members}
        if len(settings) != 1:
            raise ValueError(f"render_cost: episode {episode_id} of {source} mixes render settings {sorted(settings)}")
        spp, width, height = settings.pop()
        committed = [m for m in members if m["capture_status"] == COMMITTED]
        failed = [m for m in members if m["capture_status"] == FAILED]
        rt = [m["realtime_s"] for m in committed]
        pt = [m["pathtraced_s"] for m in committed]
        ratios = [m["pathtraced_over_realtime"] for m in committed if m["pathtraced_over_realtime"] != ""]
        summary = {
            "source": source, "episode_id": episode_id, "frames": len(committed),
            "samples_per_pixel": spp, "width": width, "height": height,
            "realtime_mean_s": "", "realtime_median_s": "", "realtime_p95_s": "",
            "pathtraced_mean_s": "", "pathtraced_median_s": "", "pathtraced_p95_s": "", "pathtraced_total_s": 0.0,
            "pathtraced_over_realtime_median": _quantile(ratios, 0.5) if ratios else "", "tail_quantile": quantile,
            "failed_frames": len(failed),
            "failed_s": sum(m[k] for m in failed for k in ("realtime_s", "pathtraced_s") if m[k] != ""),
        }
        if committed:
            summary.update({
                "realtime_mean_s": sum(rt) / len(rt), "realtime_median_s": _quantile(rt, 0.5), "realtime_p95_s": _quantile(rt, quantile),
                "pathtraced_mean_s": sum(pt) / len(pt), "pathtraced_median_s": _quantile(pt, 0.5), "pathtraced_p95_s": _quantile(pt, quantile),
                "pathtraced_total_s": sum(pt),
            })
        summaries.append(summary)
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
    parser = argparse.ArgumentParser(description="Per-frame rasterized and path-traced capture cost from capture frames.jsonl and failed captures")
    parser.add_argument("paths", nargs="+", type=Path, help="frames.jsonl files or directories to search")
    parser.add_argument("--out", type=Path, required=True, help="directory for render_cost_frames.csv and render_cost_episodes.csv")
    args = parser.parse_args(argv)
    sources = find_frames(args.paths)
    rows = [row for source in sources for row in frame_costs(source) + failed_costs(source)]
    summaries = episode_costs(rows)
    digests = write_tables(rows, summaries, args.out)
    for summary in summaries:
        median = summary["pathtraced_median_s"]
        print(f"render_cost episode_id={summary['episode_id']} frames={summary['frames']} failed={summary['failed_frames']} spp={summary['samples_per_pixel']} size={summary['width']}x{summary['height']} pt_median_s={median if median == '' else f'{median:.3f}'} failed_s={summary['failed_s']:.3f} source={summary['source']}", flush=True)
    failed = sum(1 for row in rows if row["capture_status"] == FAILED)
    print(f"render_cost done sources={len(sources)} frames={len(rows) - failed} failed={failed} episodes={len(summaries)} out={args.out} sha256={digests}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
