"""Split one measured_optics_v2 run's per-frame cost into renderer time, buffer writes and the remainder, per launch and per arm, from its stored capture reports, and read each arm's renderer time against a floor set by the identical noise arms' launches."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import zlib
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dtlib import figures, run  # noqa: E402

TIMINGS = ("render_s", "write_s", "view_total_s")
# the per-frame remainder, view_total_s less render_s and write_s, is the frame work outside the renderer and the writes
METRICS = (*TIMINGS, "other_s")
REFERENCE, REPEAT = "v1_reference", "v1_repeat"
# arms of a target other than the default one carry its name as a prefix, and are paired with that target's own noise arms
TARGET_PREFIXES = ("roman_",)
# the seeded bootstrap over one launch's views that bounds that launch's renderer-time ratio to the repeat's launch of its preset
BOOTSTRAP_DRAWS = int(os.environ.get("OPTICS_COST_BOOTSTRAP_DRAWS", "2000"))
# a launch's view interval is drawn only from at least this many paired views, one full JWST preset launch; fewer are too few for a bound
MIN_VIEWS = int(os.environ.get("OPTICS_COST_MIN_VIEWS", "12"))


def target_of(arm: str) -> str:
    """The prefix naming the target an arm belongs to, empty for the default target."""
    return next((prefix for prefix in TARGET_PREFIXES if arm.startswith(prefix)), "")


def launch_root(run_dir: Path) -> Path:
    """The folder holding one folder per launch: a run's renders/launches, or a ladder point's own launches."""
    for candidate in (run_dir / "renders" / "launches", run_dir / "launches"):
        if candidate.is_dir():
            return candidate
    raise ValueError(f"no renders/launches or launches folder under {run_dir}")


def launches(run_dir: Path) -> list[dict]:
    """One row per launch with its arm, preset, sample count and the median of each per-frame timing and of the remainder."""
    rows = []
    for report in sorted(launch_root(run_dir).glob("*/capture_report.json")):
        arm, _, preset = report.parent.name.partition("__")
        payload = json.loads(report.read_text(encoding="utf-8"))
        captures = payload.get("captures") or []
        if not captures:
            raise ValueError(f"{report} carries no captures")
        timing = {name: [float(c["timing"][name]) for c in captures] for name in TIMINGS}
        timing["other_s"] = [total - render - write for total, render, write in zip(timing["view_total_s"], timing["render_s"], timing["write_s"], strict=True)]
        views = [f"{preset}/{c.get('view', index)}" for index, c in enumerate(captures)]
        memory = payload.get("memory_peak") or {}
        # device memory in use at the launch's peak less its own processes' share is what everything else held on the card then
        others = memory["peak_device_used_mib"] - memory["peak_process_mib"] if memory.get("measured") and memory.get("attribution") == "pid" else None
        rows.append({"arm": arm, "preset": preset, "spp": payload["total_spp"], "frames": len(captures), "elapsed_s": payload["elapsed_s"], **{f"{name}_median": statistics.median(values) for name, values in timing.items()},
                     "device_peak_mib": memory.get("peak_device_used_mib"), "own_peak_mib": memory.get("peak_process_mib"), "others_at_peak_mib": others, "_timing": timing, "_views": views})
    if not rows:
        raise ValueError(f"no capture reports under {launch_root(run_dir)}")
    return rows


def paired_ratio(arm: dict[str, float], repeat: dict[str, float], seed_key: str) -> dict | None:
    """The median over shared views of one launch's per-view renderer time over the repeat's launch of its preset, with a seeded 95 percent bootstrap interval over those views when there are enough of them."""
    keys = sorted(set(arm) & set(repeat))
    if not keys:
        return None
    ratios = np.array([arm[key] / repeat[key] for key in keys])
    result = {"views": len(keys), "median": float(np.median(ratios)), "low": None, "high": None}
    if len(keys) >= MIN_VIEWS:
        rng = np.random.default_rng([run.PROJECT_SEED, zlib.crc32(seed_key.encode("utf-8"))])
        draws = np.median(ratios[rng.integers(0, len(ratios), size=(BOOTSTRAP_DRAWS, len(ratios)))], axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        result.update(low=float(low), high=float(high))
    return result


def launch_floor(identical: list[dict | None]) -> tuple[float, float] | None:
    """The envelope of the identical pair's per-launch ratios, each widened by its own view interval, None when any launch lacks a bound."""
    if not identical or any(item is None or item["low"] is None for item in identical):
        return None
    return min(item["low"] for item in identical), max(item["high"] for item in identical)


def arms(rows: list[dict]) -> list[dict]:
    """One row per arm pooling its launches' frames, with median and mean of each timing, and renderer and delivered-frame time as ratios to its own target's identical noise arms over the same presets."""
    pooled: dict[str, dict] = {}
    by_preset: dict[tuple[str, str], dict[str, list[float]]] = {}
    per_view: dict[str, dict[str, float]] = {}
    for row in rows:
        per_view.setdefault(row["arm"], {}).update(zip(row["_views"], row["_timing"]["render_s"], strict=True))
        entry = pooled.setdefault(row["arm"], {"arm": row["arm"], "spp": row["spp"], "launches": 0, "presets": set(), **{name: [] for name in METRICS}})
        entry["launches"] += 1
        entry["presets"].add(row["preset"])
        for name in METRICS:
            entry[name].extend(row["_timing"][name])
            by_preset.setdefault((row["arm"], row["preset"]), {m: [] for m in METRICS})[name].extend(row["_timing"][name])
    table = [{"arm": e["arm"], "target": target_of(e["arm"]).rstrip("_") or "default", "spp": e["spp"], "launches": e["launches"], "frames": len(e["render_s"]), "presets": ";".join(sorted(e["presets"])),
              **{f"{name}_{stat}": fn(e[name]) for name in METRICS for stat, fn in (("median", statistics.median), ("mean", statistics.fmean))}} for e in pooled.values()]
    for anchor in (REFERENCE, REPEAT):
        if anchor not in pooled:
            raise ValueError(f"arm {anchor} is missing; the ratios need both identical v1 noise arms")

    def anchor_median(anchor: str, presets: list[str], name: str) -> float | None:
        """The median of an anchor arm's frames over exactly these presets, None when it lacks one of them."""
        if any((anchor, preset) not in by_preset for preset in presets):
            return None
        return statistics.median([value for preset in presets for value in by_preset[(anchor, preset)][name]])

    for row in table:
        presets = row["presets"].split(";")
        reference, repeat = target_of(row["arm"]) + REFERENCE, target_of(row["arm"]) + REPEAT
        # an arm is read against the noise arms' frames of its own presets, since renderer time differs by preset
        anchors = {name: (anchor_median(reference, presets, name), anchor_median(repeat, presets, name)) for name in ("render_s", "view_total_s")}
        for name, (ref, rep) in anchors.items():
            row[f"{name}_vs_reference"] = row[f"{name}_median"] / ref if ref else None
            row[f"{name}_vs_repeat"] = row[f"{name}_median"] / rep if rep else None
        # each launch is read against the repeat's launch of its preset, because a launch shift moves all of that launch's views together
        def views_of(arm: str, preset: str) -> dict[str, float]:
            return {key: value for key, value in per_view.get(arm, {}).items() if key.startswith(f"{preset}/")}

        mine = [paired_ratio(views_of(row["arm"], preset), views_of(repeat, preset), f"{row['arm']}|{preset}") for preset in presets] if row["arm"] != repeat else []
        identical = [paired_ratio(views_of(reference, preset), views_of(repeat, preset), f"{reference}|{preset}") for preset in presets]
        row["render_s_launch_ratios"] = ";".join(f"{preset}:{item['median']:.4f}" for preset, item in zip(presets, mine, strict=True) if item) if mine else None
        row["identical_launch_ratios"] = ";".join(f"{preset}:{item['median']:.4f}" for preset, item in zip(presets, identical, strict=True) if item) or None
        medians = [item["median"] for item in mine if item]
        row["render_s_launch_ratio"] = statistics.median(medians) if medians and len(medians) == len(presets) else None
        floor = launch_floor(identical)
        row["render_s_floor_low"], row["render_s_floor_high"] = floor if floor else (None, None)
        row["render_s_floor_resolution"] = max(floor[1] - 1.0, 1.0 - floor[0]) if floor else None
        row["render_s_within_floor"] = floor[0] <= row["render_s_launch_ratio"] <= floor[1] if floor and row["render_s_launch_ratio"] is not None else None
    return table


def csv_text(data: list[dict]) -> str:
    """Rows as CSV, with an absent value as an empty field."""
    header = list(data[0])
    lines = [",".join(header)] + [",".join("" if row[k] is None else str(row[k]) for k in header) for row in data]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="a measured_optics_v2 run directory holding renders/launches/*/capture_report.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(f"[COST start] run={args.run} out={args.out_dir} bootstrap_draws={BOOTSTRAP_DRAWS} min_views={MIN_VIEWS} seed={run.PROJECT_SEED}", flush=True)
    rows = launches(args.run)
    table = arms(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    launch_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
    for name, data in (("cost_by_launch.csv", launch_rows), ("cost_by_arm.csv", table)):
        path = args.out_dir / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(csv_text(data), encoding="utf-8")
        temporary.replace(path)
        print(f"[COST wrote] {path} rows={len(data)} sha256={run.sha256_file(path)[:16]}", flush=True)
    for row in table:
        floor = f" floor=[{row['render_s_floor_low']:.4f}, {row['render_s_floor_high']:.4f}] resolution={row['render_s_floor_resolution']:.4f}" if row["render_s_floor_low"] is not None else " floor=none (too few views for a bound)"
        launch = f" launch_ratio={row['render_s_launch_ratio']:.4f} launches={row['render_s_launch_ratios']} identical={row['identical_launch_ratios']}{floor} within_floor={row['render_s_within_floor']}" if row["render_s_launch_ratio"] is not None else f" identical={row['identical_launch_ratios']}{floor}"
        ratios = f"render_vs_repeat={row['render_s_vs_repeat']:.3f} total_vs_repeat={row['view_total_s_vs_repeat']:.3f}{launch}" if row["render_s_vs_repeat"] is not None else "no noise arms for this target"
        print(f"[COST arm] {row['arm']} target={row['target']} spp={row['spp']} launches={row['launches']} render_s={row['render_s_median']:.4f} write_s={row['write_s_median']:.3f} other_s={row['other_s_median']:.3f} view_total_s={row['view_total_s_median']:.3f} {ratios}", flush=True)
    order = [row["arm"] for row in table]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5), sharey=True)
    for panel, name, title in ((axes[0], "render_s_median", "renderer time per frame, median per launch"), (axes[1], "other_s_median", "frame work outside the renderer and the writes, median per launch"),
                               (axes[2], "view_total_s_median", "delivered frame incl. buffer writes, median per launch")):
        for y, arm in enumerate(order):
            values = [row[name] for row in rows if row["arm"] == arm]
            panel.scatter(values, [y] * len(values), color=figures.ACCENT, s=22)
        panel.set_yticks(range(len(order)), order, fontsize=8)
        panel.set_xlabel("seconds")
        panel.set_title(title, fontsize=9)
    fig.tight_layout()
    figure = figures.publish(fig, args.out_dir / "cost_by_launch.png", subject="per-launch median renderer time, remainder and delivered-frame time per arm of one measured_optics_v2 run", sidecar={"run": str(args.run), "arms": table, "launches": launch_rows})
    print(f"[COST done] launches={len(rows)} arms={len(table)} figure={figure}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
