"""Plot a live session's performance heartbeat: frame rate, frame time, the sensor-wall stages and the card's utilization, power and memory, with a sidecar of the medians the figure shows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BG, FG, ACCENT, GREY = "#121212", "#e8e8e8", "#76b900", "#8a8a8a"


def knob(name: str, default):
    """An environment knob with its documented default, cast to the default's type."""
    return type(default)(os.environ.get(name, default))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat", type=Path, required=True, help="the session's outputs/performance/<session>/heartbeat.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", help="first UTC instant of the window the figure and medians cover, from the proof log")
    parser.add_argument("--end", help="last UTC instant of the window")
    parser.add_argument("--window", default="whole session", help="name of the window, printed in the title and sidecar")
    args = parser.parse_args()
    frame = pd.read_csv(args.heartbeat)
    frame["utc"] = pd.to_datetime(frame["utc"], utc=True)
    rows_all = len(frame)
    if args.start:
        frame = frame[frame["utc"] >= pd.Timestamp(args.start)]
    if args.end:
        frame = frame[frame["utc"] <= pd.Timestamp(args.end)]
    if frame.empty:
        raise SystemExit(f"no heartbeat rows between {args.start} and {args.end}")
    frame["minutes"] = (frame["utc"] - frame["utc"].iloc[0]).dt.total_seconds() / 60.0
    print(f"[PERF] start heartbeat={args.heartbeat} window={args.window} rows={len(frame)} of {rows_all} span_min={frame['minutes'].iloc[-1]:.1f} device={frame['name'].iloc[0]}", flush=True)
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GREY, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG, "legend.facecolor": BG, "legend.edgecolor": GREY})
    fig, axes = plt.subplots(3, 1, figsize=(knob("BRIEF_PERF_FIG_W_IN", 12.0), knob("BRIEF_PERF_FIG_H_IN", 8.0)), sharex=True)
    axes[0].plot(frame["minutes"], frame["fps_median"], color=ACCENT, lw=1.2, label="frames per second (median per beat)")
    axes[0].set_ylabel("fps")
    axes[1].plot(frame["minutes"], frame["frame_ms_median"], color=ACCENT, lw=1.0, label="frame time median")
    axes[1].plot(frame["minutes"], frame["frame_ms_p95"], color=GREY, lw=0.8, label="frame time p95")
    for column, colour in (("sensor_wall_ms", "#4fc3f7"), ("wall_rgb_ms", "#ffb74d"), ("wall_lwir_ms", "#ba68c8")):
        axes[1].plot(frame["minutes"], frame[column], color=colour, lw=0.8, label=column.replace("_ms", "").replace("_", " "))
    axes[1].set_ylabel("ms")
    axes[1].set_yscale("log")
    axes[2].plot(frame["minutes"], frame["gpu_util_pct"], color=ACCENT, lw=1.0, label="GPU utilization %")
    axes[2].plot(frame["minutes"], 100.0 * frame["power_w"] / frame["power_limit_w"], color="#4fc3f7", lw=0.8, label="power % of limit")
    axes[2].plot(frame["minutes"], 100.0 * frame["memory_used_mib"] / frame["memory_total_mib"], color="#ffb74d", lw=0.8, label="memory % used")
    axes[2].set_ylabel("%")
    axes[2].set_xlabel("session time (min)")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.grid(color="#3a3a3a", lw=0.5)
    fig.suptitle(f"Live session performance on {frame['name'].iloc[0]}: {args.window}", color=FG)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=knob("BRIEF_PERF_DPI", 200))
    tmp.replace(args.out)
    medians = {c: float(frame[c].median()) for c in ("fps_median", "frame_ms_median", "frame_ms_p95", "sensor_wall_ms", "scene_ms", "wall_rgb_ms", "wall_lwir_ms", "gpu_util_pct", "power_w", "memory_used_mib")}
    sidecar = {"schema": "jwst-brief-performance-v1", "heartbeat": str(args.heartbeat), "heartbeat_sha256": hashlib.sha256(args.heartbeat.read_bytes()).hexdigest(), "rows": len(frame), "rows_in_heartbeat": rows_all, "window": {"name": args.window, "start": args.start, "end": args.end},
               "span_min": float(frame["minutes"].iloc[-1]), "device": frame["name"].iloc[0], "uuid": frame["uuid"].iloc[0], "medians": medians,
               "ecc_corrected": [int(frame["ecc_corrected"].min()), int(frame["ecc_corrected"].max())], "ecc_uncorrected": [int(frame["ecc_uncorrected"].min()), int(frame["ecc_uncorrected"].max())],
               "figure": args.out.name, "figure_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[PERF] wrote {args.out} medians={json.dumps({k: round(v, 2) for k, v in medians.items()})} ecc_uncorrected={sidecar['ecc_uncorrected']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
