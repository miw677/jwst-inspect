#!/usr/bin/env python3
"""Tracking error over a scored session: per target, the boresight error of every interval against the acceptance limit, steady intervals in the accent colour and slews and holds shaded, from the acceptance table and summary track_acceptance.py wrote."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT, PANEL, TEXT, GRID = "#76b900", "#121212", "#e8e8e8", "#3a3a3a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--acceptance", type=Path, required=True, help="directory holding summary.json and track_intervals.csv")
    parser.add_argument("--out", type=Path, required=True, help="PNG path; the sidecar is written beside it")
    args = parser.parse_args()
    summary = json.loads((args.acceptance / "summary.json").read_text())
    table = pd.read_csv(args.acceptance / "track_intervals.csv")
    print(f"[PLOT] acceptance={args.acceptance} rows={len(table)} targets={sorted(table['target'].unique())}", flush=True)
    targets = sorted(table["target"].unique())
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 3.2 * len(targets)), facecolor=PANEL)
    axes = [axes] if len(targets) == 1 else list(axes)
    shown = {}
    for axis, target in zip(axes, targets, strict=True):
        rows = table[table["target"] == target].sort_values("et")
        minutes = (rows["et"] - rows["et"].iloc[0]) / 60.0
        steady = rows["held"].isna() & ~rows["slewing"].astype(bool)
        limit = float(rows["limit_px"].median())
        axis.set_facecolor(PANEL)
        axis.fill_between(minutes, 0, 1, where=~steady, transform=axis.get_xaxis_transform(), color=GRID, alpha=0.6, linewidth=0, label="slew or hold")
        axis.plot(minutes[steady], rows["error_px"][steady], ".", color=ACCENT, markersize=2, label="steady interval")
        axis.axhline(limit, color=TEXT, linewidth=1, linestyle="--", label=f"limit {limit:.0f} px")
        axis.set_ylim(0, limit * float(os.environ.get("BRIEF_PLOT_HEADROOM", "1.6")))
        axis.set_title(f"{target}: boresight error of the tracked area", color=TEXT, loc="left")
        axis.set_xlabel("encounter time (min)", color=TEXT)
        axis.set_ylabel("error (px)", color=TEXT)
        axis.tick_params(colors=TEXT)
        for spine in axis.spines.values():
            spine.set_color(GRID)
        axis.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
        result = summary["targets"][target]
        shown[target] = {"intervals": int(len(rows)), "steady": int(steady.sum()), "steady_missed": result["steady_missed"], "steady_error_px": result["steady_error_px"], "limit_px": limit, "accepted": result.get("accepted")}
        print(f"[PLOT] {target} intervals={len(rows)} steady={int(steady.sum())} missed={result['steady_missed']} median={result['steady_error_px']['median']:.1f} limit={limit:.0f}", flush=True)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=int(os.environ.get("BRIEF_PLOT_DPI", "200")), facecolor=PANEL)
    sidecar = {"schema": "brief-figure-v1", "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "source": str(args.acceptance), "summary_sha256": hashlib.sha256((args.acceptance / "summary.json").read_bytes()).hexdigest(),
               "table_sha256": hashlib.sha256((args.acceptance / "track_intervals.csv").read_bytes()).hexdigest(), "accepted": summary.get("accepted"), "targets": shown, "figure": str(args.out), "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[PLOT] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
