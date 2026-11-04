"""One-page figure of an oa.loop camera-arm mission: path (truth arm for reference), nav error vs
uncertainty, landmarks used, captures and modes.

Usage: python tools/plot_mission.py <camera_run> <out.png> [--ref <truth_run>] [--title T]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def rows(p):
    return [json.loads(l) for l in open(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--ref"); ap.add_argument("--title", default="")
    a = ap.parse_args()
    run = Path(a.run)
    T = [r for r in rows(run / "trajectory.jsonl") if "pos_err" in r]
    C = rows(run / "captures.jsonl")
    s = json.loads((run / "score.json").read_text())
    t = np.array([r["t"] for r in T]); P = np.array([r["p"] for r in T])
    err = np.array([r["pos_err"] for r in T], float); sig = np.array([r["sig_pos"] for r in T], float)
    nacc = np.array([r["n_acc"] if r["n_acc"] is not None else np.nan for r in T], float)
    mode = [r["mode"] for r in T]
    fig = plt.figure(figsize=(13, 7.5))
    ax0 = fig.add_subplot(1, 2, 1)
    if a.ref:
        R = np.array([r["p"] for r in rows(Path(a.ref) / "trajectory.jsonl")])
        ax0.plot(R[:, 0], R[:, 1], color="0.75", lw=1, label="truth-navigation mission")
    ax0.plot(P[:, 0], P[:, 1], color="#1f77b4", lw=1, label="camera-navigation mission")
    cp = np.array([P[np.argmin(np.abs(t - c["t"]))] for c in C]) if C else np.zeros((0, 3))
    ax0.scatter(cp[:, 0], cp[:, 1], s=14, color="#d62728", zorder=3, label=f"captures ({len(C)})")
    ax0.scatter(*P[0, :2], marker="s", color="k", zorder=4, label="start / HOME")
    ax0.set_aspect("equal"); ax0.set_xlabel("x (m, JWST frame)"); ax0.set_ylabel("y (m)"); ax0.legend(fontsize=8, loc="best")
    sc = s["score"]
    ax0.set_title(f"{s['stop_reason']}\n{sc['captures']} captures, targets met: {sc['all_targets_met']}, "
                  f"HOME error {sc['home_error_m']:.2f} m, min clearance {sc['min_clearance_m']:.2f} m", fontsize=9)
    ax1 = fig.add_subplot(2, 2, 2)
    ax1.plot(t, err, lw=0.8, label="true position error")
    ax1.plot(t, sig, lw=0.8, color="0.5", label="filter sigma (norm)")
    for c in C:
        ax1.axvline(c["t"], color="#d62728", lw=0.3, alpha=0.5)
    bad = np.array([m != "NOMINAL" for m in mode])
    if bad.any():
        ax1.fill_between(t, 0, max(err.max(), sig.max()), where=bad, color="orange", alpha=0.3, label="HOLD/BACKOFF")
    ax1.set_ylabel("m"); ax1.legend(fontsize=8); ax1.set_title("navigation error vs reported uncertainty (red: captures)", fontsize=9)
    ax2 = fig.add_subplot(2, 2, 4, sharex=ax1)
    ax2.plot(t, nacc, lw=0.6, color="#2ca02c")
    ax2.set_ylabel("landmarks used per frame"); ax2.set_xlabel("mission time (s)")
    fig.suptitle(a.title or str(run.name)); fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
