"""Card 3.0: the recognition gap along our flight path (Option B, open loop; Group 3, 2026-11-04).

The robot flies on true state; at every capture step it saves the same view twice, fast-rendered (rt) and path-traced
(pt), with the ground-truth part masks. Group 2 scored every capture with their checkpoints and published, per model
key and capture, the true/false positive and false negative pixel counts per class
(per_capture_stats.npz: stats[key, capture, class, (tp, fp, fn)], keys <model>_<renderer>). Our own scorer writes a
per-frame table with the same core score per (capture, renderer). This module lines those scores up along the flight:

  core score    mean IoU over Group 2's core set (sunshield, mirror, bus) for one capture under one renderer; a class
                with no truth and no prediction in that capture is left out; a capture with no core class at all is
                undefined (drawn as a gap by design, counted in the tables).
  gap           path-traced minus fast-rendered core score of the same capture (one physical state, two renderers).
  running sum   the gap accumulated from take-off in capture order.

Flight order comes from pairs.csv (capture id -> control step and simulation time); distance flown and the mission
phase at each capture come from the flight's telemetry.csv. Output: one table and one figure per flight, a summary
table, and the self-describing delivery files (README.md, DELIVERY.json, column dictionaries, MANIFEST.sha256) so
Group 2's people and agents can read the folder without our code. numpy for the arithmetic, matplotlib (Agg) only
inside the figure function.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from autonomous.evaluation.delivery import sha256_file, write_csv, write_delivery

CLASS_NAMES = ("background", "mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli",
               "inspector")
CORE_NAMES = ("sunshield", "mirror", "bus")
RENDERERS = ("rt", "pt")
RECOMMENDED = "tier2_seed1"          # the checkpoint on the roadmap scoreboard (0.35 rt / 0.38 pt on our views)
FLIGHT_COLUMNS = ("capture_index", "capture_id", "control_step", "sim_time_s", "distance_m", "phase")
FLIGHT_COLUMN_MEANINGS = {
    "capture_index": "position of the capture in flight order, from 0",
    "capture_id": "the capture's id in pairs.csv of the capture archive",
    "control_step": "the flight's control step at the capture (pairs.csv control_step)",
    "sim_time_s": "simulated seconds from take-off at the capture (pairs.csv sim_time_s)",
    "distance_m": "distance flown from take-off to the capture, metres, summed over telemetry positions",
    "phase": "the mission phase the telemetry recorded at that step",
}
SUMMARY_COLUMNS = ("flight", "model", "captures", "defined", "undefined", "seen", "mean_rt", "mean_pt", "mean_gap",
                   "final_running_gap", "pt_better_fraction")
SUMMARY_MEANINGS = {
    "flight": "flight id (the capture archive run)",
    "model": "model key as in the stats file or the per-frame table",
    "captures": "captures of the flight",
    "defined": "captures with a defined core score under both renderers",
    "undefined": "captures with no core class in truth or prediction under at least one renderer (gaps by design)",
    "seen": "captures whose view was in the model's training set (its table's flag); empty when the table has no such flag",
    "mean_rt": "mean core score over defined captures, fast-rendered",
    "mean_pt": "mean core score over defined captures, path-traced",
    "mean_gap": "mean of (pt - rt) over defined captures",
    "final_running_gap": "the running sum of the gap at the last capture",
    "pt_better_fraction": "fraction of defined captures where the path-traced score is higher",
}


# ========================================================================================================
# SCORES: GROUP 2'S PER-CAPTURE COUNTS OR OUR SCORER'S PER-FRAME TABLE
# ========================================================================================================
def core_score(tp, fp, fn, core_ids) -> float | None:
    """Mean IoU over the core classes with a non-zero union; None when no core class has pixels."""
    ious = []
    for c in core_ids:
        union = int(tp[c]) + int(fp[c]) + int(fn[c])
        if union > 0:
            ious.append(int(tp[c]) / union)
    return float(np.mean(ious)) if ious else None


def read_stats(path, class_names=CLASS_NAMES, core_names=CORE_NAMES) -> dict:
    """Group 2's per_capture_stats.npz -> {"scores": {model: {renderer: {capture_id: score|None}}},
    "flight_of": {capture_id: flight}, "captures": [ids in file order]}."""
    data = np.load(path, allow_pickle=False)
    stats, keys, captures, flights = data["stats"], data["keys"], data["captures"], data["flights"]
    if stats.shape[2] != len(class_names) or stats.shape[3] != 3:
        raise ValueError(f"{path}: stats shape {stats.shape}, expected (keys, captures, {len(class_names)}, 3)")
    core_ids = [class_names.index(n) for n in core_names]
    scores: dict = {}
    for k, key in enumerate(keys):
        key = str(key)
        model, renderer = key.rsplit("_", 1)
        if renderer not in RENDERERS:
            raise ValueError(f"{path}: key {key!r} does not end in a renderer {RENDERERS}")
        block = stats[k]
        scores.setdefault(model, {})[renderer] = {
            str(cid): core_score(block[i, :, 0], block[i, :, 1], block[i, :, 2], core_ids)
            for i, cid in enumerate(captures)}
    return {"scores": scores, "flight_of": {str(c): str(f) for c, f in zip(captures, flights)},
            "captures": [str(c) for c in captures]}


def read_per_frame(path, label: str | None = None) -> dict:
    """Our scorer's per_frame.csv -> {model: {renderer: {capture_id: mIoU_core|None}, "seen": {capture_id: bool}}}
    (renderer rt/pt rows only). "seen" is the table's own flag: the view was in the model's training set."""
    scores: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            renderer = row.get("renderer", "")
            if renderer not in RENDERERS:
                continue
            model = label or row.get("model_id") or row.get("model") or "per_frame"
            value = row.get("mIoU_core", "")
            entry = scores.setdefault(model, {})
            entry.setdefault(renderer, {})[row["capture_id"]] = float(value) if value not in ("", None, "nan") else None
            if row.get("seen", "") != "":
                entry.setdefault("seen", {})[row["capture_id"]] = row["seen"].strip().lower() == "true"
    return scores


# ========================================================================================================
# FLIGHT ORDER AND THE PATH: PAIRS TABLES AND TELEMETRY
# ========================================================================================================
def read_pairs(captures_root, flight) -> dict:
    """{capture_id: {"control_step": int, "sim_time_s": float, "episode_id": str}} from every episode's pairs.csv."""
    found: dict = {}
    for pairs in sorted(Path(captures_root, flight).glob("episode_*/pairs.csv")):
        with pairs.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                found[row["capture_id"]] = {"control_step": int(row["control_step"]), "sim_time_s": float(row["sim_time_s"]),
                                            "episode_id": row.get("episode_id", "")}
    if not found:
        raise FileNotFoundError(f"no episode_*/pairs.csv under {Path(captures_root, flight)}")
    return found


def read_telemetry(telemetry_root, flight) -> dict:
    """Per step: cumulative distance flown and phase, from <telemetry_root>/<flight>/metrics/telemetry.csv."""
    path = Path(telemetry_root, flight, "metrics", "telemetry.csv")
    steps, distance, phase, time_s = [], [], [], []
    previous = None
    flown, elapsed = 0.0, 0.0
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            position = (float(row["position_x_m"]), float(row["position_y_m"]), float(row["position_z_m"]))
            if previous is not None:
                flown += math.dist(previous, position)
            previous = position
            steps.append(int(row["step"]))
            distance.append(flown)
            phase.append(row.get("phase", ""))
            time_s.append(elapsed)
            elapsed += float(row.get("dt_s", 0) or 0)      # the row's own step takes dt_s; its time is what came before
    if not steps:
        raise ValueError(f"{path}: no rows")
    return {"steps": np.asarray(steps), "distance": np.asarray(distance), "phase": phase, "time_s": np.asarray(time_s)}


def at_step(telemetry: dict, step: int) -> tuple[float, str]:
    """Distance flown and phase at a control step (the last telemetry row at or before it)."""
    index = int(np.searchsorted(telemetry["steps"], step, side="right")) - 1
    index = max(0, min(index, len(telemetry["steps"]) - 1))
    return float(telemetry["distance"][index]), telemetry["phase"][index]


def phase_bands(telemetry: dict, pairs: dict) -> list[dict]:
    """Contiguous mission phases as [{phase, start_s, end_s}] on the capture time axis (telemetry time)."""
    bands: list[dict] = []
    for step, name, t in zip(telemetry["steps"], telemetry["phase"], telemetry["time_s"]):
        if bands and bands[-1]["phase"] == name:
            bands[-1]["end_s"] = float(t)
        else:
            bands.append({"phase": name, "start_s": float(t), "end_s": float(t), "start_step": int(step)})
    return bands


# ========================================================================================================
# THE JOIN: SCORES IN FLIGHT ORDER, GAP AND RUNNING SUM
# ========================================================================================================
def along_path(scores: dict, pairs: dict, telemetry: dict, capture_ids, models) -> list[dict]:
    """Rows in flight order for the captures of one flight, with per-model rt, pt, gap, running_gap and defined flags."""
    rows = []
    ordered = sorted((cid for cid in capture_ids if cid in pairs), key=lambda c: (pairs[c]["control_step"], c))
    running = {m: 0.0 for m in models}
    for index, cid in enumerate(ordered):
        step = pairs[cid]["control_step"]
        distance, phase = at_step(telemetry, step)
        row = {"capture_index": index, "capture_id": cid, "control_step": step, "sim_time_s": pairs[cid]["sim_time_s"],
               "distance_m": round(distance, 3), "phase": phase}
        for m in models:
            rt = scores.get(m, {}).get("rt", {}).get(cid)
            pt = scores.get(m, {}).get("pt", {}).get(cid)
            defined = rt is not None and pt is not None
            gap = (pt - rt) if defined else None
            if defined:
                running[m] += gap
            row.update({f"{m}_rt": rt, f"{m}_pt": pt, f"{m}_gap": gap, f"{m}_running_gap": running[m] if defined else None,
                        f"{m}_defined": int(defined)})
            if "seen" in scores.get(m, {}):
                row[f"{m}_seen"] = int(bool(scores[m]["seen"].get(cid, False)))
        rows.append(row)
    return rows


def seen_models(scores: dict, models) -> list:
    """The models whose table says which views were in their training set."""
    return [m for m in models if "seen" in scores.get(m, {})]


def model_columns(models) -> dict:
    meanings = {}
    for m in models:
        meanings.update({
            f"{m}_rt": f"core score of {m} on the fast-rendered image (mean IoU over sunshield, mirror, bus); empty = undefined",
            f"{m}_pt": f"core score of {m} on the path-traced image; empty = undefined",
            f"{m}_gap": f"{m}: path-traced minus fast-rendered core score; empty when either side is undefined",
            f"{m}_running_gap": f"{m}: the gap summed from take-off over defined captures, at this capture",
            f"{m}_defined": f"1 when {m} has a core score under both renderers at this capture, else 0",
        })
    return meanings


def seen_columns(models) -> dict:
    return {f"{m}_seen": f"1 when this view was in the training set of {m} (its own table's flag): a score on a seen view "
                         "says nothing about generalization" for m in models}


def summarize(flight: str, rows: list[dict], models) -> list[dict]:
    out = []
    for m in models:
        defined = [r for r in rows if r[f"{m}_defined"]]
        rt = [r[f"{m}_rt"] for r in defined]
        pt = [r[f"{m}_pt"] for r in defined]
        gaps = [r[f"{m}_gap"] for r in defined]
        seen = sum(r[f"{m}_seen"] for r in rows) if rows and f"{m}_seen" in rows[0] else None
        out.append({"flight": flight, "model": m, "captures": len(rows), "defined": len(defined),
                    "undefined": len(rows) - len(defined), "seen": seen,
                    "mean_rt": round(float(np.mean(rt)), 4) if rt else None,
                    "mean_pt": round(float(np.mean(pt)), 4) if pt else None,
                    "mean_gap": round(float(np.mean(gaps)), 4) if gaps else None,
                    "final_running_gap": round(float(np.sum(gaps)), 4) if gaps else None,
                    "pt_better_fraction": round(float(np.mean([g > 0 for g in gaps])), 4) if gaps else None})
    return out


# ========================================================================================================
# THE FIGURE: SCORES ALONG THE FLIGHT, THE GAP AND ITS RUNNING SUM, PHASES SHADED
# ========================================================================================================
def draw_flight(path, flight: str, rows: list[dict], bold, thin, bands, labels: dict | None = None) -> Path:
    """Three panels on simulation time with a distance ruler above: core scores (rt dashed, pt solid), the gap per
    capture (bold models only) and the running sum of the gap. Bold models in color, thin models grey; phase bands
    shaded with their names inside the top panel; undefined captures marked on the baseline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = labels or {}
    t = np.asarray([r["sim_time_s"] for r in rows], dtype=float)
    d = np.asarray([r["distance_m"] for r in rows], dtype=float)
    span = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    palette = ["#1f6f8b", "#d9731a", "#2e7d4f", "#7b4fa6"]
    fig, (ax_score, ax_gap, ax_sum) = plt.subplots(3, 1, figsize=(12, 9.6), sharex=True, layout="constrained",
                                                   gridspec_kw={"height_ratios": [3, 1.4, 2]})
    for band in bands:
        if band["end_s"] > band["start_s"]:
            for ax in (ax_score, ax_gap, ax_sum):
                ax.axvspan(band["start_s"], band["end_s"], color="#000000", alpha=0.045, lw=0)
            if band["end_s"] - band["start_s"] >= 0.04 * span:       # a label only where it fits
                ax_score.text((band["start_s"] + band["end_s"]) / 2, 0.985, band["phase"], ha="center", va="top",
                              fontsize=8, color="#555555", transform=ax_score.get_xaxis_transform())

    def series(m, key):
        return np.asarray([np.nan if r[key] is None else r[key] for r in rows], dtype=float)

    for m in thin:
        ax_score.plot(t, series(m, f"{m}_rt"), ls="--", lw=0.7, color="#9a9a9a", alpha=0.6)
        ax_score.plot(t, series(m, f"{m}_pt"), ls="-", lw=0.7, color="#9a9a9a", alpha=0.6)
        ax_sum.plot(t, series(m, f"{m}_running_gap"), lw=0.7, color="#9a9a9a", alpha=0.6)
    width = max(1.0, float(np.median(np.diff(t))) * 0.8 / max(1, len(bold))) if len(t) > 1 else 1.0
    for i, m in enumerate(bold):
        color = palette[i % len(palette)]
        name = labels.get(m, m)
        ax_score.plot(t, series(m, f"{m}_rt"), ls="--", lw=1.8, color=color, label=f"{name}, fast-rendered")
        ax_score.plot(t, series(m, f"{m}_pt"), ls="-", lw=1.8, color=color, label=f"{name}, path-traced")
        offset = (i - (len(bold) - 1) / 2) * width
        ax_gap.bar(t + offset, series(m, f"{m}_gap"), width=width, color=color, alpha=0.8, lw=0, label=name)
        ax_sum.plot(t, series(m, f"{m}_running_gap"), lw=1.8, color=color, label=name)
        if f"{m}_seen" in rows[0]:
            seen = t[[bool(r[f"{m}_seen"]) for r in rows]]
            if seen.size:
                ax_score.plot(seen, np.full_like(seen, -0.075 - 0.02 * i), ls="none", marker="|", ms=6, mew=1.2,
                              color=color, alpha=0.8, label=f"{name}: view was in its training set")
        undefined = t[[not r[f"{m}_defined"] for r in rows]]
        if undefined.size:
            ax_score.plot(undefined, np.zeros_like(undefined) - 0.03 - 0.03 * i, ls="none", marker="x", ms=5,
                          color=color, label=f"{name}: no core part in view")
    ax_score.set_ylim(-0.1, 1.05)
    ax_score.set_ylabel("core score\n(mean IoU over sunshield, mirror, bus)")
    ax_score.grid(True, lw=0.4, alpha=0.4)
    ax_score.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.9)   # the phase labels sit top-centre of each band
    ax_gap.axhline(0, color="#444444", lw=0.8)
    ax_gap.set_ylabel("gap per capture\n(path-traced minus fast-rendered)")
    ax_gap.grid(True, lw=0.4, alpha=0.4)
    if len(bold) > 1:
        ax_gap.legend(fontsize=8, loc="upper left", ncol=len(bold), framealpha=0.9)
    ax_sum.axhline(0, color="#444444", lw=0.8)
    ax_sum.set_ylabel("running sum of the gap\nfrom take-off")
    ax_sum.set_xlabel("simulated seconds from take-off")
    ax_sum.grid(True, lw=0.4, alpha=0.4)
    ax_sum.legend(fontsize=8, loc="upper left", framealpha=0.9, title="thin grey: the other models" if thin else None,
                  title_fontsize=8)
    ruler = ax_score.secondary_xaxis("top")
    if len(t) > 1 and np.all(np.diff(d) >= 0) and d[-1] > 0:
        ticks = np.linspace(t[0], t[-1], 6)
        ruler.set_xticks(ticks)
        ruler.set_xticklabels([f"{np.interp(x, t, d):.0f} m" for x in ticks], fontsize=8)
    ruler.set_xlabel("distance flown", fontsize=8, labelpad=6)
    fig.suptitle(f"Recognition along the flight path: {flight}", fontsize=12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ========================================================================================================
# COMMAND LINE: BUILD THE DELIVERY FOLDER
# ========================================================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stats", type=Path, required=True, help="Group 2's per_capture_stats.npz")
    p.add_argument("--captures-root", type=Path, required=True,
                   help="the capture archive root holding <flight>/episode_*/pairs.csv (group2/optionB/auto_capture)")
    p.add_argument("--telemetry-root", type=Path, required=True,
                   help="the flights' output root holding <flight>/metrics/telemetry.csv")
    p.add_argument("--out", type=Path, required=True, help="the delivery folder to write (created)")
    p.add_argument("--bold", action="append", default=None,
                   help=f"model key drawn in color (repeatable; default {RECOMMENDED} and every --per-frame model)")
    p.add_argument("--per-frame", action="append", default=[], metavar="CSV[=LABEL]",
                   help="our scorer's per_frame.csv, added as a model (label after '=')")
    p.add_argument("--no-thin", action="store_true", help="do not draw the other models thin and grey")
    p.add_argument("--summary-json", type=Path, help="Group 2's summary.json beside the stats, for the core set and provenance")
    p.add_argument("--class-names", default=",".join(CLASS_NAMES), help="the ten class names in id order")
    p.add_argument("--code-head", default="", help="the code revision to record in the provenance")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    class_names = tuple(args.class_names.split(","))
    core = CORE_NAMES
    provenance = {"stats": {"path": str(args.stats), "sha256": sha256_file(args.stats)}, "code_head": args.code_head,
                  "class_names": class_names}
    if args.summary_json:
        summary_json = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
        core = tuple(summary_json.get("core_classes", core))
        provenance["group2_summary"] = {"path": str(args.summary_json), "sha256": sha256_file(args.summary_json),
                                        "slurm_job": summary_json.get("slurm_job"), "created_utc": summary_json.get("created_utc")}
    provenance["core_classes"] = core
    stats = read_stats(args.stats, class_names, core)
    scores = dict(stats["scores"])
    labels = {RECOMMENDED: "Group 2's recommended checkpoint (tier2_seed1)"}
    per_frame_models = []
    for item in args.per_frame:
        path, _, label = item.partition("=")
        added = read_per_frame(path, label or None)
        scores.update(added)
        per_frame_models += list(added)
        provenance.setdefault("per_frame", []).append({"path": path, "sha256": sha256_file(path), "models": list(added)})
        for m in added:
            labels[m] = label or m
    bold = args.bold or [RECOMMENDED, *per_frame_models]
    missing = [m for m in bold if m not in scores]
    if missing:
        print(f"bold models not in the inputs: {missing}; available: {sorted(scores)}", file=sys.stderr)
        return 2
    thin = [] if args.no_thin else [m for m in scores if m not in bold]
    models = [*bold, *thin]
    flights = sorted(set(stats["flight_of"].values()))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tables, figures, summary_rows = {}, [], []
    for flight in flights:
        pairs = read_pairs(args.captures_root, flight)
        telemetry = read_telemetry(args.telemetry_root, flight)
        capture_ids = [c for c in stats["captures"] if stats["flight_of"][c] == flight]
        rows = along_path(scores, pairs, telemetry, capture_ids, models)
        with_seen = seen_models(scores, models)
        columns = [*FLIGHT_COLUMNS, *[c for m in models for c in (f"{m}_rt", f"{m}_pt", f"{m}_gap", f"{m}_running_gap", f"{m}_defined")],
                   *[f"{m}_seen" for m in with_seen]]
        relative = f"{flight}/along_path.csv"
        write_csv(out / relative, rows, columns)
        tables[relative] = {**FLIGHT_COLUMN_MEANINGS, **model_columns(models), **seen_columns(with_seen)}
        draw_flight(out / flight / "along_path.png", flight, rows, bold, thin, phase_bands(telemetry, pairs), labels)
        figures.append(f"{flight}/along_path.png")
        summary_rows += summarize(flight, rows, models)
        print(f"{flight}: {len(rows)} captures, " + "; ".join(
            f"{m} mean gap {s['mean_gap']} over {s['defined']} defined" for m, s in zip(models, summary_rows[-len(models):]) if m in bold))
    write_csv(out / "summary.csv", summary_rows, list(SUMMARY_COLUMNS))
    tables["summary.csv"] = SUMMARY_MEANINGS
    write_delivery(out, title="Recognition along the flight path: fast-rendered against path-traced (Option B, open loop)",
                   summary=[
                       "For each of our Option B flights, the core recognition score of a model at every capture, in flight order, "
                       "under the fast-rendered and the path-traced image of the same view; the gap between them; and the gap "
                       "summed from take-off. The robot flew on true state; the pictures changed nothing it did.",
                       f"Core score: mean IoU over {', '.join(core)} (Group 2's core set) for the capture, classes with no pixels "
                       "left out; a capture with no core part in truth or prediction under a renderer is undefined and drawn as a gap "
                       "by design. Gap: path-traced minus fast-rendered. Bold models: " + ", ".join(labels.get(m, m) for m in bold)
                       + (". Thin grey: " + ", ".join(thin) if thin else "") + ".",
                       "Horizontal axis: simulated seconds from take-off; the ruler above gives the distance flown; shaded bands are "
                       "the mission phases from the flight's telemetry.",
                   ],
                   tables=tables, figures=figures, provenance=provenance,
                   notes=["Scores come from Group 2's per-capture counts (and our scorer's per-frame table when present); nothing was "
                          "re-flown or re-scored here.",
                          "Every number here is a per-capture score or a mean of per-capture scores. Group 2's report pools the pixel "
                          "counts over all captures before taking the IoU, so its per-flight and per-model figures are higher than the "
                          "means in summary.csv; both are correct answers to different questions (how a typical capture scores, "
                          "against how the flight scores as one picture).",
                          "Flight order and times are from the capture archive's pairs.csv; distance and phase from telemetry.csv.",
                          "A model from our scorer's table carries a per-capture 'seen' flag: the view was in its training set. Our "
                          "fine-tuned copies were trained on frames of these same flights, so their scores on seen views measure "
                          "fit, not generalization; the summary counts them and the figure ticks them."])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
