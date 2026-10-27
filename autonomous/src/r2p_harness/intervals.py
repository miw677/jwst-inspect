"""We compute paired, mission-level confidence intervals for a collected R2P attempt: the path-traced minus rasterized gap of every episode metric, exact upper bounds for safety events, and pair-clustered intervals for perception agreement."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from r2p_harness import export
from r2p_harness.knobs import knob_float, knob_int, knob_str

EXPORTS_DIR = "exports"
INTERVALS_DIR = "intervals"
EPISODES_FILE = "episode_records.csv"
MANIFEST_FILE = "pair_manifest.csv"
PERCEPTION_DIR = "perception"
MISSIONS_FILE = "missions.csv"
ARM_A, ARM_B = "rasterized", "path_traced"
# the modes whose two arms fly their own trajectory, so a pair's gap is a mission-level difference; replay rows copy one arm
PAIRED_MODES = ("closed_loop_null", "closed_loop")
# episode_records columns by family, schema identifiers of README section 7; the primary outcome is fixed before any result is read
PRIMARY = ("final_coverage",)
SECONDARY = ("unique_coverage_fraction", "mirror_coverage_fraction", "sunshield_coverage_fraction", "time_to_coverage_target_s",
             "standoff_mae_m", "standoff_max_error_m", "p95_pointing_error_deg", "camera_aligned_fraction", "max_speed_mps",
             "max_angular_speed_radps", "path_length_m", "translation_effort_ns", "attitude_effort_nms", "min_range_m")
EVENTS = ("keepout_violation_count", "corridor_violation_count", "velocity_violation_count", "angular_velocity_violation_count",
          "outside_range_count", "collision_count", "abort_failed_count", "return_failed_count")
EVENT_FLAGS = ("safety_failed",)
INTERVAL_COLUMNS = ("source", "metric", "family", "unit", "n_pairs", "arm_a_mean", "arm_b_mean", "estimate", "ci_low", "ci_high",
                    "level", "resamples", "seed", "method", "events_a", "events_b", "rate_upper_a", "rate_upper_b", "note")
EXCLUSION_COLUMNS = ("pair_id", "reason")
_TRUE = {"true", "1", "True"}
# bisection steps for the exact binomial bound: 2^-60 is far below any reported digit
_BISECTION_STEPS = 60


def settings() -> dict:
    """We read the interval knobs: resamples (AL 477 sets a 1,000 floor), level, the bootstrap seed (the project seed) and the perception model folder."""
    values = {
        "resamples": knob_int("R2P_BOOTSTRAP_N", 10000),
        "level": knob_float("R2P_BOOTSTRAP_LEVEL", 0.95),
        "seed": knob_int("R2P_BOOTSTRAP_SEED", 50),
        "min_resamples": knob_int("R2P_BOOTSTRAP_MIN_N", 1000),
        "perception_model": knob_str("R2P_INTERVAL_PERCEPTION_MODEL", "deeplabv3_r50_s1_g2_squash"),
    }
    if values["resamples"] < values["min_resamples"]:
        raise ValueError(f"R2P_BOOTSTRAP_N={values['resamples']} is below the floor R2P_BOOTSTRAP_MIN_N={values['min_resamples']}")
    if not 0.5 < values["level"] < 1.0:
        raise ValueError(f"R2P_BOOTSTRAP_LEVEL={values['level']} must lie in (0.5, 1)")
    return values


def paired_bootstrap(values, *, resamples: int, level: float, seed: int) -> tuple[float, float, float]:
    """We return the mean of VALUES (one per pair) and its percentile bootstrap interval, resampling pairs with replacement."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size < 2 or not np.all(np.isfinite(data)):
        raise ValueError(f"paired_bootstrap needs at least two finite pair values, detected {data.size} with {int(np.sum(~np.isfinite(data)))} non-finite")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, size=(resamples, data.size))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(data.mean()), float(low), float(high)


def binomial_upper(events: int, trials: int, level: float) -> float:
    """We return the exact one-sided upper bound at LEVEL on a per-episode event rate from EVENTS in TRIALS (Clopper-Pearson; 3 percent near 0 of 100 at 0.95, AL 478)."""
    if trials <= 0 or not 0 <= events <= trials:
        raise ValueError(f"binomial_upper needs 0 <= events <= trials > 0, detected events={events} trials={trials}")
    if events == trials:
        return 1.0
    alpha = 1.0 - level

    def cdf(p: float) -> float:
        return sum(math.comb(trials, k) * p ** k * (1.0 - p) ** (trials - k) for k in range(events + 1))

    low, high = events / trials, 1.0
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2.0
        low, high = (middle, high) if cdf(middle) > alpha else (low, middle)
    return high


def _float(text) -> float:
    """We read one CSV cell as a float, mapping an empty or unreadable cell to NaN so it is counted, never guessed."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def mission_rows(root: Path) -> tuple[dict, list[dict]]:
    """We pair the two arms' episodes of every accepted pair in a paired mode and return {(pair_id, episode_id): {arm: row}} with the exclusion ledger."""
    exports = root / EXPORTS_DIR
    manifest = list(csv.DictReader(open(exports / MANIFEST_FILE, newline="", encoding="utf-8")))
    accepted = {}
    for row in manifest:
        if row["mode"] in PAIRED_MODES:
            accepted.setdefault(row["pair_id"], {})[row["arm"]] = row["accepted"] in _TRUE
    exclusions = [{"pair_id": pair_id, "reason": f"arms accepted {flags}"} for pair_id, flags in sorted(accepted.items())
                  if set(flags) != {ARM_A, ARM_B} or not all(flags.values())]
    keep = {pair_id for pair_id, flags in accepted.items() if set(flags) == {ARM_A, ARM_B} and all(flags.values())}
    missions: dict = {}
    for row in csv.DictReader(open(exports / EPISODES_FILE, newline="", encoding="utf-8")):
        if row["mode"] in PAIRED_MODES and row["pair_id"] in keep:
            missions.setdefault((row["pair_id"], row["episode_id"]), {})[row["arm"]] = row
    for key, arms in sorted(missions.items()):
        if set(arms) != {ARM_A, ARM_B}:
            exclusions.append({"pair_id": key[0], "reason": f"episode {key[1]} recorded for arms {sorted(arms)} only"})
    complete = {key: arms for key, arms in missions.items() if set(arms) == {ARM_A, ARM_B}}
    print(f"intervals missions attempt={root} manifest_pairs={len(accepted)} accepted_pairs={len(keep)} paired_missions={len(complete)} exclusions={len(exclusions)}", flush=True)
    return complete, exclusions


def gap_rows(missions: dict, conf: dict) -> list[dict]:
    """We build one interval row per episode metric: the path-traced minus rasterized gap for continuous metrics, event counts and exact rate bounds for safety events."""
    rows = []
    keys = sorted(missions)
    columns = set(missions[keys[0]][ARM_A]) if keys else set()
    common = {"source": "episode_records", "level": conf["level"], "resamples": conf["resamples"], "seed": conf["seed"]}
    for family, metrics in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for metric in metrics:
            if metric not in columns:
                rows.append({**common, "metric": metric, "family": family, "n_pairs": 0, "note": "column absent from episode_records"})
                continue
            a = np.array([_float(missions[key][ARM_A][metric]) for key in keys])
            b = np.array([_float(missions[key][ARM_B][metric]) for key in keys])
            finite = np.isfinite(a) & np.isfinite(b)
            row = {**common, "metric": metric, "family": family, "unit": "pair difference path_traced - rasterized", "n_pairs": int(finite.sum())}
            if finite.sum() < 2:
                rows.append({**row, "note": f"{int((~finite).sum())} of {len(keys)} pairs non-finite; no interval below two finite pairs"})
                continue
            estimate, low, high = paired_bootstrap(b[finite] - a[finite], resamples=conf["resamples"], level=conf["level"], seed=conf["seed"])
            rows.append({**row, "arm_a_mean": float(a[finite].mean()), "arm_b_mean": float(b[finite].mean()), "estimate": estimate,
                         "ci_low": low, "ci_high": high, "method": "paired percentile bootstrap over pairs",
                         "note": f"{int((~finite).sum())} pairs non-finite and left out" if (~finite).any() else ""})
    for metric in (*EVENTS, *EVENT_FLAGS):
        if metric not in columns:
            rows.append({**common, "metric": metric, "family": "safety", "n_pairs": 0, "note": "column absent from episode_records"})
            continue
        counted = {}
        for arm in (ARM_A, ARM_B):
            cells = [missions[key][arm][metric] for key in keys]
            counted[arm] = sum(1 for cell in cells if (cell in _TRUE) or (_float(cell) > 0))
        n = len(keys)
        rows.append({**common, "metric": metric, "family": "safety", "unit": "episodes with at least one event", "n_pairs": n,
                     "events_a": counted[ARM_A], "events_b": counted[ARM_B], "method": "exact one-sided binomial upper bound per arm",
                     "rate_upper_a": binomial_upper(counted[ARM_A], n, conf["level"]) if n else None,
                     "rate_upper_b": binomial_upper(counted[ARM_B], n, conf["level"]) if n else None})
    return rows


def perception_rows(root: Path, conf: dict) -> list[dict]:
    """We read the perception missions table of the configured model and return one pair-clustered interval row per agreement metric, or none when the attempt was not scored."""
    table = root / PERCEPTION_DIR / conf["perception_model"] / "tables" / MISSIONS_FILE
    if not table.is_file():
        print(f"intervals perception absent table={table}; no perception rows", flush=True)
        return []
    rows = list(csv.DictReader(open(table, newline="", encoding="utf-8")))
    metrics = [name for name in rows[0] if name == "pixel_agreement_mean" or (name.startswith("iou_") and name.endswith("_mean"))]
    out = []
    for metric in metrics:
        per_pair: dict = {}
        for row in rows:
            value = _float(row[metric])
            if math.isfinite(value):
                per_pair.setdefault(row["pair_id"], []).append(value)
        values = [float(np.mean(items)) for _, items in sorted(per_pair.items())]
        row = {"source": f"perception/{conf['perception_model']}", "metric": metric, "family": "perception",
               "unit": "RT-versus-PT agreement of predicted masks, mission mean, pair mean of its two arms", "n_pairs": len(values),
               "level": conf["level"], "resamples": conf["resamples"], "seed": conf["seed"]}
        if len(values) < 2:
            out.append({**row, "note": "no interval below two scored pairs"})
            continue
        estimate, low, high = paired_bootstrap(values, resamples=conf["resamples"], level=conf["level"], seed=conf["seed"])
        out.append({**row, "estimate": estimate, "ci_low": low, "ci_high": high, "method": "percentile bootstrap over pairs"})
    return out


def run(root: Path) -> Path:
    """We write intervals/intervals.csv, exclusions.csv and intervals.json for the attempt ROOT and return the folder."""
    conf = settings()
    print(f"intervals start attempt={root} resamples={conf['resamples']} level={conf['level']} seed={conf['seed']} perception_model={conf['perception_model']}", flush=True)
    missions, exclusions = mission_rows(root)
    rows = gap_rows(missions, conf) + perception_rows(root, conf)
    # beside perception/, outside the validated export, so the export manifest and its checks are unchanged
    folder = root / INTERVALS_DIR
    export.write_csv(folder / "intervals.csv", rows, INTERVAL_COLUMNS)
    export.write_csv(folder / "exclusions.csv", exclusions, EXCLUSION_COLUMNS)
    inputs = [root / EXPORTS_DIR / EPISODES_FILE, root / EXPORTS_DIR / MANIFEST_FILE]
    inputs += [p for p in [root / PERCEPTION_DIR / conf["perception_model"] / "tables" / MISSIONS_FILE] if p.is_file()]
    sidecar = {"attempt": root.as_posix(), "settings": conf, "paired_missions": len(missions), "exclusions": len(exclusions), "rows": len(rows),
               "inputs": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    export.atomic_write_json(folder / "intervals.json", sidecar)
    primary = next((row for row in rows if row["metric"] == PRIMARY[0]), {})
    print(f"intervals done attempt={root} rows={len(rows)} exclusions={len(exclusions)} primary={PRIMARY[0]} estimate={primary.get('estimate')} ci=[{primary.get('ci_low')}, {primary.get('ci_high')}] n_pairs={primary.get('n_pairs')} folder={folder}", flush=True)
    return folder
