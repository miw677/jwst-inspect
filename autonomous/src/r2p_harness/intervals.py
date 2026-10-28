"""We compute paired, mission-level confidence intervals for a collected R2P attempt: the path-traced minus rasterized gap of every episode metric, the primary time to the coverage target censored at the planned mission end in an accepted arm that never reached it, with the arms the base ended early reported beside it, and, for a gated attempt, of the gate's dwell fraction and override steps, exact upper bounds for safety events, and pair-clustered intervals for perception agreement; a percentile interval whose endpoint the number of pairs fixes by construction is flagged."""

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
STEP_RECORDS_FILE = "step_records.csv"
PLAN_FILE = "plan.json"
PERCEPTION_DIR = "perception"
MISSIONS_FILE = "missions.csv"
ARM_A, ARM_B = "rasterized", "path_traced"
# the modes whose two arms fly their own trajectory, so a pair's gap is a mission-level difference; replay rows copy one arm
PAIRED_MODES = ("closed_loop_null", "closed_loop")
# episode_records columns by family, schema identifiers of README section 7; D-jwei-074 fixed the primary after R01 interim values were read, before R01's final values and any G01 flight
PRIMARY = ("time_to_coverage_target_s",)
SECONDARY = ("unique_coverage_fraction", "final_coverage", "mirror_coverage_fraction", "sunshield_coverage_fraction",
             "standoff_mae_m", "standoff_max_error_m", "p95_pointing_error_deg", "camera_aligned_fraction", "max_speed_mps",
             "max_angular_speed_radps", "path_length_m", "translation_effort_ns", "attitude_effort_nms", "min_range_m")
# metrics whose missing value, in an accepted arm whose time the base defines, means the target was never reached: censored at the arm's planned mission end
CENSORED = ("time_to_coverage_target_s",)
# the base sets the time only for a whole target, and under segment_total_nbv only with fresh-region task semantics (jwst_code/autonomous/evaluation/metrics.py)
TIME_TARGET_COLUMN, TIME_MODE_COLUMN, TIME_SEMANTICS_COLUMN = "inspection_target", "inspection_mode", "inspection_task_semantics"
WHOLE_TARGET, SEGMENT_MODE, FRESH_REGION_SEMANTICS = "whole", "segment_total_nbv", "fresh_region_visit_v1"
# termination reasons of an episode that ran to its planned end or was cut before it ended, so not ended early by the base
PLANNED_END_REASONS = ("timeout", "running", "")
EVENTS = ("keepout_violation_count", "corridor_violation_count", "velocity_violation_count", "angular_velocity_violation_count",
          "outside_range_count", "collision_count", "abort_failed_count", "return_failed_count")
EVENT_FLAGS = ("safety_failed",)
# a gated attempt's direct outcome per mission and arm, counted from its gate ledgers as gate-report dwell_rates counts them
GATE_METRICS = ("inspect_dwell_fraction", "override_steps")
INTERVAL_COLUMNS = ("source", "metric", "family", "unit", "n_pairs", "arm_a_mean", "arm_b_mean", "estimate", "ci_low", "ci_high",
                    "level", "resamples", "seed", "method", "events_a", "events_b", "rate_upper_a", "rate_upper_b", "note", "percentile_degenerate",
                    "censored_a", "censored_b", "ended_early_a", "ended_early_b")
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


def percentile_degenerate(values, level: float) -> tuple[bool, str]:
    """We tell whether a percentile bootstrap interval over these pair values has an endpoint fixed by construction: a resample is all k of n pairs tied at an extreme with probability (k/n)^n, and when that reaches alpha/2 (alpha = 1 - level) the tail quantile of the resampled means is that extreme pair value itself, whatever the data; the estimate and interval are unchanged."""
    data = np.asarray(values, dtype=np.float64)
    n = int(data.size)
    tail = (1.0 - level) / 2.0
    ends = []
    for end, extreme in (("ci_low", float(data.min())), ("ci_high", float(data.max()))):
        tied = int(np.sum(data == extreme))
        probability = (tied / n) ** n
        if probability >= tail:
            ends.append(f"{end} is the {'minimum' if end == 'ci_low' else 'maximum'} pair value {extreme!r} by construction ({tied} of {n} pairs drawn alone with probability {probability:.4g} >= alpha/2 {tail:.4g})")
    return bool(ends), "; ".join(ends)


def _paired_row(row: dict, a, b, conf: dict, count: int) -> dict:
    """We complete one paired row from the two arms' values over COUNT missions: the path-traced minus rasterized bootstrap over the pairs finite in both arms, its degeneracy flag, and a note naming the pairs left out."""
    finite = np.isfinite(a) & np.isfinite(b)
    row = {**row, "n_pairs": int(finite.sum())}
    if finite.sum() < 2:
        return {**row, "note": f"{int((~finite).sum())} of {count} pairs non-finite; no interval below two finite pairs"}
    gaps = b[finite] - a[finite]
    estimate, low, high = paired_bootstrap(gaps, resamples=conf["resamples"], level=conf["level"], seed=conf["seed"])
    degenerate, why = percentile_degenerate(gaps, conf["level"])
    notes = [f"{int((~finite).sum())} pairs non-finite and left out"] if (~finite).any() else []
    notes += [why] if degenerate else []
    return {**row, "arm_a_mean": float(a[finite].mean()), "arm_b_mean": float(b[finite].mean()), "estimate": estimate,
            "ci_low": low, "ci_high": high, "method": "paired percentile bootstrap over pairs", "note": "; ".join(notes), "percentile_degenerate": degenerate}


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


def early_ended_arms(root: Path) -> list[dict]:
    """We list every paired-mode arm left unaccepted because the base ended its episode before the planned end (keep-out, range, collision, invalid state): verify_arm accepts only an arm whose saved rows equal episodes x max_steps, so its pair is left out, never censored; each entry carries the saved and expected rows from pair_manifest and the termination reasons and digest of its arm receipt when the plan names one."""
    from r2p_harness import arms, base
    manifest = list(csv.DictReader(open(root / EXPORTS_DIR / MANIFEST_FILE, newline="", encoding="utf-8")))
    roots = {}
    if (root / PLAN_FILE).is_file():
        plan = json.loads((root / PLAN_FILE).read_text(encoding="utf-8"))
        roots = {(pair["pair_id"], arm["arm"]): Path(arm["arm_root"]) for pair in plan.get("pairs", []) for arm in pair.get("arms", [])}
    found = []
    for row in manifest:
        if row["mode"] not in PAIRED_MODES or row["accepted"] in _TRUE:
            continue
        arm_root = roots.get((row["pair_id"], row["arm"]))
        receipt_path = None if arm_root is None else arm_root / arms.RECEIPT_NAME
        reasons, digest = None, None
        if receipt_path is not None and receipt_path.is_file():
            data = receipt_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            episodes = (json.loads(data).get("conditions") or {}).get("episode_termination")
            if isinstance(episodes, list):
                reasons = [str(item.get("termination_reason") or "") for item in episodes if isinstance(item, dict)]
        saved, expected = _float(row.get("saved_rows")), _float(row.get("episodes")) * _float(row.get("max_steps"))
        short = math.isfinite(saved) and math.isfinite(expected) and saved < expected and row.get("status_state") == base.FLIGHT_COMPLETED_STATE
        terminal = [reason for reason in (reasons or []) if reason not in PLANNED_END_REASONS]
        if not (short or terminal):
            continue
        found.append({"pair_id": row["pair_id"], "arm": row["arm"], "status_state": row.get("status_state"), "saved_rows": int(saved) if math.isfinite(saved) else None,
                      "expected_rows": int(expected) if math.isfinite(expected) else None, "termination_reasons": reasons,
                      "receipt": None if receipt_path is None or digest is None else receipt_path.as_posix(), "receipt_sha256": digest})
    print(f"intervals early ends attempt={root} unaccepted_paired_arms={sum(1 for row in manifest if row['mode'] in PAIRED_MODES and row['accepted'] not in _TRUE)} "
          f"ended_early={len(found)} {[(arm['pair_id'], arm['arm'], arm['termination_reasons']) for arm in found]}", flush=True)
    return found


def _early_text(arm: dict) -> str:
    """We name one early-ended arm for the exclusion ledger: its saved against expected rows and its recorded termination reasons."""
    reasons = "unread, no arm receipt" if arm["termination_reasons"] is None else ", ".join(arm["termination_reasons"]) or "empty"
    return f"{arm['arm']} ended early by the base: saved_rows {arm['saved_rows']} of {arm['expected_rows']}, termination_reason {reasons}"


def time_refusal(row: dict) -> str:
    """We return why a mission arm's missing time_to_coverage_target_s cannot be read as the target never reached, because the base never sets the time for its inspection target or mode, or an empty string when it can."""
    for column in (TIME_TARGET_COLUMN, TIME_MODE_COLUMN):
        if column not in row:
            return f"{column} absent from episode_records, so a missing time cannot be read as the target never reached"
    if row[TIME_TARGET_COLUMN] != WHOLE_TARGET:
        return f"{TIME_TARGET_COLUMN} {row[TIME_TARGET_COLUMN]!r} is not {WHOLE_TARGET!r}: the base sets no coverage target and no time for it"
    if row[TIME_MODE_COLUMN] == SEGMENT_MODE and row.get(TIME_SEMANTICS_COLUMN) != FRESH_REGION_SEMANTICS:
        return f"{TIME_MODE_COLUMN} {SEGMENT_MODE!r} without {TIME_SEMANTICS_COLUMN} {FRESH_REGION_SEMANTICS!r}: the base never sets the time in that mode"
    return ""


def censor_refusals(missions: dict) -> dict:
    """We return {(pair_id, episode_id, arm): reason} for every paired mission arm whose missing time the base never sets, so it is never censored."""
    refused = {(*key, arm): why for key, arms in missions.items() for arm, row in arms.items() if (why := time_refusal(row))}
    print(f"intervals censor refusals arms={sum(len(arms) for arms in missions.values())} refused={len(refused)} reasons={sorted(set(refused.values()))}", flush=True)
    return refused


def planned_end(max_steps: float, duration_s: float, steps: float) -> float:
    """We return a mission arm's planned end in seconds, MAX_STEPS control steps at the arm's own control step DURATION_S / STEPS (the base sums one constant dt_s per step); an accepted arm flew all its steps, so this is its own duration_s; NaN when a value is unreadable or not positive."""
    if not all(math.isfinite(value) and value > 0 for value in (max_steps, duration_s, steps)):
        return math.nan
    return duration_s * (max_steps / steps)


def mission_ends(root: Path, missions: dict) -> dict:
    """We return {(pair_id, episode_id, arm): planned end in seconds} for every paired mission arm, its max_steps read from the arm's pair_manifest row."""
    planned = {(row["pair_id"], row["arm"]): _float(row.get("max_steps"))
               for row in csv.DictReader(open(root / EXPORTS_DIR / MANIFEST_FILE, newline="", encoding="utf-8")) if row["mode"] in PAIRED_MODES}
    ends = {(*key, arm): planned_end(planned.get((key[0], arm), math.nan), _float(row.get("duration_s")), _float(row.get("steps")))
            for key, arms in missions.items() for arm, row in arms.items()}
    known = [value for value in ends.values() if math.isfinite(value)]
    print(f"intervals planned ends attempt={root} arms={len(ends)} unreadable={len(ends) - len(known)} max_steps={sorted({v for v in planned.values() if math.isfinite(v)})} "
          f"planned_end_s_min={min(known, default=None)} planned_end_s_max={max(known, default=None)}", flush=True)
    return ends


def censoring_record(missions: dict, ends: dict, rows: list[dict], refused: dict | None = None, early: list | None = None) -> dict:
    """We record for intervals.json, per censored metric, its row's censored and early-ended counts, every paired mission arm with a missing value (planned end, steps, duration, termination reason, whether it was censored or why not, whether its pair entered an interval) and every arm the base ended early, whose pair is left out."""
    keys, refused, early = sorted(missions), refused or {}, early or []
    record = {}
    for metric in CENSORED:
        row = next((item for item in rows if item["metric"] == metric and item["source"] == "episode_records"), {})
        # a pair enters an interval only when the row has one, two finite pairs at least
        has_interval = row.get("estimate") is not None
        entry = {"rule": "a missing value of an accepted arm whose time the base defines (inspection_target whole; under segment_total_nbv only with fresh_region_visit_v1) "
                         "is the target never reached and is censored at the arm's planned mission end; any other missing value stays missing and its pair is left out; "
                         "an arm the base ended before the planned end is not accepted (verify_arm), so its pair is left out and listed under ended_early, never censored",
                 "planned_end": "pair_manifest max_steps control steps at the arm's own control step, episode_records duration_s / steps",
                 "n_pairs": row.get("n_pairs"), "censored_a": row.get("censored_a"), "censored_b": row.get("censored_b"),
                 "ended_early_a": row.get("ended_early_a"), "ended_early_b": row.get("ended_early_b"), "missing_arms": [], "ended_early": early}
        if keys and metric in missions[keys[0]][ARM_A]:
            arms = _censored_arms(missions, keys, ends, metric, refused)
            entered = np.isfinite(arms[ARM_A][0]) & np.isfinite(arms[ARM_B][0]) & has_interval
            for index, key in enumerate(keys):
                for arm in (ARM_A, ARM_B):
                    source = missions[key][arm]
                    if not math.isfinite(_float(source[metric])):
                        end = ends.get((*key, arm), math.nan)
                        entry["missing_arms"].append({"pair_id": key[0], "episode_id": key[1], "arm": arm, "censored": bool(arms[arm][1][index]),
                                                      "planned_end_s": end if math.isfinite(end) else None, "steps": source.get("steps"),
                                                      "duration_s": source.get("duration_s"), "termination_reason": source.get("termination_reason"),
                                                      "censor_refused": refused.get((*key, arm)) or None, "pair_in_interval": bool(entered[index])})
        record[metric] = entry
    return record


def censor(values, ends) -> tuple[np.ndarray, np.ndarray]:
    """We replace each missing value by its arm's planned mission end where that end is known and return the values with the mask of the arms so censored."""
    values, ends = np.asarray(values, dtype=np.float64), np.asarray(ends, dtype=np.float64)
    censored = ~np.isfinite(values) & np.isfinite(ends)
    return np.where(censored, ends, values), censored


def _censored_arms(missions: dict, keys: list, ends: dict, metric: str, refused: dict | None = None) -> dict:
    """We return, per arm, the values of METRIC over KEYS with every missing value censored at the arm's planned end, except for an arm whose time the base never sets (REFUSED), and the censored mask."""
    refused = refused or {}
    return {arm: censor([_float(missions[key][arm][metric]) for key in keys],
                        [math.nan if (*key, arm) in refused else ends.get((*key, arm), math.nan) for key in keys]) for arm in (ARM_A, ARM_B)}


def _censored_row(row: dict, arms: dict, missions: dict, keys: list, metric: str, refused: dict, early: list) -> dict:
    """We add to a censored metric's paired row the arms censored per arm among the pairs that entered it and, when the row has an estimate, that it is then a bound and in which direction; the arms whose missing time was not censored and why; and the arms the base ended early, whose pairs are left out."""
    (a, mask_a), (b, mask_b) = arms[ARM_A], arms[ARM_B]
    finite = np.isfinite(a) & np.isfinite(b)
    count_a, count_b = int((mask_a & finite).sum()), int((mask_b & finite).sum())
    early_a, early_b = sum(1 for arm in early if arm["arm"] == ARM_A), sum(1 for arm in early if arm["arm"] == ARM_B)
    row = {**row, "censored_a": count_a, "censored_b": count_b, "ended_early_a": early_a, "ended_early_b": early_b}
    notes = []
    if count_a or count_b:
        used = sorted({float(value) for value in np.concatenate([a[mask_a & finite], b[mask_b & finite]])})
        note = (f"{count_a} {ARM_A} and {count_b} {ARM_B} arms of {int(finite.sum())} pairs never reached the coverage target and are censored at the planned mission end "
                f"({', '.join(f'{value:.9g}' for value in used)} s)")
        if row.get("estimate") is not None:
            if count_a and count_b:
                direction = "in no fixed direction, since censored path_traced arms pull it down and censored rasterized arms pull it up"
            elif count_b:
                direction = "from below, since a censored path_traced time is at most its true time"
            else:
                direction = "from above, since a censored rasterized time is at most its true time"
            note += f": the estimate is exact for the time restricted to that end and only a bound on the unrestricted difference, {direction}"
        notes.append(note)
    missing_refused = [(key, arm) for key in keys for arm in (ARM_A, ARM_B) if (*key, arm) in refused and not math.isfinite(_float(missions[key][arm][metric]))]
    if missing_refused:
        notes.append(f"{sum(1 for _, arm in missing_refused if arm == ARM_A)} {ARM_A} and {sum(1 for _, arm in missing_refused if arm == ARM_B)} {ARM_B} arms with a missing time are not censored, "
                     f"because the base never sets the time for them ({'; '.join(sorted({refused[(*key, arm)] for key, arm in missing_refused}))}), so their pairs are left out")
    if early:
        reasons = sorted({reason for arm in early for reason in (arm["termination_reasons"] or ["unread"]) if reason not in PLANNED_END_REASONS})
        notes.append(f"{early_a} {ARM_A} and {early_b} {ARM_B} arms were ended by the base before the planned mission end (termination_reason {', '.join(reasons) or 'not recorded'}) "
                     f"and are not accepted, so their {len({arm['pair_id'] for arm in early})} pairs are left out (exclusions.csv), not censored, and the estimate omits those failures")
    return {**row, "note": "; ".join(part for part in (*notes, row.get("note")) if part)}


def gap_rows(missions: dict, conf: dict, ends: dict, refused: dict | None = None, early: list | None = None) -> list[dict]:
    """We build one interval row per episode metric: the path-traced minus rasterized gap for continuous metrics, a CENSORED metric's missing value taken as the arm's planned end from ENDS unless REFUSED and counted per arm with the EARLY-ended arms beside it, event counts and exact rate bounds for safety events."""
    rows = []
    keys = sorted(missions)
    refused, early = refused or {}, early or []
    columns = set(missions[keys[0]][ARM_A]) if keys else set()
    common = {"source": "episode_records", "level": conf["level"], "resamples": conf["resamples"], "seed": conf["seed"]}
    for family, metrics in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for metric in metrics:
            if metric not in columns:
                rows.append({**common, "metric": metric, "family": family, "n_pairs": 0, "note": "column absent from episode_records"})
                continue
            row = {**common, "metric": metric, "family": family, "unit": "pair difference path_traced - rasterized"}
            if metric in CENSORED:
                arms = _censored_arms(missions, keys, ends, metric, refused)
                rows.append(_censored_row(_paired_row(row, arms[ARM_A][0], arms[ARM_B][0], conf, len(keys)), arms, missions, keys, metric, refused, early))
                continue
            a = np.array([_float(missions[key][ARM_A][metric]) for key in keys])
            b = np.array([_float(missions[key][ARM_B][metric]) for key in keys])
            rows.append(_paired_row(row, a, b, conf, len(keys)))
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
        degenerate, why = percentile_degenerate(values, conf["level"])
        out.append({**row, "estimate": estimate, "ci_low": low, "ci_high": high, "method": "percentile bootstrap over pairs", "note": why, "percentile_degenerate": degenerate})
    return out


def gate_mission_values(root: Path) -> tuple[dict, dict, dict] | None:
    """We count, for a gated attempt, each mission's inspect_dwell_fraction and override_steps per arm from the arm's gate ledger, policy-input ledger and step_records phase, as gate-report dwell_rates counts them, with the digest of every ledger read and the gate knob values that shaped the counts; None for an ungated attempt or one without a plan."""
    from r2p_harness import firewall, perception_gate, validate
    if not (root / PLAN_FILE).is_file():
        return None
    inputs = validate.AttemptInputs(root)
    if not firewall.gated(inputs.plan):
        return None
    phase_name = perception_gate.knob_value("R2P_GATE_INSPECT_PHASE")
    phases = perception_gate.step_phases(inputs)
    values, digests = {}, {}
    for pair in inputs.plan["pairs"]:
        for arm in pair["arms"]:
            record = firewall.arm_record(inputs, pair, arm, validate.OWN_RUN_FOUND)
            if record["captures"] is None or record["policy"] is None:
                # a missing ledger leaves this arm's missions NaN, so its pairs are left out with a note
                print(f"intervals gate ledgers unreadable pair_id={pair['pair_id']} arm={arm['arm']} problems={record['problems']}", flush=True)
                continue
            digests.update({path: export.sha256_file(Path(path)) for path in record["paths"]})
            for episode, counts in perception_gate.arm_dwell_counts(record, phases, pair["pair_id"], arm["arm"], phase_name).items():
                fraction = counts["inspect_dwells"] / counts["inspect_captures"] if counts["inspect_captures"] else math.nan
                values[(pair["pair_id"], int(episode), arm["arm"])] = {"inspect_dwell_fraction": fraction, "override_steps": float(counts["override_steps"])}
    print(f"intervals gate values attempt={root} arm_missions={len(values)} ledgers={len(digests)} inspect_phase={phase_name}", flush=True)
    return values, digests, {"R2P_GATE_INSPECT_PHASE": phase_name}


def gate_rows(root: Path, missions: dict, conf: dict) -> tuple[list[dict], dict, dict]:
    """We build, for a gated attempt, one paired interval row per gate metric over the accepted missions, the path-traced minus rasterized difference with the same bootstrap, exclusions and degeneracy flag as the episode metrics, and return the ledger digests read and the gate knob values used; no rows for an ungated attempt."""
    found = gate_mission_values(root)
    if found is None:
        return [], {}, {}
    values, digests, gate_settings = found
    keys = sorted(missions)
    common = {"source": "gate_ledgers", "family": "gate", "level": conf["level"], "resamples": conf["resamples"], "seed": conf["seed"]}
    rows = []
    for metric in GATE_METRICS:
        a = np.array([values.get((key[0], int(key[1]), ARM_A), {}).get(metric, math.nan) for key in keys], dtype=np.float64)
        b = np.array([values.get((key[0], int(key[1]), ARM_B), {}).get(metric, math.nan) for key in keys], dtype=np.float64)
        rows.append(_paired_row({**common, "metric": metric, "unit": "pair difference path_traced - rasterized"}, a, b, conf, len(keys)))
    return rows, digests, gate_settings


def run(root: Path) -> Path:
    """We write intervals/intervals.csv, exclusions.csv and intervals.json for the attempt ROOT and return the folder."""
    conf = settings()
    print(f"intervals start attempt={root} resamples={conf['resamples']} level={conf['level']} seed={conf['seed']} perception_model={conf['perception_model']}", flush=True)
    missions, exclusions = mission_rows(root)
    early = early_ended_arms(root)
    # the exclusion ledger names, beside the acceptance flags, each arm the base ended early
    exclusions = [{**row, "reason": "; ".join([row["reason"], *(_early_text(arm) for arm in early if arm["pair_id"] == row["pair_id"])])} for row in exclusions]
    ends = mission_ends(root, missions)
    refused = censor_refusals(missions)
    gated, ledgers, gate_settings = gate_rows(root, missions, conf)
    rows = gap_rows(missions, conf, ends, refused, early) + gated + perception_rows(root, conf)
    censoring = censoring_record(missions, ends, rows, refused, early)
    # beside perception/, outside the validated export, so the export manifest and its checks are unchanged
    folder = root / INTERVALS_DIR
    export.write_csv(folder / "intervals.csv", rows, INTERVAL_COLUMNS)
    export.write_csv(folder / "exclusions.csv", exclusions, EXCLUSION_COLUMNS)
    inputs = [root / EXPORTS_DIR / EPISODES_FILE, root / EXPORTS_DIR / MANIFEST_FILE]
    inputs += [p for p in [root / PERCEPTION_DIR / conf["perception_model"] / "tables" / MISSIONS_FILE] if p.is_file()]
    if gated:
        # the plan names the pairs and arms whose ledgers are read, and step_records gives the phase of each capture
        inputs += [root / EXPORTS_DIR / STEP_RECORDS_FILE, root / PLAN_FILE]
    elif any(arm["receipt"] for arm in early):
        # the plan named the arm roots whose receipts gave the early-ended arms' termination reasons
        inputs += [root / PLAN_FILE]
    sidecar = {"attempt": root.as_posix(), "settings": conf, "paired_missions": len(missions), "exclusions": len(exclusions), "rows": len(rows),
               "inputs": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}, "gate_ledgers": ledgers, "gate_settings": gate_settings,
               "primary": PRIMARY[0], "censoring": censoring}
    export.atomic_write_json(folder / "intervals.json", sidecar)
    for row in rows:
        if row.get("percentile_degenerate"):
            print(f"intervals note metric={row['metric']} n_pairs={row['n_pairs']} percentile interval degenerate: {row['note']}", flush=True)
    for metric, entry in censoring.items():
        print(f"intervals censored metric={metric} censored_a={entry['censored_a']} censored_b={entry['censored_b']} n_pairs={entry['n_pairs']} missing_arms={len(entry['missing_arms'])} "
              f"left_out={sum(not arm['censored'] for arm in entry['missing_arms'])} refused={sum(1 for arm in entry['missing_arms'] if arm['censor_refused'])} "
              f"ended_early_a={entry['ended_early_a']} ended_early_b={entry['ended_early_b']}", flush=True)
    primary = next((row for row in rows if row["metric"] == PRIMARY[0]), {})
    print(f"intervals done attempt={root} rows={len(rows)} exclusions={len(exclusions)} primary={PRIMARY[0]} estimate={primary.get('estimate')} ci=[{primary.get('ci_low')}, {primary.get('ci_high')}] "
          f"n_pairs={primary.get('n_pairs')} censored_a={primary.get('censored_a')} censored_b={primary.get('censored_b')} ended_early_a={primary.get('ended_early_a')} "
          f"ended_early_b={primary.get('ended_early_b')} folder={folder}", flush=True)
    return folder
