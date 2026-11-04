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
# G autonomous/environment/task_rules.py:256-260 and inspection_environment.py:1525-1536, names in definitions.py:117-128: the termination reasons with which the base ends an episode before its planned end; timeout is the planned end, and the recorder's error, manual_stop and completed (evaluation/recorder.py:824-827, 937) mark a stopped or failed flight, not a base termination; mission_success, the opt-in stop at the coverage target written at inspection_environment.py:1067-1070, is not among them, since verify_arm accepts it under stop_on_coverage_target
BASE_END_REASONS = ("keepout_violation", "outside_max_range", "collision", "invalid_state", "recovery_failed", "propellant_reserve")
EVENTS = ("keepout_violation_count", "corridor_violation_count", "velocity_violation_count", "angular_velocity_violation_count",
          "outside_range_count", "collision_count", "abort_failed_count", "return_failed_count")
EVENT_FLAGS = ("safety_failed",)
# a gated attempt's direct outcome per mission and arm, counted from its gate ledgers as gate-report dwell_rates counts them
GATE_METRICS = ("inspect_dwell_fraction", "override_steps")
INTERVAL_COLUMNS = ("source", "metric", "family", "unit", "n_pairs", "arm_a_mean", "arm_b_mean", "estimate", "ci_low", "ci_high",
                    "level", "resamples", "seed", "method", "events_a", "events_b", "rate_upper_a", "rate_upper_b", "note", "percentile_degenerate",
                    "censored_a", "censored_b", "ended_early_a", "ended_early_b")
EXCLUSION_COLUMNS = ("pair_id", "reason")
# the pair_manifest column of the stop_on_coverage_target dimension (base.STOP_DIMENSION_KEY), empty for a plan built before it
STOP_COLUMN = "stop_on_coverage_target"
# what the stop does to a row whose value depends on how long an arm flew, noted only when some paired mission stopped (stop_note): secondary and safety rows, then the gate rows by metric
STOP_NOTE = ("each arm is measured to its own end, the step its mission succeeded or the planned end when it never did, so exposure differs within a pair where an arm stopped, "
             "final_coverage sits just above the target in an arm that stopped, and events after the target are not counted")
STOP_GATE_NOTES = {"override_steps": "each arm's overrides are counted over its own flown steps, so exposure differs within a pair where an arm stopped, and overrides after the target are not counted",
                   "inspect_dwell_fraction": "each arm's fraction is taken over its own captures to its end"}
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
    if count == 0:
        return {**row, "note": "no pair with both arms accepted in a paired mode (exclusions.csv); no interval below two finite pairs"}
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


def episode_columns(root: Path) -> list[str]:
    """We read the episode_records header, the metric columns the export carries whether or not any pair is accepted."""
    with open(root / EXPORTS_DIR / EPISODES_FILE, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh), [])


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


def local_arm_roots(root: Path) -> tuple[dict, list[str]]:
    """We map every planned arm to {(pair_id, arm): (arm root inside the analysed attempt ROOT or None, run_id)}: the plan's absolute arm_root re-rooted from the plan's attempt_root, so a copied attempt reads its own receipts; an arm root outside both is never read and is named in the second return value."""
    if not (root / PLAN_FILE).is_file():
        return {}, []
    plan = json.loads((root / PLAN_FILE).read_text(encoding="utf-8"))
    here = Path(root).absolute()
    origins = [here] + ([Path(plan["attempt_root"])] if plan.get("attempt_root") else [])
    roots, outside = {}, []
    for pair in plan.get("pairs", []):
        for arm in pair.get("arms", []):
            planned, local = Path(arm["arm_root"]), None
            for origin in origins:
                try:
                    local = here / planned.relative_to(origin)
                    break
                except ValueError:
                    continue
            if local is None:
                outside.append(f"{pair['pair_id']}/{arm['arm']} arm_root {planned} outside the attempt {here} and its plan attempt_root {plan.get('attempt_root')}")
            roots[(pair["pair_id"], arm["arm"])] = (local, arm.get("run_id"))
    return roots, outside


def _receipt_flight(path: Path) -> dict | None:
    """We read one arm receipt as a flight: its digest, its episodes' termination reasons (None when it records none, as an abandoned arm's receipt does), the reasons verify_arm refused it for and its counts, or None when the file is absent."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    receipt = json.loads(data)
    episodes = (receipt.get("conditions") or {}).get("episode_termination")
    reasons = [str(item.get("termination_reason") or "") for item in episodes if isinstance(item, dict)] if isinstance(episodes, list) else None
    refusals = [str(item) for item in receipt.get("reasons") or []]
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "reasons": reasons, "refusals": refusals, "counts": receipt.get("counts") or {}}


def _retired_flights(root: Path, run_id: str | None) -> list[dict]:
    """We read the receipts of an arm's earlier flights that cli run moved to retired_arms/<utc>_job<job>/<run_id>/ before flying it again, newest first."""
    from r2p_harness import arms, cli
    folder = Path(root).absolute() / cli.RETIRED_ARMS_DIR
    if not run_id or not folder.is_dir():
        return []
    flights = (_receipt_flight(batch / run_id / arms.RECEIPT_NAME) for batch in sorted(folder.iterdir(), reverse=True) if batch.is_dir())
    return [flight for flight in flights if flight is not None]


def ended_early_cause(state, saved: float, expected: float, reasons, stop: bool | None = None, refusals=()) -> str:
    """We return why an unaccepted arm's flight is not one the base ended before its planned end, or an empty string when it is: it completed, saved fewer rows than episodes x max_steps, and its receipt records a BASE_END_REASONS termination; an episode that ended mission_success is named for what verify_arm made of it: refused because the plan's STOP (the pair_manifest stop_on_coverage_target cell) is not on, refused because a receipt REFUSALS entry names the stop rule broken, or an accepted end, so the arm was unaccepted for another reason."""
    from r2p_harness import base
    if reasons is None:
        return "no arm receipt records its episode termination"
    if state != base.FLIGHT_COMPLETED_STATE:
        return f"its flight did not complete (status_state {state})"
    if not (math.isfinite(saved) and math.isfinite(expected) and saved < expected):
        return "it saved no fewer rows than its planned end"
    if not any(reason in BASE_END_REASONS for reason in reasons):
        if base.STOP_END_REASON in reasons:
            if stop is not True:
                return f"its episode ended at the coverage target ({base.STOP_END_REASON}) although the plan does not pin {base.STOP_DIMENSION_KEY} on ({STOP_COLUMN} {stop}), an end verify_arm refuses"
            broken = [refusal for refusal in refusals if refusal.startswith(f"{base.STOP_DIMENSION_KEY}:")]
            if broken:
                return f"its {base.STOP_END_REASON} end broke the stop rule verify_arm holds under {base.STOP_DIMENSION_KEY} ({'; '.join(broken)})"
            return f"its episode ended at the coverage target ({base.STOP_END_REASON}), an end verify_arm accepts under {base.STOP_DIMENSION_KEY}, so it was unaccepted for another reason its receipt names"
        return "no termination_reason of a base termination"
    return ""


def unaccepted_arms(root: Path, stop: bool | None) -> list[dict]:
    """We list every unaccepted paired-mode arm, each marked ended_early when the base ended its episode before the planned end (ended_early_cause): verify_arm accepts only an arm whose saved rows equal episodes x max_steps, or under stop_on_coverage_target the steps each episode flew to its mission_success end, so its pair is left out, never censored; the flight judged is the arm's live receipt under the attempt, or, when that records no episode termination (an abandoned re-flight), its newest earlier flight under retired_arms/ that does, with saved rows and state from that receipt; every other unaccepted arm carries its cause, a mission_success end judged against the attempt's STOP setting (stop_setting)."""
    from r2p_harness import arms
    manifest = list(csv.DictReader(open(root / EXPORTS_DIR / MANIFEST_FILE, newline="", encoding="utf-8")))
    roots, outside = local_arm_roots(root)
    for line in outside:
        print(f"intervals early ends notice: {line}; its receipt is not read", flush=True)
    found = []
    for row in manifest:
        if row["mode"] not in PAIRED_MODES or row["accepted"] in _TRUE:
            continue
        local, run_id = roots.get((row["pair_id"], row["arm"]), (None, None))
        flight, source = (None if local is None else _receipt_flight(local / arms.RECEIPT_NAME)), "live"
        if local is not None and (flight is None or flight["reasons"] is None):
            earlier = next((item for item in _retired_flights(root, run_id) if item["reasons"] is not None), None)
            flight, source = (earlier, "retired") if earlier is not None else (flight, source)
        if source == "retired":
            state, saved = flight["counts"].get("status_state"), _float(flight["counts"].get("saved_rows"))
        else:
            state, saved = row.get("status_state"), _float(row.get("saved_rows"))
        expected = _float(row.get("episodes")) * _float(row.get("max_steps"))
        reasons = None if flight is None else flight["reasons"]
        cause = ended_early_cause(state, saved, expected, reasons, stop, () if flight is None else flight["refusals"])
        found.append({"pair_id": row["pair_id"], "arm": row["arm"], "run_id": run_id, "ended_early": not cause, "cause": cause or None,
                      "flight": None if flight is None else source, "status_state": state, "saved_rows": int(saved) if math.isfinite(saved) else None,
                      "expected_rows": int(expected) if math.isfinite(expected) else None, "termination_reasons": reasons,
                      "receipt": None if flight is None else flight["path"].relative_to(Path(root).absolute()).as_posix(), "receipt_sha256": None if flight is None else flight["sha256"]})
    early = [arm for arm in found if arm["ended_early"]]
    print(f"intervals early ends attempt={root} unaccepted_paired_arms={len(found)} ended_early={len(early)} {[(arm['pair_id'], arm['arm'], arm['flight'], arm['termination_reasons']) for arm in early]} "
          f"other={[(arm['pair_id'], arm['arm'], arm['cause']) for arm in found if not arm['ended_early']]}", flush=True)
    return found


def _arm_text(arm: dict) -> str:
    """We name one unaccepted arm for the exclusion ledger: ended early by the base, or unaccepted for its cause, with its state, saved against expected rows, termination reasons and, for an earlier flight, its receipt."""
    reasons = "unread" if arm["termination_reasons"] is None else ", ".join(arm["termination_reasons"]) or "empty"
    facts = f"saved_rows {arm['saved_rows']} of {arm['expected_rows']}, termination_reason {reasons}"
    earlier = f" (earlier flight {arm['receipt']}; the last flight recorded no termination)" if arm["flight"] == "retired" else ""
    if arm["ended_early"]:
        return f"{arm['arm']} ended early by the base: {facts}{earlier}"
    return f"{arm['arm']} unaccepted, not ended early by the base, because {arm['cause']}: status_state {arm['status_state']}, {facts}{earlier}"


def time_refusal(row: dict) -> str:
    """We return why a mission arm's missing time_to_coverage_target_s cannot be read as the target never reached, because the base never sets the time for its inspection target or mode, or because its episode ended at mission_success, which only a target reached produces, or an empty string when it can."""
    from r2p_harness import base
    if row.get("termination_reason") == base.STOP_END_REASON and not math.isfinite(_float(row.get(CENSORED[0]))):
        return f"termination_reason {base.STOP_END_REASON!r} with no time: the base stops there only once the target is reached, so the record is inconsistent and never a target never reached"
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
    """We return a mission arm's planned end in seconds, MAX_STEPS control steps at the arm's own control step DURATION_S / STEPS (the base sums one constant dt_s per step); an accepted arm flew all its steps, so this is its own duration_s, except an arm stopped at its coverage target under stop_on_coverage_target, whose planned end lies past its own end and whose finite time is never censored; NaN when a value is unreadable or not positive."""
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


def censoring_record(missions: dict, ends: dict, rows: list[dict], refused: dict | None = None, early: list | None = None, other: list | None = None) -> dict:
    """We record for intervals.json, per censored metric, its row's censored counts and the early-ended counts per arm taken from EARLY itself, every paired mission arm with a missing value (planned end, steps, duration, termination reason, whether it was censored or why not, whether its pair entered an interval), every arm the base ended early and every OTHER unaccepted arm with its cause, whose pairs are left out."""
    keys, refused, early, other = sorted(missions), refused or {}, early or [], other or []
    record = {}
    for metric in CENSORED:
        row = next((item for item in rows if item["metric"] == metric and item["source"] == "episode_records"), {})
        # a pair enters an interval only when the row has one, two finite pairs at least
        has_interval = row.get("estimate") is not None
        entry = {"rule": "a missing value of an accepted arm whose time the base defines (inspection_target whole; under segment_total_nbv only with fresh_region_visit_v1) "
                         "is the target never reached and is censored at the arm's planned mission end; any other missing value stays missing and its pair is left out; "
                         "an arm the base ended before the planned end (completed, fewer saved rows than episodes x max_steps, a base termination_reason) is not accepted (verify_arm), "
                         "so its pair is left out and listed under ended_early, never censored; any other unaccepted arm is listed under unaccepted_other with its cause; "
                         "under stop_on_coverage_target an episode that ended mission_success flew to its own target step, is accepted with a finite time and is never censored, while one that never reached the target flew to the planned end",
                 "planned_end": "pair_manifest max_steps control steps at the arm's own control step, episode_records duration_s / steps",
                 "n_pairs": row.get("n_pairs"), "censored_a": row.get("censored_a"), "censored_b": row.get("censored_b"),
                 "ended_early_a": sum(1 for arm in early if arm["arm"] == ARM_A), "ended_early_b": sum(1 for arm in early if arm["arm"] == ARM_B),
                 "missing_arms": [], "ended_early": early, "unaccepted_other": other}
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
        reasons = sorted({reason for arm in early for reason in arm["termination_reasons"] if reason in BASE_END_REASONS})
        notes.append(f"{early_a} {ARM_A} and {early_b} {ARM_B} arms were ended by the base before the planned mission end (termination_reason {', '.join(reasons) or 'not recorded'}) "
                     f"and are not accepted, so their {len({arm['pair_id'] for arm in early})} pairs are left out (exclusions.csv), not censored, and the estimate omits those failures")
    return {**row, "note": "; ".join(part for part in (*notes, row.get("note")) if part)}


def gap_rows(missions: dict, conf: dict, ends: dict, refused: dict | None = None, early: list | None = None, columns=None, stopped: dict | None = None) -> list[dict]:
    """We build one interval row per episode metric of COLUMNS (the episode_records header, so a metric is absent only when the table lacks it, even when no pair is left): the path-traced minus rasterized gap for continuous metrics, a CENSORED metric's missing value taken as the arm's planned end from ENDS unless REFUSED and counted per arm with the EARLY-ended arms beside it, event counts and exact rate bounds for safety events; under the stop every secondary and safety row carries the stop note of the STOPPED counts (stop_counts)."""
    rows = []
    keys = sorted(missions)
    refused, early = refused or {}, early or []
    columns = set(columns) if columns is not None else set(missions[keys[0]][ARM_A]) if keys else set()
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
            rows.append(_stop_noted(_paired_row(row, a, b, conf, len(keys)), stopped, STOP_NOTE))
    for metric in (*EVENTS, *EVENT_FLAGS):
        if metric not in columns:
            rows.append({**common, "metric": metric, "family": "safety", "n_pairs": 0, "note": "column absent from episode_records"})
            continue
        counted = {}
        for arm in (ARM_A, ARM_B):
            cells = [missions[key][arm][metric] for key in keys]
            counted[arm] = sum(1 for cell in cells if (cell in _TRUE) or (_float(cell) > 0))
        n = len(keys)
        rows.append(_stop_noted({**common, "metric": metric, "family": "safety", "unit": "episodes with at least one event", "n_pairs": n,
                                 "events_a": counted[ARM_A], "events_b": counted[ARM_B], "method": "exact one-sided binomial upper bound per arm",
                                 "rate_upper_a": binomial_upper(counted[ARM_A], n, conf["level"]) if n else None,
                                 "rate_upper_b": binomial_upper(counted[ARM_B], n, conf["level"]) if n else None}, stopped, STOP_NOTE))
    return rows


def stop_counts(missions: dict, stop: bool | None) -> dict | None:
    """We count per arm the paired missions whose episode_records termination_reason is mission_success, the end of a mission stopped at its coverage target, with the missions counted over; None unless the attempt's STOP setting is on."""
    from r2p_harness import base
    if stop is not True:
        return None
    counts = {arm: sum(1 for arms in missions.values() if arms[arm].get("termination_reason") == base.STOP_END_REASON) for arm in (ARM_A, ARM_B)}
    print(f"intervals stopped missions {STOP_COLUMN}=True paired_missions={len(missions)} {ARM_A}={counts[ARM_A]} {ARM_B}={counts[ARM_B]}", flush=True)
    return {**counts, "missions": len(missions)}


def stop_note(stopped: dict | None, effect: str) -> str:
    """We word one row's stop note from the STOPPED counts: none when the stop is off, the stopped missions per arm, and EFFECT only when some mission stopped, since an accepted mission that did not stop flew the planned end, so with none stopped the row is the row of the stop off."""
    from r2p_harness import base
    if stopped is None:
        return ""
    head = f"under {STOP_COLUMN} {stopped[ARM_A]} {ARM_A} and {stopped[ARM_B]} {ARM_B} of {stopped['missions']} paired missions stopped at the coverage target ({base.STOP_END_REASON})"
    if not (stopped[ARM_A] or stopped[ARM_B]):
        return f"{head}, so every arm flew the planned end as without the stop"
    return f"{head}: {effect}"


def _stop_noted(row: dict, stopped: dict | None, effect: str) -> dict:
    """We add the stop note of the STOPPED counts with EFFECT to a row whose value depends on how long an arm flew, after any note the row already carries."""
    note = stop_note(stopped, effect)
    if not note:
        return row
    return {**row, "note": "; ".join(part for part in (row.get("note"), note) if part)}


def stop_setting(root: Path) -> bool | None:
    """We read the stop_on_coverage_target value the paired-mode pair_manifest rows record: True or False, or None when the column is absent or empty, as in an export of a plan built before the dimension, whose arms all flew their planned end; one plan pins one value, so rows that disagree are refused."""
    values = {(row.get(STOP_COLUMN) or "") for row in csv.DictReader(open(root / EXPORTS_DIR / MANIFEST_FILE, newline="", encoding="utf-8")) if row["mode"] in PAIRED_MODES}
    if len(values) > 1:
        raise ValueError(f"intervals: pair_manifest {STOP_COLUMN} cells detected {sorted(values)} across the paired arms of {root}, expected the one value the plan pins")
    value = values.pop() if values else ""
    setting = None if value == "" else value in _TRUE
    print(f"intervals stop setting attempt={root} {STOP_COLUMN}={setting} cell={value!r}", flush=True)
    return setting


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


def gate_rows(root: Path, missions: dict, conf: dict, stopped: dict | None = None) -> tuple[list[dict], dict, dict]:
    """We build, for a gated attempt, one paired interval row per gate metric over the accepted missions, the path-traced minus rasterized difference with the same bootstrap, exclusions and degeneracy flag as the episode metrics, each with the stop note of the STOPPED counts (stop_counts) that STOP_GATE_NOTES gives its metric, and return the ledger digests read and the gate knob values used; no rows for an ungated attempt."""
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
        rows.append(_stop_noted(_paired_row({**common, "metric": metric, "unit": "pair difference path_traced - rasterized"}, a, b, conf, len(keys)), stopped, STOP_GATE_NOTES[metric]))
    return rows, digests, gate_settings


def run(root: Path) -> Path:
    """We write intervals/intervals.csv, exclusions.csv and intervals.json for the attempt ROOT and return the folder."""
    conf = settings()
    print(f"intervals start attempt={root} resamples={conf['resamples']} level={conf['level']} seed={conf['seed']} perception_model={conf['perception_model']}", flush=True)
    missions, exclusions = mission_rows(root)
    stop = stop_setting(root)
    unaccepted = unaccepted_arms(root, stop)
    early = [arm for arm in unaccepted if arm["ended_early"]]
    # the exclusion ledger names, beside the acceptance flags, each unaccepted arm: ended early by the base, or unaccepted for its cause
    exclusions = [{**row, "reason": "; ".join([row["reason"], *(_arm_text(arm) for arm in unaccepted if arm["pair_id"] == row["pair_id"])])} for row in exclusions]
    ends = mission_ends(root, missions)
    refused = censor_refusals(missions)
    stopped = stop_counts(missions, stop)
    gated, ledgers, gate_settings = gate_rows(root, missions, conf, stopped)
    rows = gap_rows(missions, conf, ends, refused, early, episode_columns(root), stopped) + gated + perception_rows(root, conf)
    censoring = censoring_record(missions, ends, rows, refused, early, [arm for arm in unaccepted if not arm["ended_early"]])
    # beside perception/, outside the validated export, so the export manifest and its checks are unchanged
    folder = root / INTERVALS_DIR
    export.write_csv(folder / "intervals.csv", rows, INTERVAL_COLUMNS)
    export.write_csv(folder / "exclusions.csv", exclusions, EXCLUSION_COLUMNS)
    inputs = [root / EXPORTS_DIR / EPISODES_FILE, root / EXPORTS_DIR / MANIFEST_FILE]
    inputs += [p for p in [root / PERCEPTION_DIR / conf["perception_model"] / "tables" / MISSIONS_FILE] if p.is_file()]
    if gated:
        # the plan names the pairs and arms whose ledgers are read, and step_records gives the phase of each capture
        inputs += [root / EXPORTS_DIR / STEP_RECORDS_FILE, root / PLAN_FILE]
    elif any(arm["receipt"] for arm in unaccepted):
        # the plan named the arm roots whose receipts gave the unaccepted arms' termination reasons; each receipt's digest is in its censoring entry
        inputs += [root / PLAN_FILE]
    sidecar = {"attempt": root.as_posix(), "settings": {**conf, STOP_COLUMN: stop}, "paired_missions": len(missions), "exclusions": len(exclusions), "rows": len(rows),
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
