"""Run a full R2P evaluation as a campaign of harness attempts, one per matrix cell, resumable and isolated (J.2).

A campaign root holds `campaign.json` (the frozen cell list) and `cells/<cell_id>/` with that cell's attempt roots and
`state.json`. Each cell is one ordinary R2P harness attempt: `cli plan` with the cell's knobs, then
`autonomous/sbatch/r2p_pairs.sbatch` inside the running allocation (both render arms; accepted arms are skipped on a
rerun), then `cli receipt`. A restart skips finished cells and resumes an interrupted one from its accepted arms;
a failing cell gets a fresh attempt in the same job while tries remain and is marked failed after `max_tries`, never
silently dropped. Every attempt is written under its own cell directory, so a failure cannot touch a completed cell.

The receipt judges the Slurm job the attempt last ran in, and every cell of one campaign job shares that job, so the
job must end COMPLETED for its cells' receipts to pass: `run_cells` stops starting new cells when the job's end time
is closer than one cell's budget, and the launcher exits 0 whatever the cells did (failures live in the state files).
`finalize` records a verdict only from a receipt that ran (exit 0 or 1); a refused receipt (accounting not final yet)
leaves the cell `ran` for a later `finalize`, and a receipt that failed only on the job's accounting sends the cell
back for a fresh attempt instead of calling the flight bad; such re-flies (time limit, preemption with requeue, a
non-COMPLETED job) are counted against `max_accounting_retries`, not against the flight's `max_tries`.

A campaign made from a sweep plan (`cells_from_plan`, I.2 -> J.2) carries an `evaluation` block: the R2P episode bar,
the project seed and the training seeds. After each cell's `cli plan` the campaign reads the harness's own plan and
refuses the cell for good if it plans fewer episodes than the bar, under another project seed, or with an episode
seed that is also a training seed. The harness derives every seed from the project seed (G3-08), so the bar is
checked on the seeds that will fly. Standard library only; the command runner is injected, so the bookkeeping is
testable without a GPU.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
from typing import Callable

CAMPAIGN_SCHEMA = "g3-r2p-campaign-v1"
CELL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# Cell states: pending -> planned -> ran (every arm accepted in the job) -> validated (receipt pass after the job).
# failed: max_tries attempts did not get every arm accepted, or the receipt failed.
FINISHED = ("ran", "validated")
# r2p_harness.cli exit codes the receipt returns (kept in step by hand; the harness is not imported here).
RECEIPT_OK, RECEIPT_VALIDATION_FAILED, RECEIPT_REFUSED = 0, 1, 3
ACCOUNTING_CHECKS = ("clean_headless_export",)   # validation checks about the Slurm job, not about the flight
DEFAULT_CELL_BUDGET_S = 1800.0                  # floor for the end-time guard until a cell has been timed
DEFAULT_ACCOUNTING_RETRIES = 3                  # re-flies after a job that did not end COMPLETED, per cell
RENDER_DIMENSION = "render"                     # the sweep plan's paired-arm dimension; one harness attempt flies both

Runner = Callable[[list, dict, Path], tuple]   # (argv, extra environment, log path) -> (exit code, combined output)


# ========================================================================================================
# CAMPAIGN DEFINITION
# ========================================================================================================
def validate_config(config: dict) -> list[str]:
    """Return problems with a campaign config; empty means it can be initialised."""
    problems = []
    cells = config.get("cells")
    if not isinstance(cells, list) or not cells:
        return ["cells must be a non-empty list"]
    ids = [c.get("id") for c in cells if isinstance(c, dict)]
    if len(ids) != len(cells) or any(not isinstance(i, str) or not CELL_ID.match(i) for i in ids):
        problems.append("every cell needs an id of letters, digits, '.', '_' or '-' (at most 64)")
    if len(set(ids)) != len(ids):
        problems.append("cell ids must be unique")
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        if type(cell.get("pairs")) is not int or cell["pairs"] < 1:
            problems.append(f"cell {cell.get('id')}: pairs must be a positive integer")
        if not isinstance(cell.get("policy"), str) or not cell["policy"]:
            problems.append(f"cell {cell.get('id')}: policy is required")
        knobs = cell.get("knobs", {})
        if not isinstance(knobs, dict) or any(not str(k).startswith(("R2P_", "JWST_")) for k in knobs):
            problems.append(f"cell {cell.get('id')}: knobs must be an object of R2P_*/JWST_* settings")
        if "R2P_RUN_ROOT" in knobs:
            problems.append(f"cell {cell.get('id')}: R2P_RUN_ROOT is set by the campaign (per-cell isolation)")
    if type(config.get("max_tries", 2)) is not int or config.get("max_tries", 2) < 1:
        problems.append("max_tries must be a positive integer")
    retries = config.get("max_accounting_retries", DEFAULT_ACCOUNTING_RETRIES)
    if type(retries) is not int or retries < 0:
        problems.append("max_accounting_retries must be a non-negative integer")
    evaluation = config.get("evaluation")
    if evaluation is not None:
        if not isinstance(evaluation, dict):
            problems.append("evaluation must be an object")
        else:
            if type(evaluation.get("min_episodes")) is not int or evaluation["min_episodes"] < 1:
                problems.append("evaluation.min_episodes must be a positive integer")
            if type(evaluation.get("project_seed")) is not int:
                problems.append("evaluation.project_seed must be an integer")
            seeds = evaluation.get("training_seeds", [])
            if not isinstance(seeds, list) or any(type(s) is not int for s in seeds):
                problems.append("evaluation.training_seeds must be a list of integers")
    return problems


def cells_from_plan(plan: dict, *, level_knobs: dict | None = None, episodes_per_pair: int = 1,
                    default_policy: str = "scripted", max_tries: int = 2, name: str | None = None) -> dict:
    """Turn an I.2 sweep plan (plan.json) into a campaign config: one cell per combination of the non-render levels.

    The harness flies both render arms of a pair, so the render dimension collapses. Each cell flies the plan's
    episodes per cell as pairs x R2P_EPISODES, at the plan's step budget, under the plan's project seed. A dimension
    other than render and policy needs `level_knobs[dimension][level]` (a dict of R2P_*/JWST_* knobs); a level without
    one is refused rather than flown as something else.
    """
    level_knobs = level_knobs or plan.get("level_knobs") or {}
    episodes = int(plan["episodes_per_cell"])
    if type(episodes_per_pair) is not int or episodes_per_pair < 1 or episodes % episodes_per_pair:
        raise ValueError(f"episodes_per_pair {episodes_per_pair} must divide the plan's {episodes} episodes per cell")
    if type(plan.get("project_seed")) is not int:
        raise ValueError("the sweep plan records no project_seed; re-plan with a config that names it")
    dimensions = {k: v for k, v in plan["dimensions"].items() if k != RENDER_DIMENSION}
    for dimension, levels in dimensions.items():
        if dimension == "policy":
            continue
        missing = [str(level) for level in levels if str(level) not in (level_knobs.get(dimension) or {})]
        if missing:
            raise ValueError(f"dimension {dimension}: no knobs for levels {missing} (level_knobs.{dimension}.<level>)")
    names = list(dimensions)
    cells = []
    combinations = [dict(zip(names, combo)) for combo in _product([dimensions[n] for n in names])] or [{}]
    for combo in combinations:
        knobs = {"R2P_EPISODES": episodes_per_pair, "R2P_MAX_STEPS": int(plan["max_steps"]),
                 "JWST_PROJECT_SEED": plan["project_seed"]}
        for dimension, level in combo.items():
            if dimension != "policy":
                knobs.update(level_knobs[dimension][str(level)])
        cell_id = "-".join(f"{k}.{v}" for k, v in combo.items()) or "all"
        cells.append({"id": re.sub(r"[^A-Za-z0-9_.-]", "_", cell_id)[:64], "pairs": episodes // episodes_per_pair,
                      "policy": str(combo.get("policy", default_policy)), "knobs": knobs})
    return {"name": name or plan.get("name", ""), "max_tries": max_tries, "cells": cells,
            "evaluation": {"min_episodes": int(plan.get("episodes_bar", episodes)), "project_seed": plan["project_seed"],
                           "training_seeds": [int(s) for s in plan.get("training_seeds", [])],
                           "sweep_plan": plan.get("name", "")}}


def _product(lists):
    if not lists:
        return []
    out = [[]]
    for levels in lists:
        out = [prefix + [level] for prefix in out for level in levels]
    return out


def check_planned_seeds(attempt: Path, evaluation: dict) -> list[str]:
    """Return R2P-bar problems with the seeds a harness attempt will fly; empty means the plan meets the bar."""
    plan = json.loads((Path(attempt) / "plan.json").read_text(encoding="utf-8"))
    episodes = int(plan.get("settings", {}).get("episodes", 1))
    seeds = [int(pair["launcher_seed"]) + e for pair in plan.get("pairs", []) for e in range(episodes)]
    problems = []
    if len(seeds) < evaluation["min_episodes"]:
        problems.append(f"{len(seeds)} episodes planned, below the R2P bar of {evaluation['min_episodes']}")
    if plan.get("project_seed") != evaluation["project_seed"]:
        problems.append(f"project seed {plan.get('project_seed')} is not the sweep plan's {evaluation['project_seed']}")
    overlap = sorted(set(seeds) & set(evaluation.get("training_seeds", [])))
    if overlap:
        problems.append(f"episode seeds overlap training seeds: {overlap[:10]}")
    if len(set(seeds)) != len(seeds):
        problems.append("the planned episode seeds repeat")
    return problems


def init_campaign(root: Path, config: dict) -> dict:
    """Write campaign.json and one pending state per cell; refuse to change an existing campaign."""
    problems = validate_config(config)
    if problems:
        raise ValueError("; ".join(problems))
    root = Path(root)
    record = {"schema": CAMPAIGN_SCHEMA, "name": config.get("name", ""), "max_tries": config.get("max_tries", 2),
              "cells": [{"id": c["id"], "pairs": c["pairs"], "policy": c["policy"],
                         "knobs": {str(k): str(v) for k, v in c.get("knobs", {}).items()}} for c in config["cells"]]}
    if "max_accounting_retries" in config:
        record["max_accounting_retries"] = config["max_accounting_retries"]
    if config.get("evaluation") is not None:
        record["evaluation"] = config["evaluation"]
    path = root / "campaign.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError(f"{root} already holds a different campaign; choose a new root (amend by a new campaign)")
        return record
    for cell in record["cells"]:
        (root / "cells" / cell["id"]).mkdir(parents=True, exist_ok=True)
        _write_state(root, cell["id"], {"state": "pending", "attempts": []})
    _atomic(path, record)
    return record


def load(root: Path) -> dict:
    record = json.loads((Path(root) / "campaign.json").read_text(encoding="utf-8"))
    if record.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError(f"{root} is not an R2P campaign root")
    return record


def cell_state(root: Path, cell_id: str) -> dict:
    return json.loads((Path(root) / "cells" / cell_id / "state.json").read_text(encoding="utf-8"))


def _write_state(root: Path, cell_id: str, state: dict) -> None:
    _atomic(Path(root) / "cells" / cell_id / "state.json", {**state, "updated_unix": time.time()})


def _atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


# ========================================================================================================
# RUN: CELLS INSIDE ONE ALLOCATION; FINALIZE: RECEIPTS AFTER THE JOB
# ========================================================================================================
def _cell_env(root: Path, cell: dict) -> dict:
    return {**cell["knobs"], "R2P_RUN_ROOT": str(Path(root) / "cells" / cell["id"]),
            "R2P_CONTROLLER": cell["knobs"].get("R2P_CONTROLLER", cell["policy"])}


def _arms_accepted(attempt: Path) -> tuple[bool, str]:
    """Read every arm receipt of an attempt; all accepted means the cell's flying is done."""
    receipts = sorted(Path(attempt).glob("pairs/*/*/arm_receipt.json"))
    plan = json.loads((Path(attempt) / "plan.json").read_text(encoding="utf-8"))
    expected = sum(len(p.get("arms", [])) for p in plan.get("pairs", []))
    accepted = [r for r in receipts if json.loads(r.read_text(encoding="utf-8")).get("accepted") is True]
    return (expected > 0 and len(accepted) == expected), f"{len(accepted)}/{expected} arms accepted"


def cell_budget_s(root: Path, explicit: float | None = None) -> float:
    """Seconds to reserve before starting a cell: explicit, else 1.5 x the longest timed cell, at least the floor."""
    if explicit:
        return float(explicit)
    longest = 0.0
    for cell in load(root)["cells"]:
        longest = max(longest, float(cell_state(root, cell["id"]).get("duration_s") or 0.0))
    return max(DEFAULT_CELL_BUDGET_S, 1.5 * longest)


def run_cells(root: Path, runner: Runner, harness_src: Path, *, python: str, should_stop=lambda: False,
              log=print, deadline_unix: float | None = None, budget_s: float | None = None) -> dict:
    """Plan and fly every unfinished cell, retrying failed ones while tries remain; return counts.

    Safe to call again after any interruption. With ``deadline_unix`` (the job's end time) no cell starts when less
    than one cell's budget remains, so the job ends COMPLETED on its own and its cells' receipts stay valid.
    """
    record = load(root)
    harness_src = Path(harness_src)
    script = harness_src.parent / "sbatch" / "r2p_pairs.sbatch"
    while True:
        progressed = False
        for cell in record["cells"]:
            if _run_one_cell(root, record, cell, runner, script, python=python, should_stop=should_stop, log=log,
                             deadline_unix=deadline_unix, budget_s=budget_s):
                progressed = True
            if should_stop() or _out_of_time(root, deadline_unix, budget_s):
                break
        pending = any(cell_state(root, c["id"])["state"] in ("pending", "planned") for c in record["cells"])
        if not progressed or not pending or should_stop() or _out_of_time(root, deadline_unix, budget_s):
            break
    return summary(root)


def _out_of_time(root: Path, deadline_unix: float | None, budget_s: float | None) -> bool:
    return bool(deadline_unix) and time.time() + cell_budget_s(root, budget_s) > float(deadline_unix)


def _run_one_cell(root, record, cell, runner, script, *, python, should_stop, log, deadline_unix, budget_s) -> bool:
    """Plan (if needed) and fly one cell; return True when its state changed."""
    state = cell_state(root, cell["id"])
    if state["state"] in FINISHED or state["state"] == "failed":
        return False
    if should_stop():
        log("stop requested; remaining cells resume on the next job")
        return False
    if _out_of_time(root, deadline_unix, budget_s):
        log(f"cell {cell['id']}: not started, less than one cell's budget ({cell_budget_s(root, budget_s):.0f} s) "
            "remains before the job's end time; the next job resumes it")
        return False
    env, cell_dir = _cell_env(root, cell), Path(root) / "cells" / cell["id"]
    if state["state"] == "pending":
        code, output = runner([python, "-m", "r2p_harness.cli", "plan", "--scenario", cell["id"],
                               "--pairs", str(cell["pairs"]), "--policy", cell["policy"]], env, cell_dir / "plan.log")
        found = re.findall(r"^ATTEMPT_ROOT=(\S+)$", output, flags=re.M)
        if code != 0 or not found:
            state = _try_failed(record, state, f"plan exit {code}")
            _write_state(root, cell["id"], state)
            log(f"cell {cell['id']}: plan failed ({state['state']})")
            return True
        state = {**state, "state": "planned", "attempt": found[-1], "attempts": state["attempts"] + [found[-1]]}
        problems = check_planned_seeds(Path(found[-1]), record["evaluation"]) if record.get("evaluation") else []
        if problems:
            # A configuration problem, not a flaky flight: another try would plan the same seeds.
            state = {**state, "state": "failed", "last_error": "plan breaks the R2P bar: " + "; ".join(problems)}
            _write_state(root, cell["id"], state)
            log(f"cell {cell['id']}: refused before flying: {state['last_error']}")
            return True
        _write_state(root, cell["id"], state)
    log(f"cell {cell['id']}: flying {state['attempt']}")
    started = time.time()
    code, _ = runner(["bash", str(script), state["attempt"]], env, cell_dir / "run.log")
    duration = time.time() - started
    done, detail = _arms_accepted(Path(state["attempt"]))
    if done:
        state = {**state, "state": "ran", "detail": detail}
    elif should_stop():
        state = {**state, "detail": f"interrupted: {detail}"}          # resume the same attempt next job
    else:
        state = _try_failed(record, {**state, "detail": detail}, f"run exit {code}: {detail}")
    state["duration_s"] = max(float(state.get("duration_s") or 0.0), duration)
    _write_state(root, cell["id"], state)
    log(f"cell {cell['id']}: {state['state']} ({state.get('detail', '')})")
    return True


def _try_failed(record: dict, state: dict, reason: str) -> dict:
    """Count a failed try; a new plan (fresh attempt) follows unless max_tries is used up."""
    tries = state.get("tries", 0) + 1
    final = tries >= record["max_tries"]
    return {**state, "tries": tries, "state": "failed" if final else "pending", "last_error": reason}


def finalize(root: Path, runner: Runner, *, python: str, log=print) -> dict:
    """After the job: run `cli receipt` on every ran cell and record a verdict only from a receipt that ran.

    Exit 0 validates the cell; exit 1 fails it, unless the only failed checks concern the Slurm job's accounting
    (the job did not end COMPLETED), in which case the flight itself is not in question and the cell goes back
    for a fresh attempt; a refusal (exit 3: accounting not final, no rows) leaves the cell `ran` to be finalized later.
    """
    record = load(root)
    for cell in record["cells"]:
        state = cell_state(root, cell["id"])
        if state["state"] != "ran":
            continue
        attempt = Path(state["attempt"])
        code, _ = runner([python, "-m", "r2p_harness.cli", "receipt", "--attempt", str(attempt)],
                         _cell_env(root, cell), Path(root) / "cells" / cell["id"] / "receipt.log")
        if code not in (RECEIPT_OK, RECEIPT_VALIDATION_FAILED):
            state = {**state, "receipt_exit": code, "detail": "receipt deferred: it refused (accounting not final or "
                                                               "unavailable); run finalize again later"}
            _write_state(root, cell["id"], state)
            log(f"cell {cell['id']}: receipt deferred (exit {code}); still ran")
            continue
        report_path = attempt / "exports" / "validation_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        overall = report.get("overall", "missing")
        failed_checks = [c.get("name", "?") for c in report.get("checks", []) if c.get("status") == "fail"]
        if code == RECEIPT_OK and overall == "pass":
            state = {**state, "state": "validated", "validation": overall, "receipt_exit": code}
        elif failed_checks and all(name in ACCOUNTING_CHECKS for name in failed_checks):
            # The job ended other than COMPLETED (time limit, preemption with requeue, a non-zero exit); the arms are
            # not in question, so the re-fly is counted apart from the flight's tries, up to its own cap.
            retries = state.get("accounting_retries", 0) + 1
            cap = record.get("max_accounting_retries", DEFAULT_ACCOUNTING_RETRIES)
            reason = f"accounting: the job did not end COMPLETED ({', '.join(failed_checks)})"
            state = {**state, "validation": overall, "receipt_exit": code, "accounting_retries": retries,
                     "state": "pending" if retries <= cap else "failed",
                     "last_error": f"{reason}; re-fly {retries} of {cap}" if retries <= cap
                     else f"{reason}; {cap} accounting re-flies used"}
        else:
            state = {**state, "state": "failed", "validation": overall, "receipt_exit": code,
                     "last_error": "validation failed: " + (", ".join(failed_checks) or overall)}
        _write_state(root, cell["id"], state)
        log(f"cell {cell['id']}: validation {overall} -> {state['state']}")
    return summary(root)


def summary(root: Path) -> dict:
    """Count cells per state and list any failed cell with its reason (no silent gaps)."""
    record = load(root)
    counts, failed = {}, {}
    for cell in record["cells"]:
        state = cell_state(root, cell["id"])
        counts[state["state"]] = counts.get(state["state"], 0) + 1
        if state["state"] == "failed":
            failed[cell["id"]] = state.get("last_error") or state.get("validation") or state.get("detail", "")
    return {"cells": len(record["cells"]), "counts": counts, "failed": failed}
