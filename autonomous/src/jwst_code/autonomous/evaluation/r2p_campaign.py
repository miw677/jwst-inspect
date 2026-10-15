"""Run a full R2P evaluation as a campaign of harness attempts, one per matrix cell, resumable and isolated (J.2).

A campaign root holds `campaign.json` (the frozen cell list) and `cells/<cell_id>/` with that cell's attempt roots and
`state.json`. Each cell is one ordinary R2P harness attempt: `cli plan` with the cell's knobs, then
`autonomous/sbatch/r2p_pairs.sbatch` inside the running allocation (both render arms; accepted arms are skipped on a
rerun), then `cli receipt`. A restart skips finished cells and resumes an interrupted one from its accepted arms;
a cell that keeps failing is marked failed after `max_tries`, never silently dropped. Every attempt is written under
its own cell directory, so a failure cannot touch a completed cell. Standard library only; the command runner is
injected, so the bookkeeping is testable without a GPU.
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


def run_cells(root: Path, runner: Runner, harness_src: Path, *, python: str, should_stop=lambda: False,
              log=print) -> dict:
    """Plan and fly every unfinished cell in order; return counts. Safe to call again after any interruption."""
    record = load(root)
    harness_src = Path(harness_src)
    script = harness_src.parent / "sbatch" / "r2p_pairs.sbatch"
    for cell in record["cells"]:
        state = cell_state(root, cell["id"])
        if state["state"] in FINISHED or state["state"] == "failed":
            continue
        if should_stop():
            log("stop requested; remaining cells resume on the next job")
            break
        env, cell_dir = _cell_env(root, cell), Path(root) / "cells" / cell["id"]
        if state["state"] == "pending":
            code, output = runner([python, "-m", "r2p_harness.cli", "plan", "--scenario", cell["id"],
                                   "--pairs", str(cell["pairs"]), "--policy", cell["policy"]], env, cell_dir / "plan.log")
            found = re.findall(r"^ATTEMPT_ROOT=(\S+)$", output, flags=re.M)
            if code != 0 or not found:
                state = _try_failed(record, state, f"plan exit {code}")
                _write_state(root, cell["id"], state)
                log(f"cell {cell['id']}: plan failed ({state['state']})")
                continue
            state = {**state, "state": "planned", "attempt": found[-1],
                     "attempts": state["attempts"] + [found[-1]]}
            _write_state(root, cell["id"], state)
        log(f"cell {cell['id']}: flying {state['attempt']}")
        code, _ = runner(["bash", str(script), state["attempt"]], env, cell_dir / "run.log")
        done, detail = _arms_accepted(Path(state["attempt"]))
        if done:
            state = {**state, "state": "ran", "detail": detail}
        elif should_stop():
            state = {**state, "detail": f"interrupted: {detail}"}          # resume the same attempt next job
        else:
            state = _try_failed(record, {**state, "detail": detail}, f"run exit {code}: {detail}")
        _write_state(root, cell["id"], state)
        log(f"cell {cell['id']}: {state['state']} ({state.get('detail', '')})")
    return summary(root)


def _try_failed(record: dict, state: dict, reason: str) -> dict:
    """Count a failed try; a new plan (fresh attempt) follows unless max_tries is used up."""
    tries = state.get("tries", 0) + 1
    final = tries >= record["max_tries"]
    return {**state, "tries": tries, "state": "failed" if final else "pending", "last_error": reason}


def finalize(root: Path, runner: Runner, *, python: str, log=print) -> dict:
    """After the job: run `cli receipt` on every ran cell and record validated or failed from validation_report."""
    record = load(root)
    for cell in record["cells"]:
        state = cell_state(root, cell["id"])
        if state["state"] != "ran":
            continue
        attempt = Path(state["attempt"])
        code, _ = runner([python, "-m", "r2p_harness.cli", "receipt", "--attempt", str(attempt)],
                         _cell_env(root, cell), Path(root) / "cells" / cell["id"] / "receipt.log")
        report = attempt / "exports" / "validation_report.json"
        overall = json.loads(report.read_text(encoding="utf-8")).get("overall") if report.exists() else "missing"
        state = {**state, "state": "validated" if overall == "pass" else "failed",
                 "validation": overall, "receipt_exit": code}
        _write_state(root, cell["id"], state)
        log(f"cell {cell['id']}: validation {overall}")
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
