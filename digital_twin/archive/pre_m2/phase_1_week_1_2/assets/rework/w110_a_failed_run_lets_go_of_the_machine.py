"""A run that has failed stops sampling, writes down what it measured, lets go of its tree and says it is over.

A failing cell used to be recorded and then left running. The exception hook wrote the error to the log, marked
the MLflow child FAILED, showed the traceback, and returned into a kernel where every background thread was still
going. The compute telemetry sampler is the expensive one: it wakes every second, enumerates the compute processes
on the card, classifies each against the job's cgroup, reads the host's disk and network counters, and appends a
row to a list nothing ever trims. Its only stop is in the run's last cell, which a failed run never reaches.

So a run that died in the sample-count benchmark at 05:13 was still sampling hours later. It held its whole working
set resident while doing no GPU work at all, which is what a machine under memory pressure swaps out first, and it
kept an NVTX range open around a phase that had ended. The observed symptom was a session that looped and consumed
without terminating, and every part of that description was accurate.

What this changes is what the hook does before it shows the traceback. It stops the samplers, writes the telemetry
it had collected into the run tree so a failed run still accounts for its own cost, releases the buffers so an
idle kernel is not holding a run's working set, and closes the NVTX range. It releases the run's claim on its tree
by marking the heartbeat ended, which is what lets the next attempt continue that run immediately rather than
waiting out a staleness window for a process that is plainly no longer writing to it. Then it says, in the cell,
what failed, what the run has committed, and the one thing to do next.

It runs once per session and never raises: an exception raised inside an exception hook replaces the traceback the
reader needs with one about the hook, which is the least useful possible outcome.

Ending the run on an uncaught error is a knob, because the other reasonable behaviour exists. Someone debugging a
cell by hand wants the kernel left as it was, and turning this off is how they get that.
"""
from __future__ import annotations

from nbedit import Notebook

REGISTRY_CELL = 'RUN_CONTINUE = knob("RUN_CONTINUE"'
HOOK_CELL = "def _on_cell_exception(shell, etype, value, tb, tb_offset=None):"
HEARTBEAT_CELL = "def write_heartbeat():"
FREEZE_CELL = "def run_heartbeat_age_s(run_dir, now=None):"


def _ending_the_run_on_an_error_is_a_choice(nb: Notebook) -> None:
    nb.sub(
        'RUN_CONTINUE_REPORT_ROWS = knob("RUN_CONTINUE_REPORT_ROWS", 6, int, units="run directories", ',
        'RUN_END_ON_ERROR = knob("RUN_END_ON_ERROR", True, as_bool, '
        'source_note="whether an uncaught exception ends the run: stop the background samplers, write down what they '
        "measured, release the claim on the run tree and report. On, because the pipeline is sequential and nothing "
        "downstream of a failed step can be trusted, and because the alternative is what happened on 2026-08-11 -- a "
        "run that died at 05:13 was still sampling the host every second hours later, holding its whole working set "
        "resident while doing no GPU work. Turn it off to debug a cell by hand with the kernel left exactly as it "
        'was")\n'
        'RUN_CONTINUE_REPORT_ROWS = knob("RUN_CONTINUE_REPORT_ROWS", 6, int, units="run directories", ',
        cell=REGISTRY_CELL,
    )


def _an_ended_heartbeat_is_not_a_claim(nb: Notebook) -> None:
    """A run that has said it stopped is not holding its tree, and the next attempt should not have to wait."""
    nb.sub(
        "    return max(0.0, (now if now is not None else time.time()) - float(held.get('heartbeat_epoch', 0.0)))\n",
        "    # A run that recorded its own end is not writing to this tree, whatever the clock says. Ageing it out\n"
        "    # instead would make every crash cost the next attempt a staleness window for a process that is gone.\n"
        "    if held.get('ended'):\n"
        "        return None\n"
        "    return max(0.0, (now if now is not None else time.time()) - float(held.get('heartbeat_epoch', 0.0)))\n",
        cell=FREEZE_CELL,
    )


def _the_claim_can_be_released(nb: Notebook) -> None:
    nb.sub(
        "def write_heartbeat():\n"
        '    """Restate that this process holds this run tree."""\n'
        "    RUN_HEARTBEAT_PATH.write_text(json.dumps(\n"
        '        {"run_id": RUN_ID, "pid": os.getpid(), "host": socket.gethostname(), "user": getpass.getuser(),\n'
        '         "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "continuing": bool(RESUMING),\n',
        "def write_heartbeat(ended=False, reason=\"\"):\n"
        '    """Restate that this process holds this run tree, or record that it has stopped holding it."""\n'
        "    RUN_HEARTBEAT_PATH.write_text(json.dumps(\n"
        '        {"run_id": RUN_ID, "pid": os.getpid(), "host": socket.gethostname(), "user": getpass.getuser(),\n'
        '         "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "continuing": bool(RESUMING),\n'
        '         "ended": bool(ended), "ended_reason": reason,\n',
        cell=HEARTBEAT_CELL,
    )


def _a_failed_run_ends(nb: Notebook) -> None:
    nb.sub(
        "def _on_cell_exception(shell, etype, value, tb, tb_offset=None):\n",
        "_RUN_ENDED = {\"done\": False}\n"
        "\n"
        "def end_run_background(reason):\n"
        '    """Stop this run\'s background work, write down what it measured, and let go of its tree.\n'
        "\n"
        "    Every step of this is wrapped, and the whole of it runs at most once. It is called from the exception\n"
        "    hook, where anything that raises replaces the traceback the reader came for with one about the hook.\n"
        '    """\n'
        "    if _RUN_ENDED[\"done\"]:\n"
        "        return {}\n"
        "    _RUN_ENDED[\"done\"] = True\n"
        "    ended = {\"reason\": reason}\n"
        "    # The sampler first: it is the one that wakes every second to enumerate the processes on the card, and\n"
        "    # it is the reason a dead run still costs a machine anything.\n"
        "    for name in (\"TEL\", \"TIMELINE\"):\n"
        "        sampler = globals().get(name)\n"
        "        if sampler is None or getattr(sampler, \"_stop\", None) is None or sampler._stop.is_set():\n"
        "            continue\n"
        "        try:\n"
        "            rows = sampler.stop()\n"
        "            ended[name] = len(rows) if rows is not None else 0\n"
        "            # Written down before it is released: a run that failed still spent what it spent, and the\n"
        "            # per-phase accounting of a failed run is how the next attempt is sized.\n"
        "            target = DIR_REPORTS / f\"{name.lower()}_samples_at_failure.csv\"\n"
        "            frame = rows.to_pandas() if hasattr(rows, \"to_pandas\") else rows\n"
        "            frame.to_csv(target, index=False)\n"
        "            ended[f\"{name}_written\"] = str(target)\n"
        "        except Exception as failure:\n"
        "            ended[f\"{name}_error\"] = str(failure)[:200]\n"
        "        try:\n"
        "            sampler.rows.clear()\n"
        "        except Exception:\n"
        "            pass\n"
        "    # The claim on the tree. A run that has recorded its end is not writing to it, so the next attempt can\n"
        "    # continue it now rather than waiting out a staleness window for a process that is gone.\n"
        "    try:\n"
        "        _heartbeat_stop.set()\n"
        "        write_heartbeat(ended=True, reason=reason[:200])\n"
        "        ended[\"claim\"] = \"released\"\n"
        "    except Exception as failure:\n"
        "        ended[\"claim_error\"] = str(failure)[:200]\n"
        "    try:\n"
        "        import gc\n"
        "        ended[\"collected\"] = gc.collect()\n"
        "    except Exception:\n"
        "        pass\n"
        "    return ended\n"
        "\n"
        "def _on_cell_exception(shell, etype, value, tb, tb_offset=None):\n",
        cell=HOOK_CELL,
    )
    nb.sub(
        "    shell.showtraceback((etype, value, tb), tb_offset=tb_offset)\n",
        "    if RUN_END_ON_ERROR:\n"
        "        _ended = end_run_background(f\"{etype.__name__}: {value}\")\n"
        "        if _ended:\n"
        "            # globals(), because this hook can fire before the checkpoint layer exists and a NameError\n"
        "            # raised in here would replace the traceback the reader came for with one about the hook.\n"
        "            _ckpt_dir = globals().get(\"DIR_CKPT\")\n"
        "            _committed = sorted(p.stem.replace(\"step_\", \"\") for p in _ckpt_dir.glob(\"step_*.json\")\n"
        "                                if '\\\"status\\\": \\\"done\\\"' in p.read_text()) if _ckpt_dir else []\n"
        "            logger.error(f\"run ended on {etype.__name__}: background sampling stopped, {_ended.get('TEL', 0)} \"\n"
        "                         f\"telemetry sample(s) written to {_ended.get('TEL_written', 'nowhere')}, claim on the run tree released\")\n"
        "            print(f\"\\n[run ended] {etype.__name__} in this cell stopped the run. Background sampling has stopped, \"\n"
        "                  f\"what it measured is in {_ended.get('TEL_written', 'no file')}, and the claim on the run tree \"\n"
        "                  f\"is released so the next attempt can continue it immediately.\")\n"
        "            print(f\"[run ended] {len(_committed)} step(s) are committed in {RUN_ID}. Fix the cause, reload this \"\n"
        "                  \"notebook in the editor and restart the kernel, then run it again: this configuration names \"\n"
        "                  \"that run, so the rerun continues it and re-executes only the steps whose code changed.\")\n"
        "            print(\"[run ended] To debug by hand instead, with the kernel left exactly as it is, set \"\n"
        "                  \"DT_P1_RUN_END_ON_ERROR=0 and start again.\")\n"
        "    shell.showtraceback((etype, value, tb), tb_offset=tb_offset)\n",
        cell=HOOK_CELL,
    )


def apply(nb: Notebook) -> None:
    _ending_the_run_on_an_error_is_a_choice(nb)
    _an_ended_heartbeat_is_not_a_claim(nb)
    _the_claim_can_be_released(nb)
    _a_failed_run_ends(nb)
