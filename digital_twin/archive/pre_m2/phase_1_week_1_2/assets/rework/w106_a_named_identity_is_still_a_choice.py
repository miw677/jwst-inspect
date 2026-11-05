"""A run id given in the environment is an identity chosen deliberately, so the continuation decision uses it.

w103 made the frozen configuration decide which run a rerun is, which is right for the way this notebook is
actually worked on. It also made the decision unconditional, and that took something away: a caller who names
DT_P1_RUN_ID was naming the identity on purpose, and the freeze was replacing it with a timestamp of its own.

That matters most where it is least visible. run_full.sbatch generates the run id before the notebook starts,
because three things need it earlier than the notebook can decide anything: the banner it prints at submission,
the log file it writes into, and the terminal accounting job it launches beside itself, whose whole purpose is to
record that this run's parent job exited cleanly. A notebook that quietly chose a different id would leave the
accounting record describing a run that does not exist and the gate refusing a bundle for a run nobody can find.

So a named identity is honoured as the identity a new run takes. It is still only the *new* branch: naming a run
id says what to call this run, not that it must be a fresh one, and if a run of that name is already on disk with
this configuration then continuing it is what the name asks for. The decision, its reason and the candidates it
weighed are printed either way.
"""
from __future__ import annotations

from nbedit import Notebook

FREEZE_CELL = "STABLE_CONFIG_HASH = hashlib.sha256(STABLE_CONFIG_YAML_TEXT.encode()).hexdigest()"


def _a_named_run_id_is_the_identity_a_new_run_takes(nb: Notebook) -> None:
    nb.sub(
        "_fresh_run_id = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'_{RUN_MODE}'\n",
        "# A run id from the environment was chosen by whoever set it, and three things outside this notebook are\n"
        "# already using it by the time the registry freezes: the submission banner, the log file the batch script\n"
        "# writes into, and the terminal accounting job launched beside the run to record that its parent exited\n"
        "# cleanly. Choosing a different one here would leave that record describing a run that does not exist.\n"
        "_run_id_was_named = any(_row['knob'] == 'RUN_ID' and _row['source'] == 'env' for _row in _CONFIG_ROWS)\n"
        "_fresh_run_id = RUN_ID if _run_id_was_named else dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'_{RUN_MODE}'\n",
        cell=FREEZE_CELL,
    )
    nb.sub(
        "_run_choice = RESUME_RUN_ID or RUN_CONTINUE\n",
        "# Naming a run id says what to call this run, not that it has to be a fresh one: if a run of that name is\n"
        "# already on disk under this configuration, continuing it is what the name asks for.\n"
        "_named_and_present = _run_id_was_named and (RUNS_ROOT_PROBE / RUN_ID).is_dir()\n"
        "_run_choice = RESUME_RUN_ID or (RUN_ID if _named_and_present and RUN_CONTINUE == 'auto' else RUN_CONTINUE)\n",
        cell=FREEZE_CELL,
    )


def apply(nb: Notebook) -> None:
    _a_named_run_id_is_the_identity_a_new_run_takes(nb)
