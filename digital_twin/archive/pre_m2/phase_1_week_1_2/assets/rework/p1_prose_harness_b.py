#!/usr/bin/env python3
"""Prose pass over section 5.4 to 5.9: provenance, MLflow, progress, the checkpoint layer and narration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    # ---------------------------------------------------------------- 5.4 plan baseline and provenance
    (43,
     "# Immutable plan baseline: hash the published revision and copy it into the run before any work, so the bundle carries the exact bytes the acceptance rows were scored against instead of a path a reviewer has to trust. The snapshot, its change-control record, and the ratified bar policy all travel with the run.",
     "# Immutable plan baseline: hash the published revision and copy it into the run before any work, so the bundle\n"
     "# carries the exact bytes the acceptance rows were scored against. The snapshot, its change-control record and\n"
     "# the ratified bar policy all travel with the run."),
    (43,
     "# Cited references travel with the run. The mass citation existed on disk with its url, retrieval time, sha256 and\n"
     "# quoted fact, and nothing copied it into the bundle, so the acceptance row cited a path that a reviewer unpacking the\n"
     "# archive would not find. Each reference is a stored artefact plus a sidecar naming its hash; the hash is verified\n"
     "# against the artefact here, because a provenance record that is never checked is a claim rather than a control.",
     "# Cited references travel with the run, because an acceptance row citing a path the bundle does not carry is a\n"
     "# path a reviewer cannot open. Each reference is a stored artifact plus a sidecar naming its hash, and the hash\n"
     "# is verified here: a provenance record that is never checked is a claim rather than a control."),
    (43,
     "# Source provenance: the git revision and working-tree state that produced this notebook, so a reviewer can reconstruct the code as well as the plan.",
     "# Source provenance: the git revision and working-tree state that produced this notebook, so a reviewer can\n"
     "# reconstruct the code as well as the plan."),
    (43,
     "# Allocation provenance: which job, which step, which physical devices, and which cgroup this run actually held, read from the scheduler and the driver rather than assumed from the submission script. A report that names a device has to be able to point at the UUID it measured.",
     "# Allocation provenance: which job, step, devices and cgroup this run actually held, read from the scheduler\n"
     "# and the driver rather than assumed from the submission script. A report that names a device has to be able\n"
     "# to point at the UUID it measured."),
    (43,
     "# The rows below are in-flight by construction and are labelled as such. A job cannot account for itself: read\n"
     "# from inside the allocation, sacct reports the parent as RUNNING with no exit code and a MaxRSS that is whatever\n"
     "# the sampler has seen so far, and a parent the time limit or the out-of-memory handler ends writes nothing at\n"
     "# all, which is the outcome a reviewer most needs the record for. run_full.sbatch queues a one-CPU dependent job\n"
     "# with --dependency=afterany at submission time; it waits for the accounting database to report a terminal state\n"
     "# and writes bundles/phase1_<run>.slurm_accounting.json, which promote.sh requires before releasing anything.",
     "# The rows below are in-flight by construction and are labelled as such, because a job cannot account for\n"
     "# itself: from inside the allocation sacct reports the parent as RUNNING, and a parent the time limit ends\n"
     "# writes nothing at all. run_full.sbatch queues a dependent accounting job that promote.sh then requires."),
    (43,
     "# A Kit cache holds data derived from the assets, the materials and the renderer, and a step that reads it\n"
     "# reads those derivations rather than making them. That is only sound while the derivations belong to what\n"
     "# is being rendered now, and a directory named for its purpose alone offers no way to tell: `capture_lane1`\n"
     "# in this cache root was last written nine days and two plan revisions before the run that would have read\n"
     "# it. So the name carries the identity of everything that can change what lands inside it. Same inputs, same\n"
     "# key, warm cache; a changed knob, input or image derives into a new directory and leaves the old one to the\n"
     "# reclaimer, which also makes the cache a variable an experiment can hold fixed.",
     "# A Kit cache holds data derived from the assets, the materials and the renderer, which is only sound while\n"
     "# those derivations belong to what is being rendered now. So the directory name carries the identity of\n"
     "# everything that can change what lands inside it, which also makes the cache a variable an experiment\n"
     "# can hold fixed: same inputs, same key, warm cache."),

    # ---------------------------------------------------------------- 5.5 MLflow harness
    (45,
     "# MLflow lifecycle opens at the start of the work, not after it: the parent run immediately carries the plan, configuration, code, environment, and input-manifest hashes; each workstream opens a child run at its task boundary and a failing cell marks the active child FAILED. The parent stays open for src/package_run.py to close after exports and bundle verification, and every client call routes through a stdout capture so no launcher banners or emojis reach the executed outputs.",
     "# The MLflow lifecycle opens at the start of the work, not after it: the parent run immediately carries the\n"
     "# plan, configuration, code, environment and input-manifest hashes, each workstream opens a child run at its\n"
     "# task boundary, and a failing cell marks the active child FAILED. The parent stays open for\n"
     "# src/package_run.py to close after exports, and every client call routes through a stdout capture."),

    # ---------------------------------------------------------------- 5.6 progress and step timing
    (47,
     "# One master progress bar covers the whole pipeline; step_done advances it, records per-step wall time, streams the step metric onto the parent MLflow run, and keeps refreshes sparse so executed outputs stay clean.\n"
     "# The steps this notebook runs, in the order it runs them. Two things depend on it: `step_done` refuses a name\n"
     "# that is not here, which is what catches a step whose reporting was never wired up, and the length is the\n"
     "# progress bar's total. It is checked against the notebook by tests/test_pipeline_registry.py rather than kept\n"
     "# in step by hand, because it had drifted both ways at once: missing `exposure_evidence` and `document_lint`,\n"
     "# which stopped a run at step 46 of 63 on a step that had been producing output for weeks, and holding four\n"
     "# pairs in an order the run log contradicts.",
     "# One master progress bar covers the whole pipeline. step_done advances it, records per-step wall time, streams\n"
     "# the step metric onto the parent MLflow run, and keeps refreshes sparse so executed outputs stay clean.\n"
     "\n"
     "# The steps this notebook runs, in the order it runs them. step_done refuses a name that is not here, which\n"
     "# catches a step whose reporting was never wired up, and the length is the bar's total. The list is checked\n"
     "# against the notebook by tests/test_pipeline_registry.py rather than kept in step by hand."),
    (47,
     "        # A restored region advances the bar for the work it skipped, and the unguarded tail of the same step\n"
     "        # then measures its own numbers and reports them. That is one step finishing, so the second report\n"
     "        # supersedes the first in place rather than claiming another step's worth of a bar sized to the\n"
     "        # pipeline: the step keeps its order, its elapsed times add, and its origin becomes what this process\n"
     "        # last did for it.",
     "        # A restored region advances the bar for the work it skipped and the unguarded tail of the same step\n"
     "        # then reports its own numbers. That is one step finishing, so the second report supersedes the first\n"
     "        # in place: the step keeps its order, its elapsed times add, and its origin is what this process did."),

    # ---------------------------------------------------------------- 5.7 checkpoint and resume
    (49,
     "# Step-level checkpoint and resume layer. Every expensive pipeline step commits a checkpoint (a JSON state file bound to the frozen config hash plus a pickle of exactly the variables downstream cells consume) into runs/<RUN_ID>/checkpoints/. Continuing a run skips every step whose checkpoint validates and restores its variables, so a crash or a pause never forces recomputing finished work. Two things invalidate a checkpoint: a knob change, through the frozen config hash, and a change to the code that produced it, through the per-step code key, which is what makes a fixed defect re-run the steps it changed rather than all of them or none. Guarded cells start with %%step_checkpoint <step> <role>; the magic executes the untouched cell body (no line of step code is re-indented) or skips the whole region on a validated hit.",
     "# Step-level checkpoint and resume layer. Every expensive step commits a checkpoint into\n"
     "# runs/<RUN_ID>/checkpoints/: a JSON state file bound to the frozen config hash, plus a pickle of exactly the\n"
     "# variables downstream cells consume. Continuing a run skips every step whose checkpoint validates.\n"
     "\n"
     "# Two things invalidate a checkpoint: a knob change, through the frozen config hash, and a change to the code\n"
     "# that produced it, through the per-step code key, so a fixed defect re-runs the steps it changed rather than\n"
     "# all of them or none. Guarded cells open with %%step_checkpoint <step> <role>."),
    (49,
     "# Step checkpoints bind to STABLE_CONFIG_HASH (section 4: every knob's value, units and validity set, minus the run-identity and execution-context knobs, which legitimately differ between a run and its own resume); every scientific knob change still invalidates every checkpoint, while editing the prose note that explains a value no longer does. The exact text hashed is written beside the checkpoints so a surprising invalidation can be diffed, never guessed at.",
     "# Step checkpoints bind to STABLE_CONFIG_HASH, which covers every knob's value, units and validity set and\n"
     "# leaves out the run-identity knobs a resume must be allowed to differ in. The exact text hashed is written\n"
     "# beside the checkpoints, so a surprising invalidation can be diffed rather than guessed at."),
    (49,
     "# The run's first-attempt start, persisted so artifact freshness on a resumed run anchors to when the run began, not when the current attempt began; nothing can legitimately predate the run tree's creation.",
     "# The run's first-attempt start, persisted so artifact freshness on a resumed run anchors to when the run\n"
     "# began rather than to this attempt. Nothing can legitimately predate the run tree's creation."),
    (49,
     "# Cross-cell contract, derived by AST analysis in assets/apply_restructure.py: for each step, the names assigned inside its guarded region that later cells read. These are restored from the pickle on a checkpoint hit.",
     "# Cross-cell contract, derived by syntax-tree analysis in assets/apply_restructure.py: for each step, the names\n"
     "# assigned inside its guarded region that later cells read. These are what a checkpoint hit restores."),
    (49,
     "# Task children whose mlflow_task_start sits outside the guarded region: a checkpoint hit closes the still-open child cleanly instead of leaving it for the next start to fail.",
     "# Task children whose mlflow_task_start sits outside the guarded region, so a checkpoint hit closes the\n"
     "# still-open child cleanly instead of leaving it for the next start to fail."),
    (49,
     "            # Unanchored and with no boundary before the keyword, because the import being looked for lives\n"
     "            # inside a string literal. These fragments are unparsed from the syntax tree, which renders a\n"
     "            # script constant as one quoted line with its newlines escaped, so the character before an\n"
     "            # import is the n of a backslash-n and there is no word boundary in front of it.",
     "            # Unanchored and with no boundary before the keyword, because the import looked for lives inside a\n"
     "            # string literal. Unparsing renders a script constant as one quoted line with escaped newlines,\n"
     "            # so the character before an import is the n of a backslash-n, with no word boundary in front."),
    (49,
     "    # A checkpoint from before a contract change passes every check above and still restores too little: the\n"
     "    # restore replays the list the state file recorded, so a name added to the contract since is simply absent\n"
     "    # and the run fails on it several cells later. What the checkpoint carries has to cover what the step is\n"
     "    # contracted to provide now, or it is not a checkpoint for this notebook.",
     "    # A checkpoint from before a contract change passes every check above and still restores too little, since\n"
     "    # the restore replays the list the state file recorded and a name added since is simply absent. What the\n"
     "    # checkpoint carries has to cover what the step is contracted to provide now."),
    (49,
     "    # Whether a step can be resumed is a property of its values, not of its code, and nothing that derived\n"
     "    # the contract above could know it: a USD stage handle, an open session and a compiled kernel are names\n"
     "    # like any other. So the serialisation is tried before anything is written, and a step that cannot be\n"
     "    # carried says which value stopped it and re-executes next time, which is what it did while unguarded.\n"
     "    # All or nothing: restoring most of a step's names and recomputing the rest would leave the run holding\n"
     "    # two halves of two attempts.",
     "    # Whether a step can be resumed is a property of its values rather than its code: a USD stage handle, an\n"
     "    # open session and a compiled kernel are names like any other. So the serialization is tried before\n"
     "    # anything is written, all or nothing, and a step that cannot be carried says which value stopped it."),
    (49,
     "# Resuming re-enters the same run directory with a fresh kernel, so the on-disk registry rows written by earlier\n"
     "# attempts are reloaded here and a skipped step still has a row to be validated against. Paths this attempt has\n"
     "# already registered are left alone: those rows are the current ones. For every other path the newest row on\n"
     "# disk is taken, which is the statement of the most recent attempt that actually produced the file.",
     "# Resuming re-enters the same run directory with a fresh kernel, so the registry rows earlier attempts wrote\n"
     "# are reloaded here and a skipped step still has a row to validate against. Paths this attempt registered are\n"
     "# left alone; for every other path the newest row on disk wins, being the attempt that produced the file."),
    (50,
     "# Measured or restored, recorded per step. A resumed run mixes work this attempt performed with work an earlier\n"
     "# attempt performed under the same parameter hash, and until now nothing on the artifact rows or the figure\n"
     "# sidecars said which was which: a reader of a resumed run's manifest could not tell a freshly measured frame\n"
     "# time from one restored out of a pickle, and the elapsed totals silently mixed the two. The attempt counter\n"
     "# and the per-step origin below are stamped onto every registry row and every figure sidecar from here on, and\n"
     "# the results object carries the split, so the provenance question has an answer in the artifacts.",
     "# Measured or restored, recorded per step. A resumed run mixes work this attempt performed with work an earlier\n"
     "# attempt performed under the same parameter hash, so the attempt counter and the per-step origin are stamped\n"
     "# onto every registry row and figure sidecar, and the results object carries the split."),

    # ---------------------------------------------------------------- 5.8 live narration
    (52,
     "# Live narration layer: the run log already tells the whole story, so mirror it into the executing cell (LIVE_ECHO), print a start banner and a finish line for every cell, and keep a per-cell heartbeat that reports elapsed time, telemetry phase, log traffic, and the newest log line whenever output goes quiet for HEARTBEAT_S. Nothing in this notebook may run silently: every process announces what it is about to do, what it is doing, and what it did.",
     "# Live narration layer. The run log already tells the whole story, so mirror it into the executing cell, print\n"
     "# a start banner and a finish line for every cell, and keep a per-cell heartbeat that reports elapsed time,\n"
     "# telemetry phase and the newest log line whenever output goes quiet. Nothing here may run silently."),
]

DOCSTRINGS = [
    (43, "git_probe", "Return the stripped stdout of one git command against the checkout, or an empty string."),
    (45, "_on_cell_exception", "Record a failing cell into the run log and the tracking state, marking the active child FAILED."),
    (45, "mlflow_task_start", "Open a task child run at a workstream boundary, where it stays active across that workstream's cells."),
    (45, "mlflow_child", "Open a task-scoped child run under digital_twin/<task-id>, linked to the parent."),
    (45, "mlflow_parent_metric", "Log one incremental metric onto the parent run without disturbing any active child."),
    (47, "step_progress", "Update the master bar with live inner-loop progress, repainting no more than once per interval."),
    (47, "step_done", "Advance the master bar for a finished step, recording its wall time and streaming its metrics."),
    (49, "step_ckpt_commit", "Close a guarded region after clean execution, pickling the variables downstream cells consume."),
    (49, "step_ckpt_begin", "Open a guarded region, restoring the step's variables when its checkpoint validates."),
    (49, "step_ckpt_valid", "Return the parsed state when this step's checkpoint exists and matches the frozen config and code."),
    (52, "_pre_run_cell", "Announce what is about to run and start this cell's heartbeat thread."),
    (52, "_heartbeat", "Report elapsed time, phase and the newest log line whenever a cell's output goes quiet."),
    (52, "_cell_label", "The banner label for a cell: its checkpoint step when guarded, otherwise its first comment."),
    (52, "note", "Narrate one event into the run log and, through the echo handler, into the executing cell."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
    prose_edit.set_docstrings(DOCSTRINGS)
