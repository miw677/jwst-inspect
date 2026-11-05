"""The record of the code keys is renamed, because its name made it count as a committed step.

w104 wrote its per-step keys to `checkpoints/step_code_keys.json`. Two things count committed steps by globbing
`checkpoints/step_*.json`, and that file matches: the layer's own report of how many prior checkpoints it found,
and the continuation decision's count of how much work a candidate run carries. The dry execution in job 2969 made
it visible, with 46 files matching the glob against 45 real checkpoints.

The report being one too high is cosmetic. The continuation count is not. A run that had written its key record and
committed nothing would present itself as carrying one committed step, which is the difference between a candidate
this notebook continues and one it correctly leaves alone as having nothing to carry forward.

So the record is named for what it is. The `step_` prefix belongs to files that are one step's checkpoint, and this
is a record about every step.
"""
from __future__ import annotations

from nbedit import Notebook

CKPT_CELL = "STEP_CKPT_HASH = STABLE_CONFIG_HASH"


def _the_record_is_named_for_what_it_is(nb: Notebook) -> None:
    nb.sub(
        'atomic_write_text(DIR_CKPT / "step_code_keys.json",\n',
        "# Not step_code_keys.json: two counts of committed steps glob checkpoints/step_*.json, and a record about\n"
        "# every step matching that pattern makes a run that has committed nothing look like it carries work.\n"
        'atomic_write_text(DIR_CKPT / "code_keys.json",\n',
        cell=CKPT_CELL,
    )


def _the_count_is_of_checkpoints_only(nb: Notebook) -> None:
    """Belt as well as braces: the glob is narrowed to files that are a step's checkpoint by their own contents."""
    nb.sub(
        '_existing_ckpts = sorted(p.stem.replace("step_", "") for p in DIR_CKPT.glob("step_*.json"))\n',
        "# By the prefix and by the contents, because a file named for the pattern is not the same thing as a\n"
        "# checkpoint: what makes one is a state file that records a step reaching the end of its region.\n"
        '_existing_ckpts = sorted(p.stem.replace("step_", "") for p in DIR_CKPT.glob("step_*.json")\n'
        '                         if \'"step"\' in p.read_text())\n',
        cell=CKPT_CELL,
    )


def _a_candidate_is_weighed_on_its_checkpoints(nb: Notebook) -> None:
    nb.sub(
        "        committed = sorted(p.stem.replace('step_', '') for p in (run_dir / 'checkpoints').glob('step_*.json'))\n",
        "        # What a candidate carries is its committed steps, and a step counts when its state file says it\n"
        "        # reached the end of its region: a file that merely matches the pattern is not work carried forward.\n"
        "        committed = sorted(p.stem.replace('step_', '') for p in (run_dir / 'checkpoints').glob('step_*.json')\n"
        "                           if '\"status\": \"done\"' in p.read_text())\n",
        cell="STABLE_CONFIG_HASH = hashlib.sha256(STABLE_CONFIG_YAML_TEXT.encode()).hexdigest()",
    )


def apply(nb: Notebook) -> None:
    _the_record_is_named_for_what_it_is(nb)
    _the_count_is_of_checkpoints_only(nb)
    _a_candidate_is_weighed_on_its_checkpoints(nb)
