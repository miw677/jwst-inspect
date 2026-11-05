"""A step that writes into the shared results record declares it, so a resume restores what the step contributed.

The first continuation this run tree has ever performed stopped at `KeyError: 'deliverables'`. Nothing was wrong
with the checkpoint: `run_manifest` restored exactly what it promised. It promised the wrong thing.

A step's provides are the names it binds, derived from the assignments in its region. `RESULTS["deliverables"] = ...`
binds no name. It mutates a dict that already exists, so the derivation sees nothing to carry, the pickle holds
nothing of it, and a restored `run_manifest` leaves the record without the key that the run summary reads two
sections later. `release_gate` has the same shape. Every earlier run measured both steps in the same attempt that
read them, so the gap could not show until a resume finally skipped them -- which is the point of a resume, and the
reason this defect was waiting rather than absent.

Both steps now declare `RESULTS`. That invalidates their present checkpoints, because a state file that carries
fewer names than the contract asks for cannot satisfy a resume, so both re-execute once and are resumable after.
Neither renders anything.

Declaring it raises the question the wholesale restore does not answer: `RESULTS` accumulates across steps, so a
snapshot taken when `release_gate` committed holds every key written before it, and rebinding the name would let an
older snapshot overwrite what this attempt has computed since. A restore that finds a dict already in the namespace
now fills the keys that are missing and yields on the ones that are not, so a value measured in this attempt always
wins over a value restored from an earlier one. Every other kind of value is rebound as before.

The test that comes with this asserts the general rule rather than these two cases: any step whose region writes
into a shared accumulator has to declare it. That is what keeps the next one from waiting for the next resume.
"""
from __future__ import annotations

from nbedit import Notebook

CKPT_CELL = "STEP_CKPT_PROVIDES = {"


def _the_two_steps_that_fill_the_record_declare_it(nb: Notebook) -> None:
    # document_lint is the last step and nothing downstream reads the record out of the kernel, so it is here for
    # the rule rather than for a failure: a step that fills the record declares it, and the test asserts that of
    # every step rather than of the two a resume happened to catch.
    for step in ("run_manifest", "release_gate", "document_lint"):
        nb.sub(f'    "{step}": [', f'    "{step}": ["RESULTS", ', cell=CKPT_CELL)


def _a_restored_record_fills_gaps_rather_than_replacing(nb: Notebook) -> None:
    nb.sub(
        "    if provides:\n"
        "        with open(DIR_CKPT / f\"step_{name}.pkl\", \"rb\") as f:\n"
        "            get_ipython().user_ns.update(pickle.load(f))\n",
        "    if provides:\n"
        "        with open(DIR_CKPT / f\"step_{name}.pkl\", \"rb\") as f:\n"
        "            _restored = pickle.load(f)\n"
        "        # RESULTS accumulates across steps, so a snapshot taken when this step committed holds every key\n"
        "        # written before it, and rebinding the name would let an older snapshot overwrite what this attempt\n"
        "        # has measured since. A dict the namespace already holds is filled where it is missing keys and\n"
        "        # left alone where it is not, so this attempt's value always wins. Everything else rebinds.\n"
        "        _live = get_ipython().user_ns\n"
        "        for _restored_name, _restored_value in _restored.items():\n"
        "            _held = _live.get(_restored_name)\n"
        "            _live[_restored_name] = ({**_restored_value, **_held}\n"
        "                                     if isinstance(_restored_value, dict) and isinstance(_held, dict)\n"
        "                                     else _restored_value)\n",
        cell=CKPT_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_two_steps_that_fill_the_record_declare_it(nb)
    _a_restored_record_fills_gaps_rather_than_replacing(nb)
