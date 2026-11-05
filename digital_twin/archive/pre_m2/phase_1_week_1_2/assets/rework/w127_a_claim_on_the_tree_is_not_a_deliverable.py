"""Packaging leaves the run's heartbeat out of the manifest, because it is a claim on the tree rather than a result.

Packaging swept the whole run tree and found `RUNNING.json`, the heartbeat the continuation work writes to claim a
run directory, and stopped: every path in the manifest must carry a provenance record, and a heartbeat has none
because nothing produced it as evidence.

Excluding it is not a way around that rule, it is the rule applied correctly. The manifest lists what the run
produced, and the four paths already excluded are excluded for the same reason in a different form: packaging
writes them itself, so hashing them would hash its own output. The heartbeat is worse than self-referential. It is
written by a thread that is still running while packaging hashes and tars the tree -- the run that hit this had
`"ended": false` and a timestamp seconds old -- so its digest in the manifest can be stale before the bundle is
even built, and the extract-and-reverify pass would be comparing against a number that was never true of the file
in the archive. A manifest entry that cannot be reproduced is worse than no entry.

The heartbeat stays in the run tree, where it belongs and where a reader can see which process held the directory.
It just is not evidence, so it is not in the list of evidence.
"""
from __future__ import annotations

from nbedit import Notebook

PACKAGE_CELL = "PACKAGE_SCRIPT"


def _the_manifest_leaves_out_the_claim(nb: Notebook) -> None:
    nb.sub(
        '    excluded = {manifest_csv, sums_path, registry_file, reports / "artifact_registry.csv"}\n',
        '    # The four above are written by packaging itself, so hashing them would hash its own output. The\n'
        '    # heartbeat is excluded for a stronger reason: the kernel that claimed this tree may still be alive and\n'
        '    # rewriting it, so any digest recorded here can be false by the time the bundle is built, and the\n'
        '    # extract-and-reverify pass would fail against a number that was never true of the archived file. It is\n'
        '    # a claim on the directory, not something the run produced, and the manifest lists what the run produced.\n'
        '    excluded = {manifest_csv, sums_path, registry_file, reports / "artifact_registry.csv",\n'
        '                run_root / "RUNNING.json"}\n',
        cell=PACKAGE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_manifest_leaves_out_the_claim(nb)
