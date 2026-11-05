"""Bundle verification honours the volatile declaration it already makes, so a file the run keeps writing is not a corrupt bundle.

Packaging built the bundle and then refused it: `bundle verification failed on 1 files:
['outputs/logs/run_...log']`. The log had not been corrupted. It had been appended to, by the kernel that is still
open, which writes a narration line into it every thirty seconds. The bundle takes a hundred seconds to build, so
between hashing that file into the manifest and reading it back out of the archive it had grown by three lines.
While a kernel is open this can never pass, and a run whose notebook is still loaded is the normal case.

The packaging script already knows this file is volatile. `DT_P1_REGISTRY_VOLATILE_GLOBS` names it, alongside the
temporary files and the caches, and registry coverage excludes those paths from its count for exactly this reason.
Verification is the one place that did not consult the declaration, so it held a moving file to a still standard.

It now makes the distinction the declaration implies. A manifest path missing from the archive is a failure however
it is declared, because a bundle that does not carry what the manifest lists is broken. A path that is present but
differs is a failure unless it was declared volatile, in which case it is what the declaration predicted and is
counted and reported rather than raised. The count is recorded in the packaging report, so a run where something
unexpected drifts is still visible to a reader rather than silently tolerated.
"""
from __future__ import annotations

from nbedit import Notebook

PACKAGE_CELL = "PACKAGE_SCRIPT"


def _verification_separates_absence_from_declared_drift(nb: Notebook) -> None:
    nb.sub(
        "    mismatched = []\n",
        "    mismatched, absent, drifted = [], [], []\n",
        cell=PACKAGE_CELL,
    )
    nb.sub(
        "        for r in rows:\n"
        "            target = extracted_root / r[\"path\"]\n"
        "            if not target.exists() or sha256_file(target) != r[\"sha256\"]:\n"
        "                mismatched.append(r[\"path\"])\n"
        "    assert not mismatched, f\"bundle verification failed on {len(mismatched)} files: {mismatched[:5]}\"\n"
        "    step(\"extract_verify\", t0, verified=len(rows), mismatched=0)\n",
        "        for r in rows:\n"
        "            target = extracted_root / r[\"path\"]\n"
        "            if not target.exists():\n"
        "                absent.append(r[\"path\"])\n"
        "            elif sha256_file(target) != r[\"sha256\"]:\n"
        "                # A path this run declared volatile is one it keeps writing: the run log takes a narration\n"
        "                # line every thirty seconds while the kernel is open, and the bundle takes minutes to build,\n"
        "                # so the manifest holds the digest of when it was hashed and the archive a later one. That is\n"
        "                # the declaration behaving as declared. Any other difference is a corrupt bundle.\n"
        "                declared = any(fnmatch.fnmatch(r[\"path\"], glob) for glob in volatile)\n"
        "                (drifted if declared else mismatched).append(r[\"path\"])\n"
        "    assert not absent, (f\"the bundle is missing {len(absent)} file(s) the manifest lists: {absent[:5]}; \"\n"
        "                        \"a bundle that does not carry what the manifest names is broken however the paths are declared\")\n"
        "    assert not mismatched, f\"bundle verification failed on {len(mismatched)} files: {mismatched[:5]}\"\n"
        "    step(\"extract_verify\", t0, verified=len(rows), mismatched=0, absent=0, volatile_drift=len(drifted))\n",
        cell=PACKAGE_CELL,
    )


def apply(nb: Notebook) -> None:
    _verification_separates_absence_from_declared_drift(nb)
