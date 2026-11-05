"""Shared fixtures: the notebook source, a numpy stand-in for the device modules, and the newest run tree.

The array helpers under test are written against CuPy and scipy's ndimage twin, and every operation they
use exists in numpy and scipy with the same name and semantics. Substituting the host modules is therefore
not a mock: it runs the notebook's own arithmetic, on the host, which is exactly what the notebook's
dispatcher does whenever a buffer is below its measured break-even. Tests that need a device run it as
themselves; the suite is expected to pass on a machine with no GPU.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as sndi

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nbsource

P1_ROOT = nbsource.P1_ROOT


@pytest.fixture(scope="session")
def nb():
    """The notebook source accessor."""
    return nbsource


@pytest.fixture(scope="session")
def host_env():
    """A namespace where the notebook's device-array code runs on the host: cp is numpy, cndi is scipy's ndimage."""
    import hashlib
    import json
    import math
    import re

    class _HostArrayModule:
        """numpy with CuPy's transfer methods, the same shim the notebook's dispatcher installs for host paths."""

        def __getattr__(self, item):
            return getattr(np, item)

        @staticmethod
        def asnumpy(a):
            return np.asarray(a)

        @staticmethod
        def asarray(a, dtype=None):
            return np.asarray(a, dtype=dtype)

    return {"np": np, "cp": _HostArrayModule(), "cndi": sndi, "sndi": sndi, "math": math,
            "json": json, "re": re, "hashlib": hashlib}


@pytest.fixture(scope="session")
def latest_run():
    """The newest run tree that reached its close-out, or None when no run has in this checkout.

    Reaching close-out, rather than having a results.json: that file is written several times as a run goes and
    exists from early on, so a run that is executing right now is the newest tree with one. Its outputs were
    cleared at start and its reports have not been written yet, which read as a completed run whose reports
    disagree with its states.     The three files below are the last a run writes and they are what these tests read.

    A dry tree is never one of them. It starts as a copy of a donor's artifacts so the host can execute the
    cells downstream of a container step, which makes it a tree full of another run's evidence under this run's
    name: the very misattribution these tests exist to catch. It marks itself, and that mark is what is read.
    """
    runs = P1_ROOT / "runs"
    if not runs.is_dir():
        return None
    closed_out = ["outputs/reports/results.json", "outputs/reports/execution_report.md", "outputs/reports/review_report.md"]
    candidates = sorted((p for p in runs.iterdir()
                         if all((p / rel).is_file() for rel in closed_out) and not (p / "DRY_RUN.json").exists()),
                        key=lambda p: p.stat().st_mtime)
    if os.environ.get("DT_P1_TEST_RUN_ID"):
        wanted = runs / os.environ["DT_P1_TEST_RUN_ID"]
        assert wanted in candidates, (
            f"DT_P1_TEST_RUN_ID={wanted.name} has not reached close-out under {runs}: it is missing "
            + ", ".join(rel for rel in closed_out if not (wanted / rel).is_file()))
        return wanted
    return candidates[-1] if candidates else None


@pytest.fixture(scope="session")
def packaged_run(latest_run):
    """The newest run whose packaging finished, for the tests that read what packaging wrote.

    A run reaches close-out inside the notebook and is packaged by a separate process afterwards. Between the
    two, the tree holds a manifest and a checksum file from an earlier attempt, describing bytes the newest
    attempt has since rewritten. The release index is written last and binds the manifest it was built from, so
    a tree whose index cites the manifest on disk is a tree whose packaging finished.
    """
    import hashlib
    import json
    if latest_run is None:
        pytest.skip("no completed run tree in this checkout")
    index = P1_ROOT / "bundles" / f"phase1_{latest_run.name}.release_index.json"
    manifest = latest_run / "outputs" / "final_manifest.csv"
    if not (index.is_file() and manifest.is_file()):
        pytest.skip(f"{latest_run.name} reached close-out but has not been packaged")
    if json.loads(index.read_text()).get("final_manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
        pytest.skip(f"{latest_run.name} carries a manifest from an earlier attempt than its release index")
    return latest_run


@pytest.fixture(scope="session")
def results(latest_run):
    """The results object of the newest completed run; skips when the checkout has none."""
    import json
    if latest_run is None:
        pytest.skip("no completed run tree in this checkout; artifact tests need one (set DT_P1_TEST_RUN_ID to pick)")
    return json.loads((latest_run / "outputs" / "reports" / "results.json").read_text())
