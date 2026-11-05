"""The packaging manifest lists what the run produced, and the heartbeat that claims the tree is not that.

Packaging stopped on `registry coverage 0.9989 below 1.0; 1 manifest path(s) carry no provenance record:
['RUNNING.json']`, because the sweep took every file in the tree including the claim the running kernel writes.
"""
from __future__ import annotations

import json
import pathlib
import re

NB = pathlib.Path(__file__).resolve().parents[1] / "phase1_weeks1_2.ipynb"


def package_script():
    for cell in json.loads(NB.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "PACKAGE_SCRIPT" in source and "excluded = {" in source:
            return source
    raise AssertionError("the notebook no longer carries a packaging script with a manifest exclusion set")


def test_the_manifest_sweep_excludes_the_heartbeat():
    assert re.search(r'excluded = \{[^}]*run_root / "RUNNING\.json"', package_script(), re.S), (
        "the sweep takes every file in the tree, so a heartbeat with no provenance record fails the coverage check")


def test_the_files_packaging_writes_itself_are_still_excluded():
    excluded = re.search(r"excluded = \{(.*?)\}", package_script(), re.S).group(1)
    for path in ("manifest_csv", "sums_path", "registry_file", "artifact_registry.csv"):
        assert path in excluded, f"{path} left the exclusion set, so packaging would hash its own output"


def test_the_heartbeat_is_still_the_name_the_run_writes():
    """If the heartbeat is renamed, the exclusion silently stops matching and packaging fails again."""
    source = NB.read_text()
    assert '"RUNNING.json"' in source or "RUN_HEARTBEAT_NAME" in source
    written = re.search(r'RUN_HEARTBEAT_NAME\s*=\s*"([^"]+)"', source)
    if written:
        assert written.group(1) == "RUNNING.json", (
            f"the run writes {written.group(1)} and packaging excludes RUNNING.json, so the two have drifted apart")


def test_the_sweep_still_walks_the_whole_tree():
    """The exclusion is the narrow fix; if the sweep itself were narrowed, deliverables would go missing instead."""
    assert 'run_root.rglob("*")' in package_script(), (
        "the manifest must still cover every file in the tree apart from the named exclusions")
