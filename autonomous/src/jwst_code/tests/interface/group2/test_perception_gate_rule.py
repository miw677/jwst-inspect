"""Tests corresponding to interface/group2/perception_gate_rule.py: the dwell rule, its arithmetic and its imports."""

from fractions import Fraction
from pathlib import Path
import ast
import csv
import getpass
import json
import os

import pytest

from interface.group2 import perception_gate_rule as rule

# A real offline scoring of the v3 worker-ladder attempt (Group 2 DeepLabV3-R50 s1, job 27360), when present.
LADDER = Path(os.environ.get("JWST_TEST_GATE_LADDER_ATTEMPT") or
              f"/data/scratch/{getpass.getuser()}/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
TABLES = LADDER / "perception" / "deeplabv3_r50_s1_g2_squash" / "tables"
RULE_IMPORTS = {"__future__", "dataclasses", "math", "typing"}


@pytest.mark.parametrize("fraction, streak, cap, expected", [
    (0.4, 0, 1, (rule.DWELL, 1)),
    (0.4, 1, 1, (rule.PROCEED_FORCED, 0)),
    (0.4, 1, 2, (rule.DWELL, 2)),
    (0.4, 2, 2, (rule.PROCEED_FORCED, 0)),
    (0.3, 0, 1, (rule.DWELL, 1)),
    (0.2, 0, 1, (rule.PROCEED, 0)),
    (0.2, 1, 1, (rule.PROCEED, 0)),
])
def test_rule_truth_table(fraction, streak, cap, expected):
    """At or above theta the gate dwells until the cap forces a proceed; below theta it proceeds and resets."""
    assert rule.gate_decision(fraction, 0.3, streak, cap) == expected


@pytest.mark.parametrize("args", [(float("nan"), 0.3, 0, 1), (0.4, float("inf"), 0, 1), (0.4, 0.3, 2, 1),
                                  (0.4, 0.3, -1, 1), (0.4, 0.3, 0, 0), (0.4, 0.3, True, 1)])
def test_rule_refuses_inputs_outside_its_domain(args):
    with pytest.raises(ValueError):
        rule.gate_decision(*args)


def test_override_clears_only_an_enforced_dwell_on_an_inspecting_row():
    assert rule.override(True, rule.DWELL, True) is True
    for flag, decision, enforce in ((False, rule.DWELL, True), (True, rule.DWELL, False), (True, rule.PROCEED, True),
                                    (True, rule.PROCEED_FORCED, True), (True, None, True)):
        assert rule.override(flag, decision, enforce) is False
    with pytest.raises(ValueError):
        rule.override(True, "hover", True)


def test_target_fraction_is_one_division_of_integer_sums():
    classes = {"background": 0, "a": 1, "b": 2}
    assert rule.target_fraction([5, 3, 2], classes, ["a", "b"]) == 0.5
    assert rule.target_fraction([1, 1, 1], classes, ["a"]) == float(Fraction(1, 3))
    for bad in ([0, 0, 0], [-1, 2, 2]):
        with pytest.raises(ValueError):
            rule.target_fraction(bad, classes, ["a"])
    with pytest.raises(ValueError):
        rule.target_fraction([1, 1, 1], classes, ["c"])


def test_target_fraction_on_real_scored_frames():
    """On every frame the offline scorer wrote, the fraction equals the exactly rounded ratio of the integer sums."""
    frames = TABLES / "frames.csv"
    if not frames.is_file():
        pytest.skip(f"real artifact absent: {frames}")
    classes = json.loads((TABLES / "sidecar.json").read_text(encoding="utf-8"))["model"]["classes"]
    names = [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]
    # every family but the first and last ids, read from the table, so no class name is written here
    families = names[1:-1]
    with frames.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        counts = [int(row[f"px_{name}"]) for name in names]
        assert sum(counts) == int(row["pixels"])
        exact = Fraction(sum(counts[classes[name]] for name in families), sum(counts))
        assert rule.target_fraction(counts, classes, families) == float(exact)


def test_rule_imports_only_the_standard_library_whitelist():
    source = Path(rule.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            imported.add(node.module.split(".")[0])
    assert imported <= RULE_IMPORTS
