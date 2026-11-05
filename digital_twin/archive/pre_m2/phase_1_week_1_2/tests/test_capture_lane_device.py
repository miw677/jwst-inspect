"""A capture lane finds its device without indexing by its own label.

`run_capture_lane` labels the lane with its first argument, and five of the six uses interpolate it into a name.
The device lanes pass a number and the single-lane studies pass a word: the factorial study passes "factorial".
When `w76` made every workload name its card by UUID it added a sixth use that indexed `RUN_GPUS` with that label,
and `"factorial" % 1` is string formatting with nothing to convert, so the study raised before launching anything.
The dry execution in job 2969 found it; nothing static could, because the expression is well-formed and the type
that breaks it arrives from a caller nine cells away.
"""
from __future__ import annotations

import re

import pytest

import nbsource


def test_a_named_lane_takes_the_first_device():
    _, source = nbsource.function_source("run_capture_lane")
    assert 'lane_device = RUN_GPUS[lane_idx % len(RUN_GPUS)]["uuid"] if isinstance(lane_idx, int) else RUN_GPUS[0]["uuid"]' in source, \
        "the device has to be chosen before the command is built, because the label is not always a number"
    assert "CUDA_VISIBLE_DEVICES={lane_device}" in source, \
        "the command has to use the chosen device rather than indexing again inside the f-string"
    assert "RUN_GPUS[lane_idx % len(RUN_GPUS)]" in source.split("lane_device =")[1].split("\n")[0], \
        "a numbered lane still indexes: with two lanes the second has to be the second card or the two lanes are one lane"


def test_no_launch_indexes_run_gpus_with_an_unchecked_label():
    """The same shape of defect anywhere else would fail the same way, and only at runtime."""
    text = nbsource.notebook_text()
    offenders = [m.group(0) for m in re.finditer(r'RUN_GPUS\[\w+ % len\(RUN_GPUS\)\]', text)]
    guarded = [o for o in offenders if "lane_idx" in o]
    assert len(offenders) == len(guarded), \
        f"a device is indexed by a label nothing checks is a number: {sorted(set(offenders) - set(guarded))}"


@pytest.mark.parametrize("label,expected", [(0, "uuid-0"), (1, "uuid-1"), (2, "uuid-0"), ("factorial", "uuid-0")])
def test_the_choice_itself(label, expected):
    """Run the expression the notebook uses against two cards, for numbers and for a name."""
    run_gpus = [{"uuid": "uuid-0"}, {"uuid": "uuid-1"}]
    _, source = nbsource.function_source("run_capture_lane")
    expression = source.split("lane_device = ")[1].split("\n")[0]
    assert eval(expression, {"RUN_GPUS": run_gpus, "lane_idx": label}) == expected


def test_every_caller_passes_a_label_the_choice_accepts():
    """Both forms are legitimate; what is not legitimate is a third form nothing handles."""
    text = nbsource.notebook_text()
    labels = re.findall(r"run_capture_lane\(\s*([^,]+),", text)
    for label in labels:
        label = label.strip()
        if label in ("lane_idx",):
            continue
        assert label.isdigit() or label.startswith(('"', "'")) or label == "idx", \
            f"run_capture_lane is called with {label!r}, which is neither a lane number nor a name, so the device choice has no case for it"
