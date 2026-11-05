"""Every governed frame says which prims it is a picture of, and a repeat of one scene must say the same.

The two-state sunshield passed every gate this run had. Consecutive frames had stopped changing, so the
readiness gate was satisfied; enough pixels were lit, so the content floors were; each launch rendered itself
twice identically, so the determinism pair was. What none of them asked was what the frame was a picture of,
which is the one thing that differed: whether the silicon face or the aluminium back of a coincident membrane
won a tie broken per process.

The witness asks exactly that, off the instance-id pass the silhouette already runs. These tests execute the
probe's own witness block against synthetic segmentation buffers rather than describing it, so the arithmetic
that decides a frame is a picture of different surfaces is the arithmetic that runs in the container.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

import nbsource

SHIELD = "/World/Target/shield/poly_p2_l1"
BACK = "/World/Target/shield/poly_p2_l1_bot"
BUS = "/World/Target/bus"


def witness_block():
    """The probe's witness arithmetic, from the assignment of the floor to the end of the comparison."""
    _index, probe = nbsource.embedded_script("LATENCY_PROBE")
    start = probe.index("witness_floor = max(1")
    end = probe.index("print(f\"probe witness", start)
    return probe[start:end]


def run_witness(labels, pixels, spec=None, size=(100, 100)):
    """Execute the probe's block over a segmentation buffer built from a prim path to pixel-count mapping."""
    ids = np.zeros(size, dtype=np.int32)
    flat, cursor = ids.reshape(-1), 0
    id_to_label = {}
    for index, path in enumerate(labels, start=1):
        count = pixels[path]
        flat[cursor:cursor + count] = index
        cursor += count
        id_to_label[str(index)] = path
    assert cursor <= flat.size, "the synthetic frame does not have room for the pixels asked of it"
    id_to_label["0"] = "BACKGROUND"
    scope = {
        "np": np, "hashlib": hashlib, "sil_ids": ids, "sil_labels": id_to_label,
        "waterfall_az": 42.5, "spec": {"stage": "scene_check_model_a", **(spec or {})},
    }
    exec(compile(witness_block(), "<witness>", "exec"), scope)
    return scope["witness"]


def test_the_witness_is_the_prims_the_frame_shows():
    witness = run_witness([SHIELD, BUS], {SHIELD: 4000, BUS: 2000})
    assert witness["prims"] == sorted([SHIELD, BUS])
    assert witness["pixels"] == {SHIELD: 4000, BUS: 2000}
    assert witness["prim_count"] == 2
    assert witness["az_deg"] == 42.5


def test_a_sliver_at_a_silhouette_edge_is_not_one_of_the_surfaces_the_frame_shows():
    """A prim covering a handful of pixels comes and goes with the sampling, and would make the witness disagree
    with itself on two launches that rendered the same scene correctly."""
    witness = run_witness([SHIELD, BUS], {SHIELD: 400000, BUS: 3}, size=(1080, 1920))
    assert witness["prims"] == [SHIELD]
    assert witness["below_floor"] == [BUS]
    assert witness["floor_px"] == 207, "at the run's own 1920x1080 the default floor is 207 pixels"


def test_the_floor_is_a_fraction_of_the_frame_and_not_a_pixel_count():
    witness = run_witness([SHIELD, BUS], {SHIELD: 4000, BUS: 40}, spec={"witness_min_fraction": 0.01})
    assert witness["floor_px"] == 100, witness["floor_px"]
    assert witness["prims"] == [SHIELD] and witness["below_floor"] == [BUS]


def test_the_digest_follows_the_set_of_prims_and_not_their_pixel_counts():
    """Two correct renders of one scene differ by a pixel here and there; they do not differ in what is in them."""
    a = run_witness([SHIELD, BUS], {SHIELD: 4000, BUS: 2000})
    b = run_witness([SHIELD, BUS], {SHIELD: 4013, BUS: 1991})
    assert a["digest"] == b["digest"], "the witness moves with the sampling noise, so it cannot be compared"
    c = run_witness([BACK, BUS], {BACK: 4000, BUS: 2000})
    assert a["digest"] != c["digest"], "a frame showing the other face of the membrane digests the same"


def test_a_frame_showing_other_surfaces_than_the_frame_before_it_fails():
    """The defect, as it would arrive: the tie flips and the aluminium back is what the picture is of."""
    with pytest.raises(AssertionError) as failure:
        run_witness([BACK, BUS], {BACK: 4000, BUS: 2000},
                    spec={"kind": "cache_warm_launch", "witness_expected": {BUS: 2000, SHIELD: 4000}})
    message = str(failure.value)
    assert SHIELD in message and BACK in message, message
    assert "different surfaces" in message and "tie broken per process" in message, message


def test_a_frame_matching_the_frame_before_it_passes():
    witness = run_witness([SHIELD, BUS], {SHIELD: 4013, BUS: 1991},
                          spec={"kind": "cache_warm_launch", "witness_expected": {SHIELD: 4000, BUS: 2000}})
    assert witness["digest"]


def test_a_prim_sitting_on_the_floor_is_not_a_difference():
    """What stopped run 20260812T032642Z: a shield support at 51 pixels against a floor of 51.84.

    Four more prims sat between 51 and 64 in that frame, and the two governed launches of the same stage agreed
    exactly. Which side of the floor such a prim lands on is a sampling outcome, not a fact about the scene.
    """
    strut, floor_frame = "/World/Target/shield/fwdshield_suppmain", (540, 960)
    # 51.84 pixel floor at this frame size, and the strut lands either side of it between two frames.
    present = run_witness([SHIELD, strut], {SHIELD: 400000, strut: 53}, size=floor_frame)
    assert strut in present["prims"], "the strut is above the floor in the reference frame"
    witness = run_witness([SHIELD, strut], {SHIELD: 400000, strut: 51}, size=floor_frame,
                          spec={"kind": "tool_launch", "witness_expected": present["pixels"]})
    assert witness["digest"], "a sliver crossing the floor must not make two frames of one scene disagree"


def test_a_surface_that_really_leaves_the_picture_still_fails():
    """The band tolerates a sliver at the floor, not a surface that was plainly in the frame and is now gone."""
    strut, floor_frame = "/World/Target/shield/fwdshield_suppmain", (540, 960)
    present = run_witness([SHIELD, strut], {SHIELD: 400000, strut: 4000}, size=floor_frame)
    with pytest.raises(AssertionError, match="different surfaces"):
        run_witness([SHIELD], {SHIELD: 400000}, size=floor_frame,
                    spec={"kind": "tool_launch", "witness_expected": present["pixels"]})


def test_the_band_is_a_ratified_knob_that_cannot_hide_the_defect():
    band = nbsource.knob_default("RENDER_WITNESS_HYSTERESIS")
    assert band > 1, f"a band of {band} is no band at all"
    assert band <= 4, (
        f"a band of {band} around the floor would start tolerating real surfaces; the defect this guard exists for "
        "moved a 64,240 pixel surface, but the margin should stay measured rather than generous")
    _index, node = nbsource.knob_call("RENDER_WITNESS_HYSTERESIS")
    note = next(kw.value.value for kw in node.keywords if kw.arg == "source_note")
    assert "51" in note and "64,240" in note,         "the band's note has to carry the frame that forced it and the defect it must still catch"


def test_the_first_frame_of_a_stage_is_not_held_to_a_witness_it_has_no_way_to_have():
    """There is nothing to compare a first frame against; the stage-build coincidence check is what covers it."""
    assert run_witness([SHIELD, BUS], {SHIELD: 4000, BUS: 2000}, spec={"kind": "cold_launch"})["prims"]


def test_the_record_carries_the_witness():
    _index, probe = nbsource.embedded_script("LATENCY_PROBE")
    assert '"witness": witness,' in probe, "the witness is computed and never written down"


def test_the_second_governed_launch_of_a_stage_is_held_to_the_first():
    """Inside a lane the launch kinds are strictly sequential, so the first one's witness is in hand for the second."""
    _index, cell = nbsource.cell_containing("def baseline_lane(lane_idx, stage_name):")
    assert "witness_expected=lane_witness" in cell, \
        "the cache-warm launch is not held to the cold launch's frame"
    assert re.search(r"lane_witness = lane_witness or record\.get\(\"witness\", \{\}\)\.get\(\"pixels\"\)", cell), \
        "the lane does not carry the first frame's pixel counts forward, so a prim at the floor cannot be told from one that left"


def test_the_deployment_path_is_held_to_the_frame_it_is_measured_against():
    """The tool launch is compared to the governed warm launch, so it is witnessed against that same frame."""
    _index, cell = nbsource.cell_containing('probe_spec(\n        tool_stage, "tool_launch"')
    assert "witness_expected=_tool_witness" in cell
    assert 'probe_records[(tool_stage, LATENCY_LAUNCH_KINDS[-1])].get("witness", {}).get("pixels")' in cell


def test_the_specification_carries_the_floor_and_the_expectation():
    _index, cell = nbsource.cell_containing("def probe_spec(stage_name, kind")
    assert '"witness_min_fraction": RENDER_WITNESS_MIN_FRACTION' in cell
    assert 'spec["witness_expected"] = {str(prim): int(pixels) for prim, pixels in dict(witness_expected).items()}' in cell
    assert '"witness_hysteresis": RENDER_WITNESS_HYSTERESIS' in cell
    assert "def probe_spec(stage_name, kind, timed_frames=None, witness_expected=None):" in cell


def test_the_floor_is_a_ratified_knob_with_room_under_the_defect_it_catches():
    fraction = nbsource.knob_default("RENDER_WITNESS_MIN_FRACTION")
    assert 0 < fraction < 0.01, f"a floor of {fraction} of the frame is not a sliver, it is a surface"
    _index, node = nbsource.knob_call("RENDER_WITNESS_MIN_FRACTION")
    note = next(kw.value.value for kw in node.keywords if kw.arg == "source_note")
    assert "59%" in note, "the note has to say how much room the floor has under the defect it exists to catch"
