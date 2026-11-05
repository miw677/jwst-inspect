"""The dry gate: replaying a donor's container children instead of launching them.

The gate exists so a defect that never needed a GPU is not found by a GPU job twelve minutes in. Its whole
value rests on two properties, and both are the kind that decay silently: it must replay a repeated label in
the order the donor recorded it, and it must stop at the first child the donor never ran rather than inventing
an exit code. A dry gate that quietly returned success for an unrecorded child would be worse than no gate,
because the notebook would report a step as passing that has never executed anywhere.
"""
from __future__ import annotations

import json
import re

import pytest

import nbsource


def replay(journal_records, donor="DONOR", run_root=None):
    """The notebook's own dry_replay and dry_journal over a journal the test writes."""
    notes = []
    namespace = nbsource.load_functions(["dry_journal", "dry_replay"], {
        "json": json,
        "re": re,
        "RUNS_ROOT": run_root,
        "DONOR_RUN_ID": donor,
        "note": notes.append,
        "dry_reseed": lambda: 0,
    })
    journal = run_root / donor / "outputs" / "logs" / "kit_launches.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text("".join(json.dumps(record) + "\n" for record in journal_records))
    return namespace["dry_replay"], notes


def test_a_recorded_child_is_replayed_with_what_it_returned(tmp_path):
    dry_replay, notes = replay([
        {"label": "physics_smoke", "step": "physics_smoke", "attempt": 1, "started_utc": "2026-08-09T00:08:00+00:00",
         "exit_code": 0, "timed_out": False, "wall_s": 45.6,
         "output_lines": 2, "lines": ["physics start", "drift 0.000"]},
    ], run_root=tmp_path)

    code, lines, timed_out = dry_replay("physics_smoke", ["srun", "..."])

    assert (code, lines, timed_out) == (0, ["physics start", "drift 0.000"], False)
    assert any("replayed from donor" in note for note in notes), \
        "a replayed child must say so in the run log; a dry run that reads like a real one is a trap"


def test_a_child_the_donor_never_ran_stops_the_run_at_the_frontier(tmp_path):
    dry_replay, _notes = replay([{"label": "brdf_calibration", "step": "brdf_calibration", "attempt": 1,
                                  "started_utc": "2026-08-09T00:03:22+00:00", "exit_code": 0, "output_lines": 0, "lines": []}],
                                run_root=tmp_path)

    with pytest.raises(AssertionError) as failure:
        dry_replay("render_sweep", ["srun", "..."])

    message = str(failure.value)
    assert "render_sweep" in message and "frontier" in message, \
        f"the frontier failure must name the step and say what it is: {message}"
    assert "GPU" in message, "it must say how to move the frontier, which is to run that step for real"


def test_a_repeated_label_replays_its_attempts_in_order(tmp_path):
    """A capture lane relaunches after a crash and the drill runs the same job three times on purpose.

    Replaying the first record every time would tell the caller that the relaunch behaved exactly like the
    attempt that failed, which is the one thing those steps are written to distinguish.
    """
    dry_replay, _notes = replay([
        {"label": "capture_lane0", "step": "capture_suite", "attempt": 10, "started_utc": "2026-08-09T03:59:35+00:00",
         "exit_code": 1, "output_lines": 1, "lines": ["crashed"]},
        {"label": "capture_lane0", "step": "capture_suite", "attempt": 10, "started_utc": "2026-08-09T04:00:46+00:00",
         "exit_code": 0, "output_lines": 1, "lines": ["resumed and finished"]},
    ], run_root=tmp_path)

    first = dry_replay("capture_lane0", ["srun", "..."])
    second = dry_replay("capture_lane0", ["srun", "..."])

    assert first[0] == 1 and second[0] == 0, f"attempts came back out of order: {first[0]}, {second[0]}"
    with pytest.raises(AssertionError, match="frontier"):
        dry_replay("capture_lane0", ["srun", "..."])


def test_a_donor_without_a_journal_is_refused_before_anything_is_replayed(tmp_path):
    namespace = nbsource.load_functions(["dry_journal"], {
        "json": json, "RUNS_ROOT": tmp_path, "DONOR_RUN_ID": "NO_SUCH_RUN",
    })
    with pytest.raises(AssertionError, match="no launch journal"):
        namespace["dry_journal"]()


def test_the_journal_keeps_the_head_and_the_tail_of_a_long_transcript():
    """Callers read a marker a script prints on startup as often as they read its closing summary."""
    source = "\n".join(source for _index, _kind, source in nbsource.cells() if 'kit["lines"]' in source)
    assert source, "no cell captures child output into the launch journal, so no donor can ever be replayed"
    namespace = {"DRY_RECORD_LINES": 12, "kit": {}, "lines": [f"line {i}" for i in range(100)]}
    exec(compile([line.strip() for line in source.splitlines() if line.strip().startswith('kit["lines"]')][0],
                 "<journal capture>", "exec"), namespace)

    kept = namespace["kit"]["lines"]
    assert len(kept) == 12, f"the cap was not honoured: {len(kept)} line(s) kept"
    assert kept[0] == "line 0" and kept[-1] == "line 99", \
        f"the head or the tail was dropped instead of the middle: {kept[0]} .. {kept[-1]}"


def test_a_short_transcript_is_kept_whole():
    source = "\n".join(source for _index, _kind, source in nbsource.cells() if 'kit["lines"]' in source)
    namespace = {"DRY_RECORD_LINES": 1200, "kit": {}, "lines": ["only line"]}
    exec(compile([line.strip() for line in source.splitlines() if line.strip().startswith('kit["lines"]')][0],
                 "<journal capture>", "exec"), namespace)
    assert namespace["kit"]["lines"] == ["only line"]


def test_a_card_index_in_a_label_does_not_make_it_a_different_child(tmp_path):
    """The donor ran the diagnostic on gpu1 because that is the card its allocation held.

    A dry run has the donor's journal and not the donor's allocation, which is the shape of a dry run rather
    than a mismatch. One stem with one match is the same child; the substitution has to be announced.
    """
    dry_replay, notes = replay([
        {"label": "dcgmi_diag_gpu1", "step": "dcgm_diag", "attempt": 12, "started_utc": "2026-08-09T05:27:09+00:00",
         "exit_code": 0, "output_lines": 1, "lines": ["diagnostic passed"], "wall_s": 372.56},
    ], run_root=tmp_path)

    code, lines, _timed_out = dry_replay("dcgmi_diag_gpu0", ["srun", "..."])

    assert (code, lines) == (0, ["diagnostic passed"])
    assert any("dcgmi_diag_gpu1" in note and "dcgmi_diag_gpu0" in note for note in notes), \
        "the run does not say that it replayed a launch recorded against a different card"


def test_two_cards_under_one_stem_are_not_chosen_between(tmp_path):
    dry_replay, _notes = replay([
        {"label": "dcgmi_diag_gpu1", "step": "dcgm_diag", "attempt": 1, "started_utc": "2026-08-09T05:27:09+00:00",
         "exit_code": 0, "output_lines": 0, "lines": []},
        {"label": "dcgmi_diag_gpu2", "step": "dcgm_diag", "attempt": 1, "started_utc": "2026-08-09T05:33:09+00:00",
         "exit_code": 1, "output_lines": 0, "lines": []},
    ], run_root=tmp_path)

    with pytest.raises(AssertionError, match="frontier"):
        dry_replay("dcgmi_diag_gpu0", ["srun", "..."])


def test_the_exact_label_still_wins_when_it_is_there(tmp_path):
    dry_replay, _notes = replay([
        {"label": "dcgmi_diag_gpu0", "step": "dcgm_diag", "attempt": 1, "started_utc": "2026-08-09T05:27:09+00:00",
         "exit_code": 0, "output_lines": 1, "lines": ["this card"]},
        {"label": "dcgmi_diag_gpu1", "step": "dcgm_diag", "attempt": 1, "started_utc": "2026-08-09T05:28:09+00:00",
         "exit_code": 0, "output_lines": 1, "lines": ["the other card"]},
    ], run_root=tmp_path)

    assert dry_replay("dcgmi_diag_gpu0", ["srun", "..."])[1] == ["this card"]
