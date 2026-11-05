"""A replayed child's record and the files it left have to come from the same launch.

The donor these numbers are taken from was resumed twelve times. Its journal holds every attempt; its tree
holds the last attempt's files, because each attempt overwrote the one before. Pairing the journal's first
record with the tree's files put three hours between a probe's start and its own first milestone.
"""
from __future__ import annotations

import json

import nbsource

# The donor's journal, as it stood: (step, label, attempt, started_utc, wall_s).
DONOR_JOURNAL = [
    ("render_baseline", "latency_scene_check_model_a_cold_launch", 1, "2026-08-09T00:11:32+00:00", 334.95),
    ("render_baseline", "latency_scene_check_model_a_cache_warm_launch", 1, "2026-08-09T00:17:07+00:00", 57.23),
    ("render_baseline", "tool_render_baseline_scene_check_model_a_tool_launch", 1, "2026-08-09T00:18:04+00:00", 46.48),
    ("render_baseline", "latency_scene_check_model_a_cold_launch", 9, "2026-08-09T03:29:54+00:00", 337.36),
    ("render_baseline", "latency_scene_check_model_a_cache_warm_launch", 9, "2026-08-09T03:35:31+00:00", 51.63),
    ("render_baseline", "tool_render_baseline_scene_check_model_a_tool_launch", 9, "2026-08-09T03:36:23+00:00", 42.23),
    # Three relaunches of one lane inside a single execution: a real repeat, which the queue exists to carry.
    ("capture_suite", "capture_lane0", 10, "2026-08-09T03:59:35+00:00", 70.44),
    ("capture_suite", "capture_lane0", 10, "2026-08-09T04:00:46+00:00", 67.84),
    ("capture_suite", "capture_lane0", 10, "2026-08-09T04:01:53+00:00", 64.05),
    ("capture_suite", "capture_lane0", 11, "2026-08-09T04:46:20+00:00", 227.31),
    ("resume_drill", "capture_lane0", 11, "2026-08-09T04:50:09+00:00", 45.42),
    ("resume_drill", "capture_lane0", 11, "2026-08-09T04:50:54+00:00", 51.03),
]
# What the tree held: the record file the last cold probe wrote, whose milestones start here.
FILES_ON_DISK_WRITTEN_AT = "2026-08-09T03:29:54+00:00"


def queues_from(journal):
    """The queue construction under test, applied to a list of records."""
    records = [{"step": s, "label": l, "attempt": a, "started_utc": t, "wall_s": w} for s, l, a, t, w in journal]
    last_attempt = {}
    for record in records:
        last_attempt[record["step"]] = max(last_attempt.get(record["step"], 0), record["attempt"])
    current = [r for r in records if r["attempt"] == last_attempt[r["step"]]]
    queues = {}
    for record in sorted(current, key=lambda r: r["started_utc"]):
        queues.setdefault(record["label"], []).append(record)
    return queues


def test_the_first_record_replayed_is_the_one_whose_files_are_in_the_tree():
    cold = queues_from(DONOR_JOURNAL)["latency_scene_check_model_a_cold_launch"]
    assert len(cold) == 1, "the cold probe was launched once in the donor's last attempt of its step"
    assert cold[0]["started_utc"] == FILES_ON_DISK_WRITTEN_AT, (
        "the replay hands back a record from an attempt whose files the donor no longer holds; the gap between "
        "this record and the files is what the waterfall drew as its first segment")


def test_the_gap_this_closes_is_the_one_the_figure_showed():
    """Arithmetic, so the size of the defect is stated rather than described."""
    import datetime as dt
    first = dt.datetime.fromisoformat("2026-08-09T00:11:32+00:00")
    files = dt.datetime.fromisoformat(FILES_ON_DISK_WRITTEN_AT)
    assert (files - first).total_seconds() == 11902.0
    axis_end = 337.36 * 1.55
    assert 11902.0 / axis_end > 20, "the mispaired start would have been on the axis, and the figure would have been wrong quietly"


def test_a_repeat_inside_one_execution_is_still_a_repeat():
    """Three relaunches of a lane in one execution are three records; the queue must keep all three."""
    capture = queues_from([r for r in DONOR_JOURNAL if r[0] == "capture_suite" and r[2] == 10])
    assert len(capture["capture_lane0"]) == 3, "a lane that relaunched inside one execution is collapsed to one record"
    assert [r["wall_s"] for r in capture["capture_lane0"]] == [70.44, 67.84, 64.05], "the relaunches are out of order"


def test_one_label_across_two_steps_stays_in_time_order():
    """capture_lane0 belongs to both the suite and the drill, and the drill's launches come after."""
    lane = queues_from(DONOR_JOURNAL)["capture_lane0"]
    assert [r["step"] for r in lane] == ["capture_suite", "resume_drill", "resume_drill"]
    assert lane == sorted(lane, key=lambda r: r["started_utc"])


def test_the_notebook_builds_its_queues_this_way():
    _index, cell = nbsource.cell_containing("def dry_journal():")
    body = cell[cell.index("def dry_journal():"):cell.index("def dry_replay(")]
    assert "last_attempt[record.get(\"step\")] = max(" in body, "the queues still hold every attempt in the journal"
    assert 'sorted(current, key=lambda r: r["started_utc"])' in body, "records from two steps under one label are not ordered"
    assert "dry_journal.superseded" in body, "the run does not say how much of the donor's journal it is not replaying"


def test_the_journal_writer_records_what_the_pairing_needs():
    """The fixtures above are only faithful while every record carries its step, attempt and start."""
    _index, cell = nbsource.cell_containing('kit = {"label": label, "attempt": globals().get("RUN_ATTEMPT", 1)')
    for field in ('"label": label', '"attempt": globals().get("RUN_ATTEMPT", 1)', '"step": globals().get("CURRENT_STEP")',
                  '"started_utc": utc_now()'):
        assert field in cell, f"the launch journal no longer records {field}, which the replay pairs records by"


def test_the_donors_own_journal_still_has_something_to_replay():
    """The filter must not empty the queues of the donor the gate is pointed at."""
    journal = nbsource.P1_ROOT / "runs" / "20260809T000248Z_test" / "outputs" / "logs" / "kit_launches.jsonl"
    if not journal.is_file():
        return
    records = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
    queues = queues_from([(r.get("step"), r["label"], r.get("attempt", 0), r["started_utc"], r.get("wall_s", 0.0)) for r in records])
    # A donor keeps being resumed, so the surviving attempt number is whatever this donor last had to redo that
    # label under; what the gate needs is that the label still has a record and that the queue starts at the
    # earliest of the ones the filter kept, which is the order a replay consumes them in.
    cold = queues["latency_scene_check_model_a_cold_launch"]
    assert cold, "the donor's cold-launch label was filtered down to nothing, so a replay would stop there"
    assert cold[0]["attempt"] == min(record["attempt"] for record in cold)
    assert sum(len(q) for q in queues.values()) < len(records), "nothing was filtered out of a journal of twelve attempts"
    assert len(queues) >= 8, f"only {len(queues)} label(s) survive the filter, so the gate would stop at the first step past them"
