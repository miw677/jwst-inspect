"""We check the H.4 per-frame render-cost tables against hand-computed values."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from r2p_harness import render_cost


def _frame(frame_id, episode_id, realtime_s, pathtraced_s, spp=128, resolution=(2464, 2056)):
    """We build one committed frames.jsonl row with the capture's render_cost key."""
    return {
        "frame_id": frame_id, "episode_id": episode_id, "control_step": 10 * frame_id,
        "render_cost": {
            "clock": "time.perf_counter", "scope": "test", "realtime_s": realtime_s, "pathtraced_s": pathtraced_s,
            "realtime_renderer": "RealTimePathTracing", "pathtraced_renderer": "PathTracing",
            "samples_per_pixel": spp, "resolution": list(resolution),
        },
    }


def _write(path, frames):
    """We write FRAMES as one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(frame) + "\n" for frame in frames), encoding="utf-8")
    return path


def test_frame_and_episode_tables_match_hand_values(tmp_path):
    """We recover each frame's times and the per-episode mean, median, p95, total and PT/RT ratio."""
    frames = _write(tmp_path / "frames.jsonl", [
        _frame(0, 1, 0.5, 4.0), _frame(1, 1, 0.5, 6.0), _frame(2, 1, 1.0, 8.0), _frame(3, 2, 0.25, 2.0),
    ])
    rows = render_cost.frame_costs(frames)
    assert [r["pathtraced_s"] for r in rows] == [4.0, 6.0, 8.0, 2.0]
    assert rows[0]["pathtraced_over_realtime"] == 8.0
    summaries = {s["episode_id"]: s for s in render_cost.episode_costs(rows)}
    one = summaries["1"]
    assert one["frames"] == 3 and one["pathtraced_total_s"] == 18.0
    assert one["pathtraced_mean_s"] == pytest.approx(6.0) and one["pathtraced_median_s"] == 6.0
    assert one["pathtraced_p95_s"] == pytest.approx(np.quantile([4.0, 6.0, 8.0], 0.95))
    assert one["realtime_median_s"] == 0.5 and one["pathtraced_over_realtime_median"] == 8.0
    assert summaries["2"]["frames"] == 1 and summaries["2"]["pathtraced_p95_s"] == 2.0


def test_quantile_matches_numpy_default():
    """We use numpy's linear interpolation so the tables agree with any numpy re-analysis."""
    values = [3.2, 0.1, 9.9, 4.4, 5.0, 7.5]
    for q in (0.0, 0.25, 0.5, 0.9, 0.95, 1.0):
        assert render_cost._quantile(values, q) == pytest.approx(np.quantile(values, q))


def test_frames_without_timings_are_refused(tmp_path):
    """We refuse a capture made before timings existed rather than report a cost of zero."""
    frame = _frame(0, 1, 0.5, 4.0)
    del frame["render_cost"]
    with pytest.raises(ValueError, match="has no 'render_cost'"):
        render_cost.frame_costs(_write(tmp_path / "frames.jsonl", [frame]))


@pytest.mark.parametrize("value", [float("nan"), -1.0])
def test_invalid_times_are_refused(tmp_path, value):
    """We refuse a non-finite or negative time."""
    path = _write(tmp_path / "frames.jsonl", [_frame(0, 1, 0.5, value)])
    with pytest.raises(ValueError, match="pathtraced_s="):
        render_cost.frame_costs(path)


def test_an_episode_mixing_render_settings_is_refused(tmp_path):
    """We refuse to average frames rendered at different sample counts or resolutions."""
    rows = render_cost.frame_costs(_write(tmp_path / "frames.jsonl", [_frame(0, 1, 0.5, 4.0), _frame(1, 1, 0.5, 4.0, spp=64)]))
    with pytest.raises(ValueError, match="mixes render settings"):
        render_cost.episode_costs(rows)


def test_cli_finds_captures_writes_tables_and_refuses_overwrite(tmp_path, capsys):
    """We search directories for frames.jsonl, write both tables and refuse to overwrite them."""
    _write(tmp_path / "run" / "group2_capture_a" / "frames.jsonl", [_frame(0, 1, 0.5, 4.0)])
    _write(tmp_path / "run" / "group2_capture_b" / "frames.jsonl", [_frame(0, 1, 0.4, 3.0)])
    out = tmp_path / "out"
    assert render_cost.main([str(tmp_path / "run"), "--out", str(out)]) == 0
    with (out / "render_cost_episodes.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    assert len(episodes) == 2 and {e["pathtraced_median_s"] for e in episodes} == {"4.0", "3.0"}
    assert "render_cost done sources=2 frames=2 failed=0 episodes=2" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        render_cost.main([str(tmp_path / "run"), "--out", str(out)])
    with pytest.raises(FileNotFoundError):
        render_cost.find_frames([tmp_path / "missing"])


def _failed(path, frame_id, episode_id, realtime_s, pathtraced_s, failed_renderer):
    """We write one failed_NNNN.json the way capture records a pair that failed part-way."""
    record = _frame(frame_id, episode_id, realtime_s, pathtraced_s)
    record["render_cost"].update(complete=False, failed_renderer=failed_renderer)
    record.update(capture_status="failed", freeze_check="failed_or_incomplete", error="Viewport capture did not complete")
    path.write_text(json.dumps(record), encoding="utf-8")


def test_failed_captures_keep_the_time_they_burned(tmp_path):
    """We count a failed pair's partial times, so a cost projection sees capture time that produced no frame."""
    frames = _write(tmp_path / "frames.jsonl", [_frame(0, 1, 0.5, 4.0), _frame(2, 1, 0.5, 6.0)])
    _failed(tmp_path / "failed_0001.json", 1, 1, 0.5, 9.0, "pathtraced")     # path tracing timed out after 9 s
    _failed(tmp_path / "failed_0003.json", 3, 1, 0.7, None, "realtime")      # failed before path tracing started
    rows = render_cost.frame_costs(frames) + render_cost.failed_costs(frames)
    assert [r["capture_status"] for r in rows] == ["committed", "committed", "failed", "failed"]
    assert rows[3]["pathtraced_s"] == "" and rows[3]["pathtraced_over_realtime"] == ""
    (one,) = render_cost.episode_costs(rows)
    assert one["frames"] == 2 and one["pathtraced_median_s"] == 5.0          # statistics over committed frames
    assert one["failed_frames"] == 2 and one["failed_s"] == pytest.approx(0.5 + 9.0 + 0.7)


def test_an_episode_with_only_failed_captures_still_reports_its_cost(tmp_path):
    """We keep an episode whose every capture failed, with empty statistics and its burned time."""
    frames = _write(tmp_path / "frames.jsonl", [])
    _failed(tmp_path / "failed_0000.json", 0, 4, 0.5, 9.0, "pathtraced")
    (only,) = render_cost.episode_costs(render_cost.frame_costs(frames) + render_cost.failed_costs(frames))
    assert only["frames"] == 0 and only["pathtraced_median_s"] == "" and only["failed_s"] == pytest.approx(9.5)


def test_manual_photos_are_excluded_like_the_paired_records_exclude_them(tmp_path, capsys):
    """We skip manual photo rows, as records.py does, so frame counts agree between the two tables."""
    manual = _frame(1, 1, 0.5, 40.0)
    manual["capture_kind"] = "manual"
    automatic = _frame(0, 1, 0.5, 4.0)
    automatic["capture_kind"] = "automatic"
    rows = render_cost.frame_costs(_write(tmp_path / "frames.jsonl", [automatic, manual]))
    assert [r["frame_id"] for r in rows] == [0]
    assert "1 manual photo rows" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["1.5", "-0.1"])
def test_the_tail_quantile_is_range_checked(tmp_path, monkeypatch, value):
    """We refuse a quantile outside [0, 1] instead of raising deep inside the arithmetic or returning the maximum."""
    monkeypatch.setenv("R2P_RENDER_COST_QUANTILE", value)
    rows = render_cost.frame_costs(_write(tmp_path / "frames.jsonl", [_frame(0, 1, 0.5, 4.0)]))
    with pytest.raises(ValueError, match="R2P_RENDER_COST_QUANTILE"):
        render_cost.episode_costs(rows)


def test_the_tail_quantile_is_recorded_in_the_episode_table(tmp_path, monkeypatch):
    """We name the quantile the *_p95_s columns hold, so a table read later says what it measured."""
    monkeypatch.setenv("R2P_RENDER_COST_QUANTILE", "0.9")
    rows = render_cost.frame_costs(_write(tmp_path / "frames.jsonl", [_frame(i, 1, 0.5, float(i)) for i in range(11)]))
    (one,) = render_cost.episode_costs(rows)
    assert one["tail_quantile"] == 0.9 and one["pathtraced_p95_s"] == pytest.approx(9.0)
