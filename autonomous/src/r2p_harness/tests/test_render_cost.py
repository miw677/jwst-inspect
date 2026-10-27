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
    assert "render_cost done sources=2 frames=2 episodes=2" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        render_cost.main([str(tmp_path / "run"), "--out", str(out)])
    with pytest.raises(FileNotFoundError):
        render_cost.find_frames([tmp_path / "missing"])


def test_d6_columns_carry_the_wait_evidence_and_stay_empty_for_older_frames(tmp_path):
    """We copy the path-traced wait, the accumulated samples and the wait updates a newer capture records, and leave them empty for a frame captured before them."""
    newer = _frame(1, 1, 0.5, 4.5)
    newer["render_cost"].update(pt_wait="converged", pathtraced_progression=128, pathtraced_total_spp=128, pathtraced_wait_updates=7)
    rows = render_cost.frame_costs(_write(tmp_path / "frames.jsonl", [_frame(0, 1, 0.5, 4.0), newer]))
    assert [tuple(row[key] for key in render_cost.D6_KEYS) for row in rows] == [("", "", "", ""), ("converged", 128, 128, 7)]
    assert set(render_cost.D6_KEYS) <= set(render_cost.FRAME_COLUMNS)
    render_cost.write_tables(rows, render_cost.episode_costs(rows), tmp_path / "out")
    with (tmp_path / "out" / "render_cost_frames.csv").open(newline="") as stream:
        assert [row["pathtraced_progression"] for row in csv.DictReader(stream)] == ["", "128"]
