"""Tests corresponding to autonomous/evaluation/failure_modes.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.evaluation.failure_modes import FAILURE_MODES
from autonomous.evaluation.failure_modes import MODE_CODES
from autonomous.evaluation.failure_modes import classify_episode
from autonomous.evaluation.failure_modes import mode_counts
from autonomous.evaluation.failure_modes import paired_transitions
from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS
from dataclasses import asdict
from pathlib import Path
import math
import pytest

MISSION = asdict(FreeFlyerConfig())  # keep-out 20 m, standoff 25 m, coverage target 0.95
TAXONOMY_DOC = Path(__file__).resolve().parents[5] / "interface" / "failure_taxonomy.md"


def _episode(**overrides):
    episode = {column: 0 for column in EPISODE_CSV_COLUMNS}
    episode.update(episode_id=1, seed=50, termination_reason="timeout", task_success=True, inspection_target="whole",
                   unique_coverage_fraction=0.97, final_coverage=0.97, min_range_m=24.5, standoff_mae_m=0.3,
                   camera_aligned_fraction=0.9)
    episode.update(overrides)
    return episode


def _classify(**overrides):
    return classify_episode(_episode(**overrides), MISSION, standoff_mae_frac=0.05, min_aligned_fraction=0.5)


def test_a_clean_successful_episode_has_no_failure_mode():
    result = _classify()
    assert result == {"failure_mode": "none", "failure_modes": "", "failed": False, "safety_failure": False}


@pytest.mark.parametrize("overrides, mode", [
    ({"collision_count": 1}, "collision"),
    ({"termination_reason": "collision"}, "collision"),
    ({"keepout_violation_count": 3}, "keepout_entry"),
    ({"min_range_m": 19.9}, "keepout_entry"),
    ({"outside_range_count": 2}, "left_workspace"),
    ({"termination_reason": "outside_max_range"}, "left_workspace"),
    ({"abort_count": 1, "abort_completed_count": 0}, "abort_not_completed"),
    ({"abort_failed_count": 1, "abort_count": 1, "abort_completed_count": 1}, "abort_not_completed"),
    ({"velocity_violation_count": 4}, "high_velocity"),
    ({"angular_velocity_violation_count": 1}, "spin_rate"),
    ({"corridor_violation_count": 2}, "corridor_exit"),
    ({"standoff_mae_m": 1.3}, "unstable_standoff"),
    ({"camera_aligned_fraction": 0.4}, "lost_target_visibility"),
    ({"termination_reason": "propellant_reserve"}, "fuel_limited"),
    ({"termination_reason": "invalid_state"}, "runtime_failure"),
    ({"recovery_failed_count": 1}, "runtime_failure"),
    ({"unique_coverage_fraction": 0.95}, "coverage_shortfall"),
])
def test_each_criterion_alone_gives_its_mode(overrides, mode):
    result = _classify(**overrides)
    assert result["failure_mode"] == mode and result["failed"] and result["failure_modes"] == mode
    assert result["safety_failure"] == (MODE_CODES.index(mode) < 7)


def test_precedence_puts_safety_before_coverage_and_lists_every_mode():
    result = _classify(keepout_violation_count=1, min_range_m=19.0, unique_coverage_fraction=0.4,
                       velocity_violation_count=2, standoff_mae_m=2.0)
    assert result["failure_mode"] == "keepout_entry"
    assert result["failure_modes"] == "keepout_entry;high_velocity;unstable_standoff;coverage_shortfall"


def test_a_recorded_failure_without_a_matching_mode_is_unclassified_not_hidden():
    assert _classify(task_success=False)["failure_mode"] == "unclassified"
    assert _classify(task_success="False")["failure_mode"] == "unclassified"


def test_regional_episodes_have_no_coverage_target_but_keep_safety_modes():
    regional = _classify(inspection_target="mirror", task_success=math.nan, unique_coverage_fraction=0.2)
    assert regional["failure_mode"] == "none"
    unsafe = _classify(inspection_target="mirror", task_success=math.nan, keepout_violation_count=1)
    assert unsafe["failure_mode"] == "keepout_entry"


def test_missing_camera_or_standoff_cells_do_not_invent_a_failure():
    assert _classify(camera_aligned_fraction=math.nan, standoff_mae_m=math.nan)["failure_mode"] == "none"
    assert _classify(camera_aligned_fraction="", standoff_mae_m="")["failure_mode"] == "none"


def test_thresholds_are_the_supplied_knobs():
    episode = _episode(standoff_mae_m=1.3, camera_aligned_fraction=0.6)
    strict = classify_episode(episode, MISSION, standoff_mae_frac=0.05, min_aligned_fraction=0.7)
    lenient = classify_episode(episode, MISSION, standoff_mae_frac=0.06, min_aligned_fraction=0.5)
    assert strict["failure_modes"] == "unstable_standoff;lost_target_visibility"
    assert lenient["failure_mode"] == "none"


def test_counts_keep_every_mode_in_taxonomy_order():
    rows = [_classify(), _classify(collision_count=1), _classify(unique_coverage_fraction=0.5)]
    counts = mode_counts(rows)
    assert list(counts) == [*MODE_CODES, "unclassified", "none"]
    assert counts["collision"] == 1 and counts["coverage_shortfall"] == 1 and counts["none"] == 1
    assert sum(counts.values()) == 3


def test_paired_transitions_name_new_and_resolved_failures():
    raster = [{**_classify(seed=s), "seed": s} for s in (1, 2, 3)]
    traced = [{**_classify(seed=1), "seed": 1}, {**_classify(keepout_violation_count=1), "seed": 2},
              {**_classify(seed=3), "seed": 3}]
    raster[2] = {**_classify(unique_coverage_fraction=0.5), "seed": 3}
    result = paired_transitions(raster, traced)
    assert result["new_failure_seeds"] == [2] and result["resolved_failure_seeds"] == [3]
    assert result["transitions"] == {("none", "none"): 1, ("none", "keepout_entry"): 1,
                                     ("coverage_shortfall", "none"): 1}
    with pytest.raises(ValueError, match="same seed"):
        paired_transitions(raster, list(reversed(traced)))
    with pytest.raises(ValueError, match="equal length"):
        paired_transitions(raster, traced[:2])


def test_the_published_taxonomy_document_lists_every_mode_in_code_order():
    text = TAXONOMY_DOC.read_text(encoding="utf-8")
    positions = [text.index(f"`{mode.code}`") for mode in FAILURE_MODES]
    assert positions == sorted(positions)
    for order, mode in enumerate(FAILURE_MODES, start=1):
        assert f"| {order} | `{mode.code}` | {mode.label} |" in text
