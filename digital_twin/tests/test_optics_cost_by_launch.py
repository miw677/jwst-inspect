"""The cost split pools each arm's frames and states renderer time and delivered-frame time against both identical v1 noise arms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import optics_cost_by_launch as cost  # noqa: E402


def write_launch(root: Path, name: str, spp: int, render: list[float], write: list[float], memory: dict | None = None, folder_name: str = "renders/launches") -> None:
    folder = root / folder_name / name
    folder.mkdir(parents=True)
    captures = [{"view": f"v{index}", "timing": {"render_s": r, "write_s": w, "view_total_s": r + w + 1.0}} for index, (r, w) in enumerate(zip(render, write, strict=True))]
    (folder / "capture_report.json").write_text(json.dumps({"total_spp": spp, "elapsed_s": 10.0, "captures": captures, **({"memory_peak": memory} if memory else {})}), encoding="utf-8")


def test_arms_pool_frames_and_state_both_ratios(tmp_path: Path) -> None:
    write_launch(tmp_path, "v1_reference__a", 128, [2.0, 2.0], [3.0, 3.0])
    write_launch(tmp_path, "v1_reference__b", 128, [2.0, 2.0], [3.0, 3.0])
    write_launch(tmp_path, "v1_repeat__a", 128, [2.0, 2.0], [1.0, 1.0])
    write_launch(tmp_path, "v1_repeat__b", 128, [2.0, 2.0], [1.0, 1.0])
    write_launch(tmp_path, "v2_detail__a", 128, [2.2, 2.2], [1.0, 1.0])
    write_launch(tmp_path, "v2_detail__b", 128, [2.2, 2.2], [1.0, 1.0])
    table = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    assert table["v2_detail"]["launches"] == 2 and table["v2_detail"]["frames"] == 4
    assert table["v2_detail"]["render_s_vs_reference"] == pytest.approx(1.1)
    assert table["v2_detail"]["render_s_vs_repeat"] == pytest.approx(1.1)
    assert table["v1_repeat"]["view_total_s_vs_reference"] == pytest.approx(4.0 / 6.0)


def test_an_arm_is_read_against_the_anchor_frames_of_its_own_presets(tmp_path: Path) -> None:
    write_launch(tmp_path, "v1_reference__slow", 128, [8.0], [1.0])
    write_launch(tmp_path, "v1_reference__fast", 128, [2.0], [1.0])
    write_launch(tmp_path, "v1_repeat__slow", 128, [8.0], [1.0])
    write_launch(tmp_path, "v1_repeat__fast", 128, [2.0], [1.0])
    write_launch(tmp_path, "gold_roughness__fast", 128, [2.0], [1.0])
    write_launch(tmp_path, "gold_detail__fast", 128, [2.0], [1.0])
    write_launch(tmp_path, "gold_detail__other", 128, [2.0], [1.0])
    table = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    assert table["gold_roughness"]["presets"] == "fast"
    assert table["gold_roughness"]["render_s_vs_repeat"] == pytest.approx(1.0)
    assert table["v1_reference"]["render_s_vs_repeat"] == pytest.approx(1.0)
    assert table["gold_detail"]["render_s_vs_repeat"] is None


def test_the_remainder_and_means_are_stated_beside_the_medians(tmp_path: Path) -> None:
    write_launch(tmp_path, "v1_reference__a", 128, [2.0, 4.0], [3.0, 1.0])
    write_launch(tmp_path, "v1_repeat__a", 128, [2.0, 2.0], [1.0, 1.0])
    rows = cost.launches(tmp_path)
    assert rows[0]["other_s_median"] == pytest.approx(1.0)
    table = {row["arm"]: row for row in cost.arms(rows)}
    assert table["v1_reference"]["render_s_mean"] == pytest.approx(3.0)
    assert table["v1_reference"]["write_s_mean"] == pytest.approx(2.0)
    assert table["v1_reference"]["other_s_mean"] == pytest.approx(1.0)


def test_each_target_is_read_against_its_own_noise_arms(tmp_path: Path) -> None:
    write_launch(tmp_path, "v1_reference__a", 128, [2.0], [1.0])
    write_launch(tmp_path, "v1_repeat__a", 128, [2.0], [1.0])
    write_launch(tmp_path, "roman_v2_detail__a", 128, [3.0], [1.0])
    table = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    assert table["roman_v2_detail"]["target"] == "roman"
    assert table["roman_v2_detail"]["render_s_vs_repeat"] is None and table["roman_v2_detail"]["render_s_within_floor"] is None
    write_launch(tmp_path, "roman_v1_reference__a", 128, [2.9], [1.0])
    write_launch(tmp_path, "roman_v1_repeat__a", 128, [3.0], [1.0])
    table = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    assert table["roman_v2_detail"]["render_s_vs_repeat"] == pytest.approx(1.0)
    assert table["roman_v2_detail"]["render_s_vs_reference"] == pytest.approx(3.0 / 2.9)


def test_the_floor_is_the_envelope_of_the_identical_launches_widened_by_their_view_intervals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost, "MIN_VIEWS", 4)
    # the identical pair's second launch runs 5 percent slow as a whole, which a bootstrap over views alone cannot see
    write_launch(tmp_path, "v1_reference__a", 128, [2.0, 2.1, 1.9, 2.0], [1.0] * 4)
    write_launch(tmp_path, "v1_reference__b", 128, [2.1, 2.1, 2.1, 2.1], [1.0] * 4)
    write_launch(tmp_path, "v1_repeat__a", 128, [2.0, 2.0, 2.0, 2.0], [1.0] * 4)
    write_launch(tmp_path, "v1_repeat__b", 128, [2.0, 2.0, 2.0, 2.0], [1.0] * 4)
    write_launch(tmp_path, "v2_detail__a", 128, [2.06, 2.06, 2.06, 2.06], [1.0] * 4)
    write_launch(tmp_path, "v2_detail__b", 128, [2.06, 2.06, 2.06, 2.06], [1.0] * 4)
    write_launch(tmp_path, "v1_anchor__a", 128, [2.6, 2.6, 2.6, 2.6], [1.0] * 4)
    write_launch(tmp_path, "v1_anchor__b", 128, [2.6, 2.6, 2.6, 2.6], [1.0] * 4)
    table = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    detail, anchor = table["v2_detail"], table["v1_anchor"]
    assert detail["identical_launch_ratios"] == "a:1.0000;b:1.0500"
    assert detail["render_s_launch_ratios"] == "a:1.0300;b:1.0300" and detail["render_s_launch_ratio"] == pytest.approx(1.03)
    assert detail["render_s_floor_low"] <= 1.0 and detail["render_s_floor_high"] >= 1.05
    assert detail["render_s_within_floor"] is True and anchor["render_s_within_floor"] is False
    assert detail["render_s_floor_resolution"] == pytest.approx(max(detail["render_s_floor_high"] - 1.0, 1.0 - detail["render_s_floor_low"]))
    assert table["v1_repeat"]["render_s_launch_ratio"] is None
    again = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    assert (again["v2_detail"]["render_s_floor_low"], again["v2_detail"]["render_s_floor_high"]) == (detail["render_s_floor_low"], detail["render_s_floor_high"])
    assert ",," in cost.csv_text([{"a": 1, "b": None, "c": 2}])


def test_too_few_views_give_no_bound(tmp_path: Path) -> None:
    write_launch(tmp_path, "v1_reference__a", 128, [2.0, 2.1, 1.9], [1.0] * 3)
    write_launch(tmp_path, "v1_repeat__a", 128, [2.0, 2.0, 2.0], [1.0] * 3)
    write_launch(tmp_path, "v2_detail__a", 128, [2.0, 2.0, 2.0], [1.0] * 3)
    table = {row["arm"]: row for row in cost.arms(cost.launches(tmp_path))}
    assert cost.MIN_VIEWS > 3
    assert table["v2_detail"]["render_s_launch_ratio"] == pytest.approx(1.0)
    assert table["v2_detail"]["render_s_floor_low"] is None and table["v2_detail"]["render_s_within_floor"] is None


def test_a_ladder_point_is_read_from_its_own_launches_folder_and_the_card_share_is_stated(tmp_path: Path) -> None:
    memory = {"measured": True, "attribution": "pid", "peak_device_used_mib": 12443.0, "peak_process_mib": 7227.0}
    write_launch(tmp_path, "v1_reference__a", 128, [2.0], [1.0], memory=memory, folder_name="launches")
    write_launch(tmp_path, "v1_repeat__a", 128, [2.0], [1.0], folder_name="launches")
    rows = {row["arm"]: row for row in cost.launches(tmp_path)}
    assert rows["v1_reference"]["others_at_peak_mib"] == pytest.approx(5216.0) and rows["v1_repeat"]["others_at_peak_mib"] is None
    with pytest.raises(ValueError, match="no renders/launches or launches folder"):
        cost.launches(tmp_path / "missing")


def test_a_missing_noise_arm_or_empty_report_is_refused(tmp_path: Path) -> None:
    write_launch(tmp_path, "v1_reference__a", 128, [2.0], [1.0])
    with pytest.raises(ValueError, match="v1_repeat is missing"):
        cost.arms(cost.launches(tmp_path))
    empty = tmp_path / "renders" / "launches" / "v1_repeat__a"
    empty.mkdir()
    (empty / "capture_report.json").write_text(json.dumps({"total_spp": 128, "elapsed_s": 1.0, "captures": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="carries no captures"):
        cost.launches(tmp_path)
