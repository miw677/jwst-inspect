"""Tests for the glare consistency measurement: per-class statistics on synthetic masks, the reflectance ratio check, and the review record."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dtlib import glare
import readable  # missing and untraversable paths both read as not mounted

HEIGHT, WIDTH = 10, 12
ID_TO_LABELS = {"0": {"class": "BACKGROUND"}, "1": {"class": "primary_mirror_segment"}, "2": {"class": "sunshield_membrane"}, "3": {"class": "thermal_blanket"}}
GOLD_DISPLAY = 0.6
ALUMINIUM_DISPLAY = 0.8


def synthetic_frame() -> tuple[np.ndarray, np.ndarray]:
    """Four horizontal bands: background black, gold at one grey level, aluminium at another, a clipped blanket band."""
    ids = np.zeros((HEIGHT, WIDTH), np.uint32)
    ids[2:5] = 1
    ids[5:8] = 2
    ids[8:] = 3
    rgb = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    rgb[..., 3] = 255
    rgb[2:5, :, :3] = round(GOLD_DISPLAY * 255)
    rgb[5:8, :, :3] = round(ALUMINIUM_DISPLAY * 255)
    rgb[8:, :, :3] = 255
    return rgb, ids


class TestClassStats:
    def test_per_class_statistics_on_known_bands(self) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=True)
        by_class = {row["class"]: row for row in stats}
        assert set(by_class) == {"BACKGROUND", "primary_mirror_segment", "sunshield_membrane", "thermal_blanket"}
        gold = by_class["primary_mirror_segment"]
        assert gold["pixels"] == 3 * WIDTH
        assert gold["mean_display"] == pytest.approx(round(GOLD_DISPLAY * 255) / 255)
        assert gold["mean_linear"] == pytest.approx(float(glare.srgb_to_linear(np.array(round(GOLD_DISPLAY * 255) / 255))))
        assert gold["clipped_fraction"] == 0.0 and gold["highlight_fraction"] == 0.0
        blanket = by_class["thermal_blanket"]
        assert blanket["clipped_fraction"] == 1.0 and blanket["highlight_fraction"] == 1.0 and blanket["p99"] == pytest.approx(1.0)
        assert by_class["BACKGROUND"]["mean_display"] == 0.0
        assert set(stats[0]) == set(glare.CLASS_STAT_KEYS)

    def test_non_linear_operator_yields_no_linear_mean(self) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=False)
        assert all(row["mean_linear"] is None for row in stats)
        assert all(row["mean_display"] >= 0.0 for row in stats)

    def test_unknown_id_is_refused(self) -> None:
        rgb, ids = synthetic_frame()
        with pytest.raises(ValueError, match="absent from id_to_labels"):
            glare.class_highlight_stats(rgb, ids, {"0": {"class": "BACKGROUND"}}, linear_valid=True)


class TestRatio:
    def test_ratio_matches_known_linear_means(self) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=True)
        gold_linear = float(glare.srgb_to_linear(np.array(round(GOLD_DISPLAY * 255) / 255)))
        aluminium_linear = float(glare.srgb_to_linear(np.array(round(ALUMINIUM_DISPLAY * 255) / 255)))
        expected = gold_linear / aluminium_linear
        result = glare.reflectance_ratio_check(stats, {"gold": ["primary_mirror_segment"], "aluminium": ["sunshield_membrane"]}, expected, tolerance_stops=0.1)
        assert result["measured"] == pytest.approx(expected)
        assert result["log2_error"] == pytest.approx(0.0, abs=1e-9) and result["within_tol"] is True
        assert result["group_pixels"] == {"gold": 3 * WIDTH, "aluminium": 3 * WIDTH}
        assert result["numerator"] == "gold" and result["denominator"] == "aluminium" and result["reason"] is None

    def test_pixel_weighting_across_renders_and_tolerance(self) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=True)
        # the clipped blanket band joins the aluminium group across two renders: the mean is pixel-weighted, not averaged per class
        doubled = stats + stats
        result = glare.reflectance_ratio_check(doubled, {"gold": ["primary_mirror_segment"], "aluminium": ["sunshield_membrane", "thermal_blanket"]}, 1.0, tolerance_stops=0.5)
        aluminium_linear = float(glare.srgb_to_linear(np.array(round(ALUMINIUM_DISPLAY * 255) / 255)))
        gold_linear = float(glare.srgb_to_linear(np.array(round(GOLD_DISPLAY * 255) / 255)))
        # sunshield rows 5:8 (three rows) and blanket rows 8:10 (two rows), twice
        assert result["measured"] == pytest.approx(gold_linear / ((3 * aluminium_linear + 2 * 1.0) / 5.0))
        assert result["group_pixels"] == {"gold": 6 * WIDTH, "aluminium": 10 * WIDTH}
        assert result["within_tol"] is False and result["log2_error"] < -0.5

    def test_non_linear_stats_give_none(self) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=False)
        result = glare.reflectance_ratio_check(stats, {"gold": ["primary_mirror_segment"], "aluminium": ["sunshield_membrane"]}, 0.86, tolerance_stops=1.0)
        assert result["measured"] is None and result["within_tol"] is None and result["log2_error"] is None
        assert "no linear mean" in result["reason"]

    def test_empty_group_gives_none_with_reason(self) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=True)
        result = glare.reflectance_ratio_check(stats, {"gold": ["primary_mirror_segment"], "aluminium": ["not_rendered"]}, 0.86, tolerance_stops=1.0)
        assert result["measured"] is None and result["within_tol"] is None and "no pixels" in result["reason"]


class TestRecord:
    def test_record_is_written_with_attribution(self, tmp_path: Path) -> None:
        rgb, ids = synthetic_frame()
        stats = glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=True)
        ratio = glare.reflectance_ratio_check(stats, {"gold": ["primary_mirror_segment"], "aluminium": ["sunshield_membrane"]}, 0.86, tolerance_stops=1.0)
        path = tmp_path / "interface" / "glare_review_record.json"
        record = glare.record_glare_review(
            path, renders=[{"view": "view_00", "preset": "mirror_specular", "sidecar": "view_00.sidecar.json"}], per_class=stats, ratio=ratio, reviewers=["apmc5"], executed_by="apmc5", scene_sha256="f" * 64, tonemap_op=1, linear_valid=True
        )
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk == record
        assert on_disk["reviewers"] == ["apmc5"] and on_disk["executed_by"] == "apmc5" and on_disk["consistent"] == ratio["within_tol"]
        assert on_disk["schema"] == glare.RECORD_SCHEMA and on_disk["executed_at_utc"].endswith("Z")
        assert not path.with_suffix(".json.tmp").exists()

    def test_record_needs_a_reviewer(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one named reviewer"):
            glare.record_glare_review(tmp_path / "r.json", renders=[], per_class=[], ratio={}, reviewers=[], executed_by="x", scene_sha256="", tonemap_op=1, linear_valid=True)


SEALED_V1_1_RECORD = Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/interface/glare_review_record.json")
GROUPS = {"gold": ["primary_mirror_segment"], "aluminium": ["thermal_blanket", "spacecraft_bus"]}
QUANTUM = glare.linear_quantum()


def stratified_fixture(gold_scale: dict[str, float] | None = None) -> list[dict]:
    """Three presets: two lit with ratios spread across many stops between views, one with the mirror in shadow."""
    gold_scale = gold_scale or {}
    ratios = {"lit_a": [0.004, 0.11, 0.31, 0.54, 6.6], "lit_b": [1.07, 1.62, 2.11, 2.69, 13.8], "shadowed": [0.0, 0.0, 0.0, 0.0, 0.0]}
    rows = []
    for preset, values in ratios.items():
        for index, ratio in enumerate(values):
            aluminium = 0.05
            gold = ratio * aluminium * gold_scale.get(preset, 1.0)
            render = f"{preset}/view_{index:02d}"
            rows.append({"render": render, "class": "primary_mirror_segment", "pixels": 1000, "mean_linear": gold})
            rows.append({"render": render, "class": "thermal_blanket", "pixels": 50000, "mean_linear": aluminium})
    return rows


class TestStratified:
    def test_linear_quantum_is_the_first_srgb_step(self) -> None:
        assert pytest.approx((1.0 / 255.0) / 12.92) == QUANTUM

    def test_identical_release_is_consistent_and_shadow_is_reported(self) -> None:
        stats = stratified_fixture()
        result = glare.stratified_ratio_check(stats, GROUPS, stats, tolerance_stops=0.1, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        by = {s["stratum"]: s for s in result["strata"]}
        assert result["within_tol"] is True and result["strata_measurable"] == 2
        assert by["lit_a"]["median_log2_diff"] == 0.0 and by["lit_b"]["median_log2_diff"] == 0.0
        assert by["shadowed"]["measurable"] is False and "lit pairs" in by["shadowed"]["reason"]
        assert all("unresolved floor" in p["reason"] for p in result["pairs"] if p["stratum"] == "shadowed")

    def test_between_view_spread_cancels_in_the_pairing(self) -> None:
        stats = stratified_fixture()
        result = glare.stratified_ratio_check(stats, GROUPS, stats, tolerance_stops=0.01, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        assert result["within_tol"] is True
        lit = [p["candidate_ratio"] for p in result["pairs"] if p["paired"]]
        assert max(lit) / min(lit) > 2**6

    def test_a_one_stop_shift_in_one_stratum_is_caught(self) -> None:
        baseline = stratified_fixture()
        candidate = stratified_fixture({"lit_b": 2.0})
        tight = glare.stratified_ratio_check(candidate, GROUPS, baseline, tolerance_stops=0.5, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        loose = glare.stratified_ratio_check(candidate, GROUPS, baseline, tolerance_stops=1.5, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        assert tight["within_tol"] is False and tight["worst_stratum"] == "lit_b"
        assert tight["log2_error"] == pytest.approx(1.0)
        assert loose["within_tol"] is True

    def test_one_outlier_render_does_not_move_the_median(self) -> None:
        baseline = stratified_fixture()
        candidate = [dict(row) for row in baseline]
        for row in candidate:
            if row["render"] == "lit_a/view_04" and row["class"] == "primary_mirror_segment":
                row["mean_linear"] *= 16.0
        result = glare.stratified_ratio_check(candidate, GROUPS, baseline, tolerance_stops=0.1, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        assert result["within_tol"] is True

    def test_broken_candidate_with_no_renders_is_not_consistent(self) -> None:
        result = glare.stratified_ratio_check([], GROUPS, stratified_fixture(), tolerance_stops=1.0, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        assert result["within_tol"] is None and result["strata_measurable"] == 0
        assert "no stratum" in result["reason"]
        assert all(p["reason"] == "absent from the candidate" for p in result["pairs"])

    def test_tolerance_rule_refuses_a_zero_floor_and_scales_the_worst_stratum(self) -> None:
        with pytest.raises(ValueError, match="zero"):
            glare.tolerance_from_floors({"a": 0.0, "b": 0.0}, 3.0)
        rule = glare.tolerance_from_floors({"a": 0.02, "b": 0.05, "c": None}, 3.0)
        assert rule["worst_stratum"] == "b" and rule["tolerance_stops"] == pytest.approx(0.15)

    @pytest.mark.skipif(not readable.is_file(SEALED_V1_1_RECORD), reason="sealed v1.1 glare record not readable from this host")
    def test_sealed_record_against_itself_has_the_shadowed_preset_unmeasurable(self) -> None:
        stats = json.loads(SEALED_V1_1_RECORD.read_text(encoding="utf-8"))["per_class"]
        result = glare.stratified_ratio_check(stats, GROUPS, stats, tolerance_stops=0.01, unlit_floor=QUANTUM, min_group_pixels=1, min_pairs_per_stratum=3)
        by = {s["stratum"]: s for s in result["strata"]}
        assert by["sunshield_backlit"]["measurable"] is False
        assert by["grazing_relief"]["measurable"] and by["mirror_specular"]["measurable"]
        assert result["within_tol"] is True
        # the release gate writes the result into the review record with a plain json.dumps
        assert json.loads(json.dumps(result)) == result


def test_bincount_class_means_match_the_mask_statistics() -> None:
    rgb, ids = synthetic_frame()
    reference = {row["class"]: row for row in glare.class_highlight_stats(rgb, ids, ID_TO_LABELS, linear_valid=True)}
    fast = {row["class"]: row for row in glare.class_means(rgb, ids, ID_TO_LABELS, linear_valid=True)}
    assert set(fast) == set(reference)
    for label, row in fast.items():
        assert row["pixels"] == reference[label]["pixels"]
        assert row["mean_display"] == pytest.approx(reference[label]["mean_display"])
        assert row["mean_linear"] == pytest.approx(reference[label]["mean_linear"])
        assert row["clipped_fraction"] == pytest.approx(reference[label]["clipped_fraction"])


def test_median_standard_error_is_seeded_zero_on_a_constant_and_refuses_one_value() -> None:
    assert glare.median_standard_error([0.2] * 8, draws=500, seed=50) == 0.0
    heavy = [3.1e-4, 2.7e-4, 2.1e-4, 1.2e-4, -2.2e-4, 5e-5, -9.1e-3, -3.6e-4]
    first = glare.median_standard_error(heavy, draws=2000, seed=50)
    assert first == glare.median_standard_error(heavy, draws=2000, seed=50)
    assert first > 0.0
    with pytest.raises(ValueError, match="two values"):
        glare.median_standard_error([0.1], draws=100, seed=50)


def test_stratum_floor_takes_the_larger_of_median_and_standard_error() -> None:
    heavy = [3.1e-4, 2.7e-4, 2.1e-4, 1.2e-4, -2.2e-4, 5e-5, -9.1e-3, -3.6e-4]
    pairs = [{"render": f"a/v{i}", "stratum": "a", "paired": True, "log2_diff": d} for i, d in enumerate(heavy)]
    pairs += [{"render": "b/v0", "stratum": "b", "paired": False, "log2_diff": None}]
    result = {"strata": [{"stratum": "a", "measurable": True, "median_log2_diff": float(np.median(heavy))}, {"stratum": "b", "measurable": False, "median_log2_diff": None}], "pairs": pairs}
    floors = glare.stratum_floors(result, draws=2000, seed=50)
    assert set(floors) == {"a"}
    assert floors["a"]["abs_median"] == pytest.approx(abs(float(np.median(heavy))))
    # one heavy view in eight leaves the median small while the median itself still moves by far more
    assert floors["a"]["bootstrap_se"] > floors["a"]["abs_median"]
    assert floors["a"]["floor"] == floors["a"]["bootstrap_se"]


def test_a_declared_baseline_makes_an_unmeasurable_glare_ratio_fail_the_gate() -> None:
    # Roman declares a package; with no lit stratum the ratio is unmeasurable and must not pass on the per-class rows alone
    assert glare.gate_verdict(full_mode=True, measurable=False, consistent=False, baseline_declared=True, per_class_recorded=True) is False
    assert glare.gate_verdict(full_mode=True, measurable=True, consistent=True, baseline_declared=True, per_class_recorded=True) is True
    assert glare.gate_verdict(full_mode=True, measurable=True, consistent=False, baseline_declared=True, per_class_recorded=True) is False
    # a first release with no ratified baseline, and the reduced test pool, record the per-class rows
    assert glare.gate_verdict(full_mode=True, measurable=False, consistent=False, baseline_declared=False, per_class_recorded=True) is True
    assert glare.gate_verdict(full_mode=False, measurable=False, consistent=False, baseline_declared=True, per_class_recorded=True) is True


def _arm(root: Path, frames: dict[str, np.ndarray]) -> Path:
    """Write one render arm: a sidecar and an rgb buffer per preset/view name."""
    for name, rgb in frames.items():
        preset, view = name.split("/")
        folder = root / preset
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / f"{view}__rgb.npy", rgb)
        (folder / f"{view}.sidecar.json").write_text(json.dumps({"buffers": {"rgb": {"path": f"{view}__rgb.npy"}}}), encoding="utf-8")
    return root


def test_frames_equal_to_the_baseline_pass_the_equivalence(tmp_path: Path) -> None:
    rgb, _ = synthetic_frame()
    frames = {"sunlit/front": rgb, "backlit/side": rgb[::-1].copy()}
    result = glare.frame_equivalence(_arm(tmp_path / "c", frames), _arm(tmp_path / "b", frames), _arm(tmp_path / "r", frames))
    assert result["within"] and result["frames"] == 2 and result["identical"] == 2 and result["candidate_max_abs"] == 0.0


def test_a_candidate_change_beyond_the_repeat_fails_the_equivalence(tmp_path: Path) -> None:
    rgb, _ = synthetic_frame()
    changed = rgb.copy()
    changed[2, 3, 0] += 1
    result = glare.frame_equivalence(_arm(tmp_path / "c", {"sunlit/front": changed}), _arm(tmp_path / "b", {"sunlit/front": rgb}), _arm(tmp_path / "r", {"sunlit/front": rgb}))
    assert not result["within"] and result["candidate_max_abs"] == 1.0 and result["repeat_max_abs"] == 0.0


def test_a_change_inside_the_repeat_noise_passes_and_a_missing_frame_fails(tmp_path: Path) -> None:
    rgb, _ = synthetic_frame()
    noisy = rgb.copy()
    noisy[2, 3, 0] += 2
    candidate = rgb.copy()
    candidate[4, 4, 1] += 1
    inside = glare.frame_equivalence(_arm(tmp_path / "c", {"sunlit/front": candidate}), _arm(tmp_path / "b", {"sunlit/front": rgb}), _arm(tmp_path / "r", {"sunlit/front": noisy}))
    assert inside["within"] and inside["identical"] == 0
    missing = glare.frame_equivalence(_arm(tmp_path / "c2", {"sunlit/front": rgb, "sunlit/back": rgb}), _arm(tmp_path / "b2", {"sunlit/front": rgb}), _arm(tmp_path / "r2", {"sunlit/front": rgb}))
    assert not missing["within"] and missing["missing"] == ["baseline:sunlit/back"]


DECLARED = {"schema": "glare-expected-change-v1", "release": "jwst_inspect_scene_v1_3", "baseline_package": "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda", "decision": "D-apmc5-151", "reason": "measured families", "changed_classes": ["thermal_blanket", "star_tracker"]}
MEASURED = {"within_tol": False, "log2_error": 1.7, "worst_stratum": "mirror_specular", "repeat_noise": {"within_tol": True, "log2_error": 0.02}}


def _change(declared=DECLARED, ratio=MEASURED, foreign=0):
    return glare.expected_change(declared, release="jwst_inspect_scene_v1_3", baseline_package=Path(DECLARED["baseline_package"]), groups=["primary_mirror_segment", "thermal_blanket", "spacecraft_bus"], ratio=ratio, foreign_frames=foreign)


def test_a_declared_change_accounts_for_a_measured_shift() -> None:
    result = _change()
    assert result["accepted"] and result["classes_in_ratio"] == ["thermal_blanket"] and result["measured_log2_shift"] == 1.7


@pytest.mark.parametrize("edit, fragment", [
    ({"release": "jwst_inspect_scene_v1_2"}, "names release"),
    ({"baseline_package": "/elsewhere.usda"}, "names baseline"),
    ({"decision": ""}, "cites no decision"),
    ({"changed_classes": ["star_tracker"]}, "is in the ratio's groups"),
    ({"schema": "other"}, "schema"),
])
def test_a_record_that_does_not_fit_is_refused(edit: dict, fragment: str) -> None:
    result = _change({**DECLARED, **edit})
    assert not result["accepted"] and any(fragment in problem for problem in result["problems"])


def test_a_noisy_or_unmeasured_instrument_or_foreign_frames_refuse_the_change() -> None:
    assert not _change(ratio={**MEASURED, "repeat_noise": {"within_tol": False}})["accepted"]
    assert not _change(ratio={**MEASURED, "within_tol": None})["accepted"]
    assert not _change(foreign=2)["accepted"]
