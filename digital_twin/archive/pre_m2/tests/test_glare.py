"""Tests for the glare consistency measurement: per-class statistics on synthetic masks, the reflectance ratio check, and the review record."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dtlib import glare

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
