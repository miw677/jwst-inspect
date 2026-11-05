"""Tests for dtlib.dimensions: component gathering, the three measure types, deviation scoring and the best-fit scale."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, Vt

from dtlib import dimensions

BASE = {"units": "m", "frame": "stage world axes, Z up", "published_state": "deployed", "model_state": "deployed", "source_url": "https://example.test", "source_quote": "quoted", "retrieved_at_utc": "2026-08-20T00:00:00Z"}


def _box(stage: Usd.Stage, path: str, *, size: tuple[float, float, float], origin: tuple[float, float, float] = (0, 0, 0)) -> None:
    """An axis-aligned box mesh whose AABB is exactly origin..origin+size."""
    sx, sy, sz = size
    ox, oy, oz = origin
    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = [(x, y, z) for z in (oz, oz + sz) for y in (oy, oy + sy) for x in (ox, ox + sx)]
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in corners]))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4]))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 3, 2]))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(ox, oy, oz), Gf.Vec3f(ox + sx, oy + sy, oz + sz)]))


@pytest.fixture()
def stage(tmp_path: Path) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Wing")
    _box(stage, "/World/Wing/A", size=(6.0, 2.0, 0.5))
    _box(stage, "/World/Wing/B", size=(6.0, 2.0, 0.5), origin=(0, 2.5, 0))
    UsdGeom.Xform.Define(stage, "/World/Tower")
    _box(stage, "/World/Tower/Mast", size=(1.0, 1.0, 10.0))
    return stage


@pytest.fixture()
def cache() -> UsdGeom.BBoxCache:
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])


ROOTS = {"wing": "/World/Wing", "tower": "/World/Tower"}


class TestMeasureReference:
    def test_extent_rank_whole_measures_the_union_box(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 6.0, "component": "wing", "measure": "extent_rank", "statistic": "whole", "axis_rank": 0}
        row, segments = dimensions.measure_reference(stage, "wing_length_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)
        assert row["measured_m"] == pytest.approx(6.0)
        assert row["axis"] == "X"
        assert row["within_tolerance"] is True
        assert len(segments) == 1 and segments[0]["role"] == "extent"

    def test_axis_extent_measures_the_declared_world_axis(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 10.0, "component": "tower", "measure": "axis_extent", "axis": "Z"}
        row, segments = dimensions.measure_reference(stage, "tower_height_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)
        assert row["measured_m"] == pytest.approx(10.0)
        assert row["axis"] == "Z"
        points = np.asarray(segments[0]["points"])
        assert np.linalg.norm(points[1] - points[0]) == pytest.approx(10.0)

    def test_median_member_takes_the_per_member_rank(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 2.0, "component": "wing", "measure": "extent_rank", "statistic": "median_member", "axis_rank": 1}
        row, _ = dimensions.measure_reference(stage, "wing_member_width_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)
        assert row["measured_m"] == pytest.approx(2.0)
        assert row["within_tolerance"] is True

    def test_bracket_passes_when_expected_lies_between_the_ranks(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 5.0, "component": "wing", "measure": "bracket", "bracket": {"lower_rank": 1, "upper_rank": 0}}
        row, segments = dimensions.measure_reference(stage, "wing_effective_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)
        assert row["measured_low_m"] == pytest.approx(4.5)
        assert row["measured_high_m"] == pytest.approx(6.0)
        assert row["within_tolerance"] is True
        assert {s["role"] for s in segments} == {"bracket_low", "bracket_high"}

    def test_a_deviation_scores_against_expected_not_published(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 8.0, "component": "tower", "measure": "axis_extent", "axis": "Z", "model_deviation": {"expected_m": 10.0, "measured_on": "test", "explanation": "the tower is deployed while the published figure is stowed"}}
        row, _ = dimensions.measure_reference(stage, "tower_height_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)
        assert row["deviation_explained"] is True
        assert row["ratio_published"] == pytest.approx(1.25)
        assert row["ratio_expected"] == pytest.approx(1.0)
        assert row["within_tolerance"] is True

    def test_a_deviation_without_explanation_is_refused(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 8.0, "component": "tower", "measure": "axis_extent", "axis": "Z", "model_deviation": {"expected_m": 10.0}}
        with pytest.raises(ValueError, match="model_deviation"):
            dimensions.measure_reference(stage, "tower_height_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)

    def test_missing_v2_fields_are_refused(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        with pytest.raises(ValueError, match="missing the v2 fields"):
            dimensions.measure_reference(stage, "bad", {"value": 1.0, "component": "wing", "measure": "extent_rank"}, roots=ROOTS, bbox_cache=cache, tolerance=0.02)

    def test_an_unknown_measure_is_refused(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        with pytest.raises(ValueError, match="not one of"):
            dimensions.measure_reference(stage, "bad", {**BASE, "value": 1.0, "component": "wing", "measure": "volume"}, roots=ROOTS, bbox_cache=cache, tolerance=0.02)

    def test_an_absent_component_reports_no_members_and_fails_tolerance(self, stage: Usd.Stage, cache: UsdGeom.BBoxCache) -> None:
        spec = {**BASE, "value": 1.0, "component": "antenna", "measure": "extent_rank", "statistic": "whole", "axis_rank": 0}
        row, segments = dimensions.measure_reference(stage, "antenna_m", spec, roots=ROOTS, bbox_cache=cache, tolerance=0.02)
        assert row["members"] == 0
        assert row["within_tolerance"] is False
        assert segments == []


class TestMeasureAll:
    def test_every_reference_returns_a_row_and_its_segments(self, stage: Usd.Stage) -> None:
        references = {
            "wing_length_m": {**BASE, "value": 6.0, "component": "wing", "measure": "extent_rank", "statistic": "whole", "axis_rank": 0},
            "tower_height_m": {**BASE, "value": 10.0, "component": "tower", "measure": "axis_extent", "axis": "Z"},
        }
        rows, segments = dimensions.measure_all(stage, references, roots=ROOTS, tolerance=0.02)
        assert [row["reference"] for row in rows] == list(references)
        assert all(row["within_tolerance"] for row in rows)
        assert set(segments) == set(references)


class TestBestFitScale:
    def test_the_scale_is_the_geometric_mean_over_undeviated_extents(self) -> None:
        rows = [
            {"measure": "extent_rank", "deviation_explained": False, "ratio_published": 2.0},
            {"measure": "extent_rank", "deviation_explained": False, "ratio_published": 0.5},
            {"measure": "bracket", "deviation_explained": False, "ratio_published": 9.0},
            {"measure": "axis_extent", "deviation_explained": True, "ratio_published": 9.0},
        ]
        assert dimensions.best_fit_scale(rows) == pytest.approx(1.0)

    def test_no_usable_rows_returns_nan(self) -> None:
        assert np.isnan(dimensions.best_fit_scale([{"measure": "bracket", "deviation_explained": False, "ratio_published": 1.0}]))
