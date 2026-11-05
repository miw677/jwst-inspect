"""Cell-grid colour maps: geometry at physical scale, tiling, and the specification's refusal of an incomplete grid."""

from __future__ import annotations

import numpy as np
import pytest

from dtlib import appearance_author, appearance_spec
from dtlib import surface_detail as sd

CELL, GAP = (0.011, 0.0058, 0.0033), (0.623, 0.085, 0.028)


def family(**detail):
    base = {"kind": "cell_grid", "gap_colour": list(GAP), "cell_size_m": [0.080, 0.040], "gap_m": [0.0022, 0.0009], "corner_clip_m": 0.007}
    base.update(detail)
    return appearance_spec.ResolvedFamily(name="solar_cells", layer="bus_surface_v1.usda", optics="declared_colour", parameters={"colour": list(CELL)}, metallic=0.0, roughness=0.05, thin_walled=False, detail=base, evidence=[])


def test_the_gap_share_matches_the_cell_geometry():
    rgb = sd.cell_grid_colour(840, pitch_px=(84.0, 44.0), cell_px=(80.0, 40.0), clip_px=0.0, cell_rgb=CELL, gap_rgb=GAP)
    gap = (rgb[..., 0] > 128).mean()
    assert gap == pytest.approx(1.0 - (80 * 40) / (84 * 44), abs=0.01)


def test_the_cropped_long_side_alternates_by_row():
    rgb = sd.cell_grid_colour(168, pitch_px=(84.0, 44.0), cell_px=(80.0, 40.0), clip_px=10.0, cell_rgb=CELL, gap_rgb=GAP, supersample=1)
    gap = rgb[..., 0] > 128
    # rows are spans along u (columns of the image): the first crops its v=0 side, the next its v=cell side
    assert gap[1, 1] and not gap[38, 1]
    assert gap[38, 85] and not gap[1, 85]


def test_cropped_corners_add_gap_colour():
    plain = sd.cell_grid_colour(840, pitch_px=(84.0, 44.0), cell_px=(80.0, 40.0), clip_px=0.0, cell_rgb=CELL, gap_rgb=GAP)
    cropped = sd.cell_grid_colour(840, pitch_px=(84.0, 44.0), cell_px=(80.0, 40.0), clip_px=7.0, cell_rgb=CELL, gap_rgb=GAP)
    assert (cropped[..., 0] > 128).mean() > (plain[..., 0] > 128).mean()


def test_the_map_tiles_keeps_the_gaps_and_nudges_the_cells(tmp_path):
    grid = appearance_author.grid_colour_map(family(), out_dir=tmp_path, size=1024, metres_per_texture_unit=1.0)
    assert grid.parameters["cells_per_tile"] == [12, 24]
    assert grid.parameters["gap_m"] == [0.0022, 0.0009]
    assert all(abs(f) < 0.03 for f in grid.parameters["cell_change_fraction"])
    # generated over two tiles with the same pitch, each quarter repeats the first: the tile wraps without a seam
    pitch = (1024 / 12, 1024 / 24)
    double = sd.cell_grid_colour(2048, pitch_px=pitch, cell_px=(1024 / 12 - 2.25, 1024 / 24 - 0.92), clip_px=0.007 * 1024, cell_rgb=CELL, gap_rgb=GAP)
    first = double[:1024, :1024]
    assert (first != double[:1024, 1024:]).any(axis=-1).mean() < 1e-3
    assert (first != double[1024:, :1024]).any(axis=-1).mean() < 1e-3
    assert grid.mean_linear[0] > grid.mean_linear[1] > grid.mean_linear[2]


def test_an_odd_column_count_is_made_even(tmp_path):
    # a 0.0747 m pitch would round to 13 rows, which cannot wrap alternating cropped sides
    grid = appearance_author.grid_colour_map(family(cell_size_m=[0.0725, 0.040]), out_dir=tmp_path, size=1024, metres_per_texture_unit=1.0)
    assert grid.parameters["cells_per_tile"][0] % 2 == 0


def test_a_cell_larger_than_its_pitch_is_refused():
    with pytest.raises(ValueError, match="inside their pitch"):
        sd.cell_grid_colour(64, pitch_px=(10.0, 10.0), cell_px=(12.0, 8.0), clip_px=0.0, cell_rgb=CELL, gap_rgb=GAP)


def test_a_grid_without_its_gap_colour_is_refused():
    spec = {"schema": 2, "sources": {}, "layers": {"bus_surface_v1.usda": {"slot": "body"}}, "bindings": [], "families": {"solar_cells": {
        "layer": "bus_surface_v1.usda", "optics": "declared_colour", "colour": {"value": list(CELL), "basis": "derived"},
        "metallic": {"value": 0.0, "basis": "design_assumption"}, "roughness": {"value": 0.05, "basis": "design_assumption"}, "evidence": [],
        "detail": {"kind": "cell_grid", "cell_size_m": {"value": [0.08, 0.04], "basis": "design_assumption"}, "gap_m": {"value": 0.004, "basis": "derived"}, "corner_clip_m": {"value": 0.007, "basis": "design_assumption"}},
    }}}
    problems = appearance_spec.validate(spec)
    assert any("lacks gap_colour" in p for p in problems)
    assert any("gap_m must be a pair" in p for p in problems)
