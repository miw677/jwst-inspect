"""Tests for the overcoated mirror reflectance: closed-form thin-film cases, refractiveindex.info parsing, and CIE integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dtlib import spectral, thinfilm

CIE_DIR = Path(__file__).resolve().parents[1] / "data" / "cie"


def test_zero_thickness_is_the_bare_fresnel_reflectance() -> None:
    table = pd.DataFrame({"wavelength_um": [0.4, 0.5, 0.6, 0.7], "n": [1.5, 0.9, 0.3, 0.15], "k": [1.9, 1.8, 3.0, 4.0]})
    grid = np.array([400.0, 500.0, 600.0, 700.0])
    metal, outside = thinfilm.complex_index({"type": "tabulated", "table": table}, grid)
    assert outside == 0.0
    coated = thinfilm.overcoated_reflectance(metal, np.full(grid.shape, 1.46 + 0j), 0.0, grid)
    assert np.allclose(coated, spectral.reflectance_curve(table, grid))


def test_quarter_wave_layer_matches_the_closed_form() -> None:
    n1, ns, lam = 1.38, 1.52, 550.0
    grid = np.array([lam])
    reflect = thinfilm.overcoated_reflectance(np.array([ns + 0j]), np.array([n1 + 0j]), lam / (4.0 * n1), grid)
    expected = ((ns - n1**2) / (ns + n1**2)) ** 2
    assert reflect[0] == pytest.approx(expected, rel=1e-9)


def test_half_wave_layer_is_absent() -> None:
    n1, ns, lam = 2.1, 1.52, 600.0
    grid = np.array([lam])
    reflect = thinfilm.overcoated_reflectance(np.array([ns + 0j]), np.array([n1 + 0j]), lam / (2.0 * n1), grid)
    assert reflect[0] == pytest.approx(((ns - 1.0) / (ns + 1.0)) ** 2, rel=1e-9)


def test_negative_thickness_is_refused() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        thinfilm.overcoated_reflectance(np.array([1.5 + 0j]), np.array([1.4 + 0j]), -1.0, np.array([500.0]))


def test_sellmeier_single_pole_at_zero_gives_root_two() -> None:
    assert np.allclose(thinfilm.sellmeier_formula1([0.0, 1.0, 0.0], np.array([0.5, 1.0])), np.sqrt(2.0))


def test_read_index_parses_formula_and_table(tmp_path: Path) -> None:
    formula = tmp_path / "f.yml"
    formula.write_text("DATA:\n  - type: formula 1\n    wavelength_range: 0.21 6.7\n    coefficients: 0 1.0 0.0\n", encoding="utf-8")
    table = tmp_path / "t.yml"
    table.write_text("DATA:\n  - type: tabulated nk\n    data: |\n        0.4 1.2 2.0\n        0.8 0.2 5.0\n", encoding="utf-8")
    parsed_formula = thinfilm.read_index(formula)
    parsed_table = thinfilm.read_index(table)
    assert parsed_formula["type"] == "formula 1" and parsed_formula["range_um"] == (0.21, 6.7)
    assert parsed_table["type"] == "tabulated" and len(parsed_table["table"]) == 2
    index, outside = thinfilm.complex_index(parsed_table, np.array([300.0, 600.0]))
    assert outside == 0.5 and index[1] == pytest.approx(0.7 + 3.5j)


def test_film_transmission_follows_the_absorption_length() -> None:
    assert thinfilm.film_transmission(np.array([1.0 + 2.0j]), 100.0, np.array([500.0]))[0] == pytest.approx(np.exp(-4.0 * np.pi * 2.0 * 100.0 / 500.0))


@pytest.mark.skipif(not (CIE_DIR / "CIE_xyz_1931_2deg.csv").is_file() or not (CIE_DIR / "CIE_std_illum_D65.csv").is_file(), reason="CIE tables not present in the package data directory")
def test_unit_reflectance_under_d65_is_white() -> None:
    cmf = spectral.load_cmf(CIE_DIR / "CIE_xyz_1931_2deg.csv")
    illuminant = spectral.load_illuminant(CIE_DIR / "CIE_std_illum_D65.csv")
    grid = thinfilm.integration_grid(cmf, illuminant)
    colour = thinfilm.curve_to_linear_rgb(grid, np.ones_like(grid), cmf, illuminant)
    assert colour["luminous_reflectance"] == pytest.approx(1.0)
    assert np.allclose(colour["rgb_linear"], (1.0, 1.0, 1.0), atol=0.01)
