"""Normal-incidence reflectance of a metal mirror under a dielectric overcoat by the transfer-matrix method, with refractiveindex.info formula and table parsing and CIE integration of an arbitrary reflectance curve."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dtlib.spectral import XYZ_TO_LINEAR_SRGB

try:
    import cupy as _cupy
except ImportError:
    _cupy = None


def array_module(device: bool) -> Any:
    """CuPy when the device is requested and importable, else NumPy; a requested device that is absent is an error."""
    if not device:
        return np
    if _cupy is None:
        raise RuntimeError("device requested but CuPy is not importable in this environment")
    return _cupy


def read_index(path: Path) -> dict[str, Any]:
    """Parse a refractiveindex.info document into a tabulated nk frame or a formula-1 (Sellmeier) coefficient set with its range."""
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    blocks = document.get("DATA") or []
    rows, formula = [], None
    for block in blocks:
        kind = str(block.get("type", ""))
        if kind.startswith("tabulated"):
            columns = 3 if kind.endswith("nk") else 2
            for line in str(block["data"]).strip().splitlines():
                parts = line.split()
                if len(parts) >= columns:
                    rows.append({"wavelength_um": float(parts[0]), "n": float(parts[1]), "k": float(parts[2]) if columns == 3 else 0.0})
        elif kind == "formula 1":
            coefficients = [float(v) for v in str(block["coefficients"]).split()]
            low, high = (float(v) for v in str(block["wavelength_range"]).split())
            formula = {"type": "formula 1", "coefficients": coefficients, "range_um": (low, high)}
    if rows:
        return {"type": "tabulated", "table": pd.DataFrame(rows).sort_values("wavelength_um").reset_index(drop=True)}
    if formula is not None:
        return formula
    raise ValueError(f"{path} carries neither a tabulated nk block nor a formula 1 block")


def sellmeier_formula1(coefficients: list[float], wavelength_um: np.ndarray) -> np.ndarray:
    """refractiveindex.info formula 1: n^2 - 1 = C0 + sum Ci lambda^2 / (lambda^2 - C(i+1)^2) over coefficient pairs."""
    if len(coefficients) < 3 or (len(coefficients) - 1) % 2:
        raise ValueError(f"formula 1 needs C0 then coefficient pairs, got {len(coefficients)} values")
    lam2 = np.asarray(wavelength_um, dtype=float) ** 2
    total = np.full_like(lam2, coefficients[0])
    for index in range(1, len(coefficients), 2):
        total = total + coefficients[index] * lam2 / (lam2 - coefficients[index + 1] ** 2)
    return np.sqrt(1.0 + total)


def complex_index(index: dict[str, Any], wavelengths_nm: np.ndarray) -> tuple[np.ndarray, float]:
    """The complex index n + ik on the grid, and the fraction of the grid outside the source's measured span."""
    grid_um = np.asarray(wavelengths_nm, dtype=float) / 1000.0
    if index["type"] == "tabulated":
        table = index["table"]
        low, high = float(table["wavelength_um"].min()), float(table["wavelength_um"].max())
        n = np.interp(grid_um, table["wavelength_um"], table["n"])
        k = np.interp(grid_um, table["wavelength_um"], table["k"])
    else:
        low, high = index["range_um"]
        n = sellmeier_formula1(index["coefficients"], np.clip(grid_um, low, high))
        k = np.zeros_like(n)
    outside = float(((grid_um < low) | (grid_um > high)).mean())
    return n + 1j * k, outside


def overcoated_reflectance(metal: np.ndarray, film: np.ndarray, thickness_nm: float, wavelengths_nm: np.ndarray, *, ambient: float = 1.0, device: bool = False) -> np.ndarray:
    """Reflectance of a half-space metal under one film at normal incidence: r = (r01 + r12 e^{2i delta}) / (1 + r01 r12 e^{2i delta})."""
    if thickness_nm < 0.0:
        raise ValueError(f"film thickness must be non-negative, got {thickness_nm}")
    xp = array_module(device)
    n2 = xp.asarray(metal, dtype=complex)
    n1 = xp.asarray(film, dtype=complex)
    lam = xp.asarray(wavelengths_nm, dtype=float)
    r01 = (ambient - n1) / (ambient + n1)
    r12 = (n1 - n2) / (n1 + n2)
    phase = xp.exp(2j * (2.0 * xp.pi * n1 * thickness_nm / lam))
    r = (r01 + r12 * phase) / (1.0 + r01 * r12 * phase)
    reflect = xp.abs(r) ** 2
    return reflect.get() if xp is not np else reflect


def covered_reflectance(metal: np.ndarray, cover: np.ndarray, cover_thickness_um: float, wavelengths_nm: np.ndarray, *, ambient: float = 1.0) -> np.ndarray:
    """Reflectance of a metal behind a transparent cover far thicker than the coherence length, summed in intensity: R = R01 + (1 - R01)^2 R12 t^2 / (1 - R01 R12 t^2)."""
    if cover_thickness_um <= 0.0:
        raise ValueError(f"cover thickness must be positive, got {cover_thickness_um}")
    n1 = np.asarray(cover, dtype=complex)
    n2 = np.asarray(metal, dtype=complex)
    lam = np.asarray(wavelengths_nm, dtype=float)
    r01 = np.abs((ambient - n1) / (ambient + n1)) ** 2
    r12 = np.abs((n1 - n2) / (n1 + n2)) ** 2
    # single-pass internal transmittance of the cover from its extinction coefficient
    t = np.exp(-4.0 * np.pi * np.imag(n1) * float(cover_thickness_um) * 1000.0 / lam)
    return r01 + (1.0 - r01) ** 2 * r12 * t**2 / (1.0 - r01 * r12 * t**2)


def film_transmission(metal: np.ndarray, thickness_nm: float, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Single-pass intensity transmission exp(-4 pi k d / lambda) through a metal layer, the check that a finite metal is optically a half-space."""
    k = np.imag(np.asarray(metal, dtype=complex))
    return np.exp(-4.0 * np.pi * k * float(thickness_nm) / np.asarray(wavelengths_nm, dtype=float))


def curve_to_linear_rgb(wavelengths_nm: np.ndarray, reflect: np.ndarray, cmf: pd.DataFrame, illuminant: pd.DataFrame) -> dict[str, Any]:
    """Integrate a reflectance curve against the illuminant and CMFs to linear Rec.709 RGB, clipping and reporting out-of-gamut residue."""
    grid = np.asarray(wavelengths_nm, dtype=float)
    power = np.interp(grid, illuminant["wavelength_nm"], illuminant["power"])
    bars = np.stack([np.interp(grid, cmf["wavelength_nm"], cmf[c]) for c in ("xbar", "ybar", "zbar")])
    norm = float(np.trapezoid(power * bars[1], grid))
    xyz = np.trapezoid(power * bars * np.asarray(reflect, dtype=float), grid, axis=1) / norm
    rgb = XYZ_TO_LINEAR_SRGB @ xyz
    return {
        "rgb_linear": tuple(float(v) for v in np.clip(rgb, 0.0, 1.0)),
        "xyz": tuple(float(v) for v in xyz),
        "luminous_reflectance": float(xyz[1]),
        "clipped_low": float(-rgb[rgb < 0.0].sum()) if (rgb < 0.0).any() else 0.0,
        "clipped_high": float((rgb[rgb > 1.0] - 1.0).sum()) if (rgb > 1.0).any() else 0.0,
    }


def integration_grid(cmf: pd.DataFrame, illuminant: pd.DataFrame) -> np.ndarray:
    """The 1 nm grid over the overlap of the colour matching functions and the illuminant."""
    low = max(float(cmf["wavelength_nm"].min()), float(illuminant["wavelength_nm"].min()))
    high = min(float(cmf["wavelength_nm"].max()), float(illuminant["wavelength_nm"].max()))
    if high - low < 100.0:
        raise ValueError(f"spectral overlap {low:.1f}-{high:.1f} nm is too narrow to integrate a colour")
    return np.arange(np.ceil(low), np.floor(high) + 1.0)
