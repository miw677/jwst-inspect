"""Independent reference reflectance for the damage classes: own n,k parsing, characteristic-matrix (Abeles) optics and band projection."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

# XYZ to linear Rec.709 primaries under D65, IEC 61966-2-1
_XYZ_TO_709 = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def load_nk(path: Path, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Complex index n + ik on a wavelength grid from a refractiveindex.info document, tabulated nk or Sellmeier formula 1."""
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    lam_um = np.asarray(wavelengths_nm, dtype=float) / 1000.0
    for block in doc["DATA"]:
        kind = str(block["type"])
        if kind == "tabulated nk":
            table = np.array([[float(v) for v in line.split()[:3]] for line in str(block["data"]).strip().splitlines()])
            return np.interp(lam_um, table[:, 0], table[:, 1]) + 1j * np.interp(lam_um, table[:, 0], table[:, 2])
        if kind == "formula 1":
            c = [float(v) for v in str(block["coefficients"]).split()]
            lo, hi = (float(v) for v in str(block["wavelength_range"]).split())
            x2 = np.clip(lam_um, lo, hi) ** 2
            eps = 1.0 + c[0] + sum(c[i] * x2 / (x2 - c[i + 1] ** 2) for i in range(1, len(c) - 1, 2))
            return np.sqrt(eps).astype(complex)
    raise ValueError(f"{path} carries neither a tabulated nk block nor a formula 1 block")


def abeles_reflectance(stack: list[tuple[np.ndarray, float]], substrate: np.ndarray, wavelengths_nm: np.ndarray, theta_rad: float) -> np.ndarray:
    """Unpolarised reflectance of film layers (index, thickness nm) over a substrate in vacuum, by 2x2 characteristic matrices."""
    lam = np.asarray(wavelengths_nm, dtype=float)
    s0 = np.sin(theta_rad)
    out = []
    for pol in ("s", "p"):
        def admittance(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Macleod convention N = n - ik, so N cos(theta) takes the branch with Im <= 0
            q = np.sqrt(n**2 - s0**2 + 0j)
            q = np.where(q.imag > 0.0, -q, q)
            c = q / n
            return (q if pol == "s" else n / c), c
        eta0 = np.cos(theta_rad) + 0j if pol == "s" else (1.0 / np.cos(theta_rad) if np.cos(theta_rad) > 1e-12 else np.inf) + 0j
        m11, m12, m21, m22 = (np.ones_like(lam, dtype=complex), np.zeros_like(lam, dtype=complex), np.zeros_like(lam, dtype=complex), np.ones_like(lam, dtype=complex))
        for n, d in stack:
            n = np.conj(np.asarray(n, dtype=complex))
            eta, c = admittance(n)
            delta = 2.0 * np.pi * n * c * d / lam
            a, b, cc, dd = np.cos(delta), 1j * np.sin(delta) / eta, 1j * eta * np.sin(delta), np.cos(delta)
            m11, m12, m21, m22 = m11 * a + m12 * cc, m11 * b + m12 * dd, m21 * a + m22 * cc, m21 * b + m22 * dd
        eta_s, _ = admittance(np.conj(np.asarray(substrate, dtype=complex)))
        bb, cy = m11 + m12 * eta_s, m21 + m22 * eta_s
        if np.isinf(eta0.real):
            out.append(np.ones_like(lam))
            continue
        r = (eta0 * bb - cy) / (eta0 * bb + cy)
        out.append(np.abs(r) ** 2)
    return 0.5 * (out[0] + out[1])


def band_weights(cie_cmf: Path, cie_illuminant: Path, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Per-channel spectral weights: the principal positive lobe of each Rec.709 primary's D65-weighted sensitivity, normalised to unit area."""
    cmf = np.loadtxt(cie_cmf, delimiter=",")
    ill = np.loadtxt(cie_illuminant, delimiter=",")
    lam = np.asarray(wavelengths_nm, dtype=float)
    bars = np.stack([np.interp(lam, cmf[:, 0], cmf[:, i]) for i in (1, 2, 3)])
    sens = (_XYZ_TO_709 @ bars) * np.interp(lam, ill[:, 0], ill[:, 1])
    weights = np.zeros_like(sens)
    for ch in range(3):
        # the red sensitivity also has a secondary positive lobe in the blue; only the lobe holding the peak defines the band
        peak = int(np.argmax(sens[ch]))
        lo, hi = peak, peak
        while lo > 0 and sens[ch, lo - 1] > 0.0:
            lo -= 1
        while hi < len(lam) - 1 and sens[ch, hi + 1] > 0.0:
            hi += 1
        weights[ch, lo:hi + 1] = sens[ch, lo:hi + 1]
    return weights / weights.sum(axis=1, keepdims=True)


def band_reflectance(reflect: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Absolute per-channel reflectance as the weighted mean of the spectral reflectance; bounded by min and max of the spectrum."""
    return weights @ np.asarray(reflect, dtype=float)


def colorimetric_unclipped(reflect: np.ndarray, cie_cmf: Path, cie_illuminant: Path, wavelengths_nm: np.ndarray) -> dict[str, Any]:
    """Unclipped linear Rec.709 coordinates of a reflectance under D65, normalised to the illuminant luminance."""
    cmf = np.loadtxt(cie_cmf, delimiter=",")
    ill = np.loadtxt(cie_illuminant, delimiter=",")
    lam = np.asarray(wavelengths_nm, dtype=float)
    bars = np.stack([np.interp(lam, cmf[:, 0], cmf[:, i]) for i in (1, 2, 3)])
    power = np.interp(lam, ill[:, 0], ill[:, 1])
    xyz = (bars * power) @ np.asarray(reflect, dtype=float) / float(bars[1] @ power)
    return {"rgb": (_XYZ_TO_709 @ xyz).tolist(), "Y": float(xyz[1])}
