"""Spectral optics for measured materials and lighting: nk parsing, normal-incidence reflectance, CIE integration to linear Rec.709 RGB, radiometric-to-photometric conversion, and dataset fetch with a manifest."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np  # spectral grids and integration
import pandas as pd  # tabulated nk and CIE data
import yaml  # refractiveindex.info document parsing

# IEC 61966-2-1 XYZ (D65 white) to linear sRGB / Rec.709 primaries; standard constants, not tunables.
XYZ_TO_LINEAR_SRGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ]
)

# SI maximum luminous efficacy of photopic vision in lm/W, fixed by the definition of the candela at 555 nm.
LUMINOUS_EFFICACY_LM_PER_W = 683.002

# Rec.709 luma weights over linear RGB, used to normalise a light colour so the intensity attribute carries all the luminance.
REC709_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])


def read_nk(path: Path, *, formula_samples: int | None = None) -> pd.DataFrame:
    """Parse a refractiveindex.info document into wavelength_um, n and k columns; a formula-1 (Sellmeier, lossless) document is tabulated at formula_samples points over its valid range when the caller asks for it."""
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    formula = next((entry for entry in document["DATA"] if entry.get("type") == "formula 1"), None)
    if formula is not None and not any("tabulated" in entry.get("type", "") for entry in document["DATA"]):
        if not formula_samples:
            raise ValueError(f"{path} is a formula-1 document; pass formula_samples to tabulate it")
        from dtlib import thinfilm

        low, high = (float(v) for v in str(formula["wavelength_range"]).split())
        grid = np.linspace(low, high, int(formula_samples))
        n = thinfilm.sellmeier_formula1([float(v) for v in str(formula["coefficients"]).split()], grid)
        return pd.DataFrame({"wavelength_um": grid, "n": n, "k": np.zeros_like(grid)})
    rows = []
    for entry in document["DATA"]:
        if "tabulated" not in entry.get("type", ""):
            continue
        for line in entry["data"].strip().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                rows.append({"wavelength_um": float(parts[0]), "n": float(parts[1]), "k": float(parts[2])})
    if not rows:
        raise ValueError(f"no tabulated nk block found in {path}")
    return pd.DataFrame(rows).sort_values("wavelength_um").reset_index(drop=True)


def reflectance_curve(table: pd.DataFrame, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Normal-incidence Fresnel reflectance from the complex index, interpolated onto the given wavelengths."""
    grid_um = np.asarray(wavelengths_nm, dtype=float) / 1000.0
    n = np.interp(grid_um, table["wavelength_um"], table["n"])
    k = np.interp(grid_um, table["wavelength_um"], table["k"])
    return ((n - 1.0) ** 2 + k**2) / ((n + 1.0) ** 2 + k**2)


def reflectance_at(table: pd.DataFrame, wavelength_nm: float) -> float:
    """Normal-incidence reflectance at one wavelength."""
    return float(reflectance_curve(table, np.array([wavelength_nm]))[0])


def load_cmf(path: Path) -> pd.DataFrame:
    """Load the headerless CIE 1931 2-degree colour matching functions CSV into wavelength_nm, xbar, ybar, zbar."""
    frame = pd.read_csv(path, header=None, names=["wavelength_nm", "xbar", "ybar", "zbar"])
    if frame.isna().any().any() or len(frame) < 2:
        raise ValueError(f"CIE colour matching file {path} did not parse into four numeric columns")
    return frame


def load_illuminant(path: Path) -> pd.DataFrame:
    """Load a headerless CIE illuminant spectral power CSV into wavelength_nm and power columns."""
    frame = pd.read_csv(path, header=None, names=["wavelength_nm", "power"])
    if frame.isna().any().any() or len(frame) < 2:
        raise ValueError(f"illuminant file {path} did not parse into two numeric columns")
    return frame


def reflectance_to_linear_rgb(table: pd.DataFrame, cmf: pd.DataFrame, illuminant: pd.DataFrame) -> dict:
    """Integrate the nk-derived reflectance against the illuminant and CMFs to a linear Rec.709 RGB triple with diagnostics."""
    low_nm = max(float(cmf["wavelength_nm"].min()), float(illuminant["wavelength_nm"].min()))
    high_nm = min(float(cmf["wavelength_nm"].max()), float(illuminant["wavelength_nm"].max()))
    if high_nm - low_nm < 100.0:
        raise ValueError(f"spectral overlap {low_nm:.1f}-{high_nm:.1f} nm is too narrow to integrate a colour")
    grid = np.arange(np.ceil(low_nm), np.floor(high_nm) + 1.0)
    # nk samples outside the table span are endpoint-clamped; the extrapolated fraction is reported so the caller can flag it.
    table_band = (float(table["wavelength_um"].min()) * 1000.0, float(table["wavelength_um"].max()) * 1000.0)
    outside = float(((grid < table_band[0]) | (grid > table_band[1])).mean())
    reflect = reflectance_curve(table, grid)
    power = np.interp(grid, illuminant["wavelength_nm"], illuminant["power"])
    bars = np.stack([np.interp(grid, cmf["wavelength_nm"], cmf[c]) for c in ("xbar", "ybar", "zbar")])
    norm = float(np.trapezoid(power * bars[1], grid))
    xyz = np.trapezoid(power * bars * reflect, grid, axis=1) / norm
    rgb = XYZ_TO_LINEAR_SRGB @ xyz
    # Out-of-gamut spectra land slightly outside [0, 1]; clip so the authored albedo never gains energy, and record how much was cut.
    return {
        "rgb_linear": tuple(float(v) for v in np.clip(rgb, 0.0, 1.0)),
        "xyz": tuple(float(v) for v in xyz),
        "band_nm": (float(grid[0]), float(grid[-1])),
        "table_band_nm": table_band,
        "extrapolated_fraction": outside,
        "samples": int(grid.size),
        "clipped_low": float(-rgb[rgb < 0.0].sum()) if (rgb < 0.0).any() else 0.0,
        "clipped_high": float((rgb[rgb > 1.0] - 1.0).sum()) if (rgb > 1.0).any() else 0.0,
    }


def irradiance_to_illuminance(spectrum: pd.DataFrame, cmf: pd.DataFrame, band_nm: tuple[float, float] | None = None) -> dict:
    """Integrate spectral irradiance in W/m^2/nm against the CIE 1931 ybar to photometric illuminance in lux, with the source colour as luma-normalised linear Rec.709 RGB."""
    low_nm = max(float(cmf["wavelength_nm"].min()), float(spectrum["wavelength_nm"].min()))
    high_nm = min(float(cmf["wavelength_nm"].max()), float(spectrum["wavelength_nm"].max()))
    if band_nm is not None:
        low_nm, high_nm = max(low_nm, float(band_nm[0])), min(high_nm, float(band_nm[1]))
    if high_nm - low_nm < 100.0:
        raise ValueError(f"spectral overlap {low_nm:.1f}-{high_nm:.1f} nm is too narrow to integrate an illuminance")
    grid = np.arange(np.ceil(low_nm), np.floor(high_nm) + 1.0)
    power = np.interp(grid, spectrum["wavelength_nm"], spectrum["irradiance_w_m2_nm"])
    bars = np.stack([np.interp(grid, cmf["wavelength_nm"], cmf[c]) for c in ("xbar", "ybar", "zbar")])
    xyz = np.trapezoid(power * bars, grid, axis=1)
    if xyz[1] <= 0.0:
        raise ValueError(f"integrated luminance is non-positive over {grid[0]:.0f}-{grid[-1]:.0f} nm; the spectrum carries no photometric power")
    illuminance_lux = LUMINOUS_EFFICACY_LM_PER_W * float(xyz[1])
    # The colour rides on the light's color attribute at luma 1 so intensity alone carries the photometric value; out-of-gamut residue is clipped and reported.
    rgb = XYZ_TO_LINEAR_SRGB @ (xyz / xyz[1])
    clipped = float(-rgb[rgb < 0.0].sum()) if (rgb < 0.0).any() else 0.0
    rgb = np.clip(rgb, 0.0, None)
    rgb = rgb / float(REC709_LUMA_WEIGHTS @ rgb)
    return {
        "illuminance_lux": illuminance_lux,
        "band_irradiance_w_m2": float(np.trapezoid(power, grid)),
        "rgb_linear_luma1": tuple(float(v) for v in rgb),
        "chromaticity_xy": (float(xyz[0] / xyz.sum()), float(xyz[1] / xyz.sum())),
        "band_nm": (float(grid[0]), float(grid[-1])),
        "samples": int(grid.size),
        "clipped_negative": clipped,
    }


def fetch(url: str, dest: Path, manifest: Path) -> dict:
    """Download a dataset once into a team cache, record url, sha256, size and retrieved-at in the manifest, and print hit or miss."""
    dest = Path(dest)
    manifest = Path(manifest)
    entries = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if dest.exists() and dest.name in entries:
        entry = entries[dest.name]
        age_h = (time.time() - dest.stat().st_mtime) / 3600.0
        print(f"cache hit {dest} retrieved_at={entry['retrieved_at_utc']} age={age_h:.1f}h sha256={entry['sha256'][:16]}")
        return entry
    print(f"cache miss, downloading {url} at {datetime.now(UTC).isoformat()}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=float(os.environ.get("DT_FETCH_TIMEOUT_S", "60"))) as response:
        tmp.write_bytes(response.read())
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(dest)
    entry = {"url": url, "sha256": digest, "bytes": dest.stat().st_size, "retrieved_at_utc": datetime.now(UTC).isoformat()}
    entries[dest.name] = entry
    tmp_manifest = manifest.with_suffix(".tmp")
    tmp_manifest.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(manifest)
    print(f"downloaded {dest} bytes={entry['bytes']} sha256={digest[:16]} manifest={manifest}")
    return entry
