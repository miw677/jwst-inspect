"""Kernel-scale low-pass filter for SPH relief fields before displacement."""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os

import numpy as np


def knob_float(name: str, default: float) -> float:
    """Read a float knob from the environment with a documented default."""
    return float(os.environ.get(name, default))


def cutoff_h() -> float:
    """The relief cutoff in smoothing lengths; the default is the band edge below which the CP1b test crater's relief changed between 35 and 25 nm by more than its rim height did."""
    return knob_float("DT_RELIEF_CUTOFF_H", 2.0)


def relief_effect(before, after, extent: float, cell: float) -> dict:
    """Depth and rim height of the azimuthal-mean profile before and after the filter, from the same crater metrics the run table uses."""
    from dtlib import sph_crater as sc

    out = {}
    for name, height in (("before", before), ("after", after)):
        r, profile = sc.radial_profile(np.asarray(height, dtype=np.float64), extent, cell, int(extent / cell))
        out[name] = sc.crater_metrics(np.asarray(r), np.asarray(profile), ref=0.0, interpolate=True)
    for key in ("depth", "rim_height", "rim_diameter"):
        out[f"{key}_change_frac"] = float((out["after"][key] - out["before"][key]) / out["before"][key])
    return out


def _highpass_rms(height, sigma_cells, gaussian_filter, xp) -> float:
    """RMS of the height minus its Gaussian low-pass at the given width."""
    low = gaussian_filter(height, sigma_cells, mode="nearest")
    return float(xp.sqrt(xp.mean((height - low) ** 2)))


def apply_relief_filter(field, scenario: dict):
    """Remove SPH kernel-scale noise below a cutoff of DT_RELIEF_CUTOFF_H smoothing lengths."""
    try:
        import cupy as xp
        from cupyx.scipy.ndimage import gaussian_filter
        device = "cuda"
    except ImportError as exc:
        raise RuntimeError(f"relief filter needs cupy on the granted device: {exc}") from exc
    raw = np.ascontiguousarray(np.asarray(field.height_m, dtype=np.float64))
    raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
    sml_factor = float(scenario["sml_factor"])
    h_m = sml_factor * float(scenario["dx"])
    cutoff_m = cutoff_h() * h_m
    # Gaussian whose transfer function is one half at the cutoff wavelength
    sigma_m = cutoff_m * math.sqrt(math.log(2.0) / 2.0) / math.pi
    sigma_cells = sigma_m / float(field.cell_m)
    height = xp.asarray(raw)
    filtered = gaussian_filter(height, sigma_cells, mode="nearest")
    removed = height - filtered
    before = _highpass_rms(height, sigma_cells, gaussian_filter, xp)
    after = _highpass_rms(filtered, sigma_cells, gaussian_filter, xp)
    out = xp.asnumpy(filtered).astype(np.asarray(field.height_m).dtype)
    record = {
        "method": "gaussian_low_pass_half_power_at_cutoff",
        "device": device,
        "raw_height_sha256": raw_sha,
        "filtered_height_sha256": hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest(),
        "sml_factor": sml_factor,
        "h_m": h_m,
        "cutoff_h": cutoff_h(),
        "cutoff_m": cutoff_m,
        "sigma_m": sigma_m,
        "sigma_cells": sigma_cells,
        "removed_rms_m": float(xp.sqrt(xp.mean(removed ** 2))),
        "removed_peak_m": float(xp.max(xp.abs(removed))),
        "highpass_rms_before_m": before,
        "highpass_rms_after_m": after,
        "cell_m": float(field.cell_m),
        "transfer_at_wavelength": "2 ** -((cutoff_m / wavelength) ** 2)",
        "note": "the CP1b rim lies inside the uniform-resolution region of the run, so the removed band is SPH kernel and particle-disorder noise rather than a refinement boundary",
        "diagnosis_inputs": {key: scenario[key] for key in ("dx", "r_fine", "radius") if key in scenario},
    }
    provenance = dict(field.provenance)
    provenance["relief_filter"] = record
    return dataclasses.replace(field, height_m=out, provenance=provenance), record
