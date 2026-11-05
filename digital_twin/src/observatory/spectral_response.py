"""Integrate a resolved spectrum without dropping its native wavelength samples."""

import numpy as np
from scipy.optimize import brentq

from .common import knob


def vacuum_to_air(wavelength_nm, configuration):
    wavelength = np.asarray(wavelength_nm, dtype=float)
    data = configuration["standard_air"]
    inverse_squared = (data["nanometres_per_micrometre"] / wavelength) ** 2
    index = 1 + data["scale"] * (data["constant"] + sum(numerator / (denominator - inverse_squared) for numerator, denominator in data["terms"]))
    return wavelength / index


def air_to_vacuum(wavelength_nm, configuration):
    return np.array(
        [
            brentq(
                lambda value: vacuum_to_air(value, configuration) - wavelength,
                wavelength,
                wavelength * knob("OBS_SPECTRAL_AIR_BRACKET_FACTOR", 1.001),
                xtol=knob("OBS_SPECTRAL_WAVELENGTH_TOL_NM", 1e-10),
            )
            for wavelength in np.asarray(wavelength_nm)
        ]
    )


def product_integral(grid, first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.ndim == 1:
        first = first[:, None]
    if second.ndim == 1:
        second = second[:, None]
    width = np.diff(grid)[:, None]
    return np.sum(width * ((2 * first[:-1] + first[1:]) * second[:-1] + (first[:-1] + 2 * first[1:]) * second[1:]) / 6, axis=0)


def response_grid(spectrum_wavelength, observer_air_wavelength, configuration, extra_knots=()):
    observer_vacuum = air_to_vacuum(observer_air_wavelength, configuration)
    native = np.asarray(spectrum_wavelength)
    if native[0] > observer_vacuum[0] or native[-1] < observer_vacuum[-1]:
        raise ValueError("source spectrum does not cover the full observer response")
    extra = np.asarray(extra_knots, dtype=float)
    grid = np.unique(
        np.r_[
            native[(native >= observer_vacuum[0]) & (native <= observer_vacuum[-1])],
            observer_vacuum,
            extra[(extra >= observer_vacuum[0]) & (extra <= observer_vacuum[-1])],
        ]
    )
    return grid, observer_vacuum
