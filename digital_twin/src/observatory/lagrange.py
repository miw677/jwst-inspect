"""Sun-Earth L2 geometry shared by the overlay marker and the camera: the circular-restricted collinear point along the Sun-Earth line."""

import numpy as np

from .common import knob


def l2_fraction(mu_earth, mu_sun, imaginary_tolerance=None):
    """Distance of the collinear L2 point beyond Earth as a fraction of the Sun-Earth separation, the positive real root of the circular-restricted quintic."""
    mu = float(mu_earth / (mu_earth + mu_sun))
    variable = np.poly1d([1.0, 0.0])
    polynomial = (1 - mu) * variable**2 + mu * (variable + 1) ** 2 - (variable + 1 - mu) * variable**2 * (variable + 1) ** 2
    tolerance = knob("OBS_ORBIT_L2_ROOT_IMAGINARY_TOL", 1e-12) if imaginary_tolerance is None else imaginary_tolerance
    roots = [root.real for root in np.roots(polynomial) if root.real > 0 and abs(root.imag) <= tolerance]
    if not roots:
        raise ValueError("the collinear point quintic has no positive real root for this mass ratio")
    return float(min(roots))


def l2_state(states, indices, fraction):
    """Barycentric position and velocity of the circular L2 point, riding on Earth at the fixed fraction of the Sun-Earth line."""
    earth = np.asarray(states[indices["Earth"]], dtype=float)
    sun = np.asarray(states[indices["Sun"]], dtype=float)
    return earth[:6] + fraction * (earth[:6] - sun[:6])


def l2_position(states, indices, fraction):
    return l2_state(states, indices, fraction)[:3]
