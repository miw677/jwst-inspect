"""Earth geopotential perturbations in SI units with explicit normalization."""

import json
from pathlib import Path

import numpy as np
from scipy import special

from .common import knob


class EarthHarmonics:
    def __init__(self, root, degree=None):
        root = Path(root) / "inputs/gravity"
        self.metadata = json.loads((root / "egm96.json").read_text())
        self.degree = knob("OBS_EARTH_GRAVITY_DEGREE", 30) if degree is None else degree
        if not 2 <= self.degree <= self.metadata["degree"]:
            raise ValueError("Earth gravity degree is outside the retained source")
        self.coefficients = np.load(root / "egm96_coefficients.npy")[:, : self.degree + 1, : self.degree + 1]
        self.gm = self.metadata["reference_gm_m3_s2"]
        self.radius = self.metadata["reference_radius_m"]
        self.n, self.m = np.meshgrid(np.arange(self.degree + 1), np.arange(self.degree + 1), indexing="ij")
        self.a = np.zeros_like(self.n, dtype=float)
        self.b = self.a.copy()
        valid = self.m < self.n - 1
        n, m = self.n[valid], self.m[valid]
        self.a[valid] = np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
        self.b[valid] = np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) / ((n - m) * (n + m) * (2 * n - 3)))
        self.fast_degree = knob("OBS_GRAVITY_FAST_LEGENDRE_MAX_DEGREE", 80)
        if self.degree <= self.fast_degree and (hasattr(special, "lpmn") or hasattr(special, "assoc_legendre_p_all")):
            valid = self.m <= self.n
            n, m = self.n[valid], self.m[valid]
            self.normalization = np.zeros_like(self.a)
            self.normalization[valid] = np.sqrt((2 - (m == 0)) * (2 * n + 1) * np.exp(special.gammaln(n - m + 1) - special.gammaln(n + m + 1))) * (-1.0) ** m

    def legendre(self, sine, cosine):
        if hasattr(self, "normalization") and cosine >= knob("OBS_GRAVITY_POLE_COSINE", 1e-6):
            if hasattr(special, "lpmn"):
                p, dp = special.lpmn(self.degree, self.degree, sine)
                p, dp = p.T, dp.T
            else:
                values = special.assoc_legendre_p_all(self.degree, self.degree, sine, diff_n=1)
                p, dp = values[:, :, : self.degree + 1]
            return p * self.normalization, dp * self.normalization * cosine
        p = np.zeros_like(self.a)
        dp = np.zeros_like(self.a)
        p[0, 0] = 1.0
        p[1, :2] = np.sqrt(3) * np.asarray([sine, cosine])
        dp[1, :2] = np.sqrt(3) * np.asarray([cosine, -sine])
        for n in range(2, self.degree + 1):
            p[n, n] = np.sqrt((2 * n + 1) / (2 * n)) * cosine * p[n - 1, n - 1]
            dp[n, n] = np.sqrt((2 * n + 1) / (2 * n)) * (-sine * p[n - 1, n - 1] + cosine * dp[n - 1, n - 1])
            p[n, n - 1] = np.sqrt(2 * n + 1) * sine * p[n - 1, n - 1]
            dp[n, n - 1] = np.sqrt(2 * n + 1) * (cosine * p[n - 1, n - 1] + sine * dp[n - 1, n - 1])
            p[n, : n - 1] = self.a[n, : n - 1] * sine * p[n - 1, : n - 1] - self.b[n, : n - 1] * p[n - 2, : n - 1]
            dp[n, : n - 1] = self.a[n, : n - 1] * (cosine * p[n - 1, : n - 1] + sine * dp[n - 1, : n - 1]) - self.b[n, : n - 1] * dp[n - 2, : n - 1]
        return p, dp

    def terms(self, position):
        position = np.asarray(position, dtype=float)
        r = np.linalg.norm(position)
        if r == 0 or not np.isfinite(position).all():
            raise ValueError("gravity requires a finite position outside Earth center")
        latitude = np.arctan2(position[2], np.hypot(*position[:2]))
        longitude = np.arctan2(position[1], position[0])
        p, dp = self.legendre(position[2] / r, np.hypot(*position[:2]) / r)
        c, s = self.coefficients
        angular = c * np.cos(self.m * longitude) + s * np.sin(self.m * longitude)
        radial = (self.radius / r) ** self.n
        return r, latitude, longitude, p, dp, angular, radial

    def potential(self, position):
        r, lat, lon, p, dp, angular, radial = self.terms(position)
        return self.gm / r * np.sum(radial * p * angular)

    def acceleration(self, position):
        r, lat, lon, p, dp, angular, radial = self.terms(position)
        cosine = np.cos(lat)
        sine = np.sin(lat)
        if abs(cosine) < knob("OBS_GRAVITY_POLE_COSINE", 1e-6):
            step = r * knob("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6)
            return np.asarray(
                [(self.potential(np.asarray(position) + axis * step) - self.potential(np.asarray(position) - axis * step)) / (2 * step) for axis in np.eye(3)]
            )
        c, s = self.coefficients
        ar = -self.gm / r**2 * np.sum((self.n + 1) * radial * p * angular)
        at = -self.gm / r**2 * np.sum(radial * dp * angular)
        ap = self.gm / r**2 / cosine * np.sum(radial * p * self.m * (-c * np.sin(self.m * lon) + s * np.cos(self.m * lon)))
        er = np.asarray([cosine * np.cos(lon), cosine * np.sin(lon), sine])
        et = np.asarray([sine * np.cos(lon), sine * np.sin(lon), -cosine])
        ep = np.asarray([-np.sin(lon), np.cos(lon), 0.0])
        return ar * er + at * et + ap * ep
