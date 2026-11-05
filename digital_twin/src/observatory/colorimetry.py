"""Integrate retained spectra into absolute photopic tristimulus values."""

import json

import numpy as np

from .common import input_directory, sha256
from .layout import package_root


class Colorimetry:
    def __init__(self, root):
        self.config = json.loads((package_root() / "config/observatory/radiometry.json").read_text())
        directory = input_directory(root, "sky") / "colorimetry"
        self.source = directory / "CIE_xyz_1931_2deg.csv"
        metadata = json.loads((directory / "CIE_xyz_1931_2deg.csv_metadata.json").read_text())
        digest = next(row["checksum"] for row in metadata["checksums"] if row["hashMethod"] == "sha256")
        if sha256(self.source) != digest:
            raise ValueError("CIE data checksum differs from its published metadata")
        table = np.loadtxt(self.source, delimiter=",")
        self.wavelength = table[:, 0]
        self.cmf = table[:, 1:]
        if not np.isfinite(table).all() or np.any(np.diff(self.wavelength) <= 0):
            raise ValueError("invalid colour-matching table")
        xy = np.asarray(self.config["display_primaries_xy"])
        primaries = np.column_stack((xy[:, 0] / xy[:, 1], np.ones(len(xy)), (1 - xy.sum(axis=1)) / xy[:, 1])).T
        white = np.asarray(self.config["display_white_xy"])
        white_xyz = np.array([white[0] / white[1], 1.0, (1 - white.sum()) / white[1]])
        scales = np.linalg.solve(primaries, white_xyz)
        self.rgb_to_xyz = primaries * scales[None, :]
        self.xyz_to_rgb = np.linalg.inv(self.rgb_to_xyz)

    def weights(self, sampling_nm):
        sampling = np.asarray(sampling_nm, dtype=np.float64)
        if sampling.ndim != 1 or len(sampling) < 2 or not np.isfinite(sampling).all() or np.any(np.diff(sampling) <= 0):
            raise ValueError("spectral sampling must be a finite increasing vector with at least two samples")
        if sampling[0] > self.wavelength[0] or sampling[-1] < self.wavelength[-1]:
            raise ValueError("spectrum does not cover the retained CIE response")
        upper = np.searchsorted(sampling, self.wavelength, side="right").clip(1, len(sampling) - 1)
        fraction = (self.wavelength - sampling[upper - 1]) / (sampling[upper] - sampling[upper - 1])
        delta = np.diff(self.wavelength)
        integration = np.r_[delta[0] / 2, (delta[:-1] + delta[1:]) / 2, delta[-1] / 2]
        weighted = self.cmf * (integration * self.config["photopic_peak_lm_w"])[:, None]
        weights = np.zeros((len(sampling), self.cmf.shape[1]))
        np.add.at(weights, upper - 1, weighted * (1 - fraction[:, None]))
        np.add.at(weights, upper, weighted * fraction[:, None])
        return weights

    def integrate(self, flux, flux_error, sampling_nm):
        flux = np.asarray(flux, dtype=np.float64)
        error = np.asarray(flux_error, dtype=np.float64)
        if flux.shape != error.shape or flux.shape[-1] != len(sampling_nm):
            raise ValueError("spectral flux, error and sampling dimensions differ")
        if not np.isfinite(flux).all() or not np.isfinite(error).all() or np.any(error < 0):
            raise ValueError("spectral uncertainty must be finite and nonnegative")
        weights = self.weights(sampling_nm)
        xyz = flux @ weights
        uncertainty = error @ np.abs(weights)
        return xyz, uncertainty

    def display_rgb(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64)
        rgb = xyz @ self.xyz_to_rgb.T
        clipped = np.maximum(rgb, 0.0)
        luminance = clipped @ self.rgb_to_xyz[1]
        scale = np.divide(xyz[..., 1], luminance, out=np.zeros_like(luminance), where=luminance > 0)
        mapped = clipped * np.maximum(scale, 0.0)[..., None]
        return mapped, {"out_of_gamut": np.any(rgb < 0, axis=-1), "invalid_photopic_flux": xyz[..., 1] <= 0}
