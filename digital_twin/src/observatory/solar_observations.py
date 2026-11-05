"""Project retained HMI pixels onto their observed Carrington sphere without filling unseen regions."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


class SolarObservation:
    def __init__(self, metadata):
        self.metadata = metadata
        header = fits.Header()
        for key in ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"):
            header[key] = metadata[key]
        for key in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2", "CROTA2"):
            header[key] = float(metadata[key])
        self.wcs = WCS(header, naxis=2)
        self.radius = float(metadata["RSUN_REF"])
        self.distance = float(metadata["DSUN_OBS"])
        longitude, latitude = np.deg2rad([float(metadata["CRLN_OBS"]), float(metadata["CRLT_OBS"])])
        self.radial = np.array([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
        self.west = np.array([-np.sin(longitude), np.cos(longitude), 0.0])
        self.north = np.cross(self.radial, self.west)
        self.observer = self.radial * self.distance

    def pixels_to_surface(self, x, y):
        tx, ty = np.deg2rad(self.wcs.all_pix2world(x, y, 0))
        direction = np.cos(ty)[..., None] * (np.sin(tx)[..., None] * self.west - np.cos(tx)[..., None] * self.radial) + np.sin(ty)[..., None] * self.north
        dot = direction @ self.observer
        discriminant = dot**2 - (self.distance**2 - self.radius**2)
        length = -dot - np.sqrt(np.maximum(0, discriminant))
        position = self.observer + length[..., None] * direction
        unit = position / self.radius
        mu = -np.sum(unit * direction, axis=-1)
        return {"unit": unit, "mu": mu, "visible": discriminant >= 0}

    def surface_to_pixels(self, unit):
        unit = np.asarray(unit)
        to_point = unit * self.radius - self.observer
        distance = np.linalg.norm(to_point, axis=-1)
        direction = to_point / distance[..., None]
        tx = np.arctan2(direction @ self.west, -direction @ self.radial)
        ty = np.arcsin(np.clip(direction @ self.north, -1, 1))
        x, y = self.wcs.all_world2pix(np.rad2deg(tx), np.rad2deg(ty), 0)
        mu = -np.sum(unit * direction, axis=-1)
        return x, y, mu

    @staticmethod
    def directions(longitude, latitude):
        longitude, latitude = np.broadcast_arrays(longitude, latitude)
        return np.stack([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)], axis=-1)
