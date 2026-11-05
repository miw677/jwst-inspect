"""Sample dated source winds without extrapolation or coordinate-basis discontinuities."""

import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .common import knob, sha256


def tangent_basis(longitude, latitude):
    longitude, latitude = np.broadcast_arrays(np.radians(longitude), np.radians(latitude))
    east = np.stack((-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)), axis=-1)
    north = np.stack((-np.sin(latitude) * np.cos(longitude), -np.sin(latitude) * np.sin(longitude), np.cos(latitude)), axis=-1)
    return east, north


class OceanWind:
    def __init__(self, root, manifest_path=None):
        if manifest_path is None:
            index = json.loads((Path(root) / "outputs/ocean/wind/latest.json").read_text())
            path = Path(index["directory"]) / "manifest.json"
        else:
            path = Path(manifest_path).resolve()
            index = {"directory": str(path.parent), "sha256": sha256(path)}
        if sha256(path) != index["sha256"]:
            raise ValueError("wind manifest identity changed")
        self.manifest = json.loads(path.read_text())
        self.identity = index
        self.cache = OrderedDict()
        self.limit = knob("OBS_OCEAN_WIND_CACHE_FILES", 2)
        if self.limit < 1:
            raise ValueError("wind cache must retain at least one source block")
        self.latitude = np.array(self.manifest["latitude_deg"])
        self.longitude = np.array(self.manifest["longitude_deg"])
        self.times = np.array([value for block in self.manifest["blocks"] for value in block["time_centers_utc"]], dtype="datetime64[s]")
        self.locations = [
            (block_index, local_index) for block_index, block in enumerate(self.manifest["blocks"]) for local_index in range(len(block["time_centers_utc"]))
        ]
        if self.manifest["status"] != "prepared" or self.manifest["components"] != ["eastward", "northward"]:
            raise ValueError("unsupported wind component convention")
        if np.any(np.diff(self.times) <= np.timedelta64(0, "s")):
            raise ValueError("wind time centers must be strictly increasing")
        if not (np.all(np.diff(self.latitude) > 0) and np.all(np.diff(self.longitude) > 0)):
            raise ValueError("wind coordinates must increase")
        if self.latitude[0] != -90 or self.latitude[-1] != 90:
            raise ValueError("wind sampler requires global polar coverage")
        np.testing.assert_allclose(
            np.diff(np.r_[self.longitude, self.longitude[0] + 360]), np.median(np.diff(self.longitude)), rtol=0, atol=knob("OBS_OCEAN_WIND_GRID_TOL_DEG", 1e-9)
        )

    def _load(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        block = self.manifest["blocks"][index]
        path = Path(block["path"])
        if sha256(path) != block["sha256"]:
            raise ValueError("wind source block identity changed")
        with np.load(path) as data:
            wind = data["wind_m_s"]
        self.cache[index] = wind
        while len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        print(f"Ocean wind block loaded path={path} created_at={block['created_at']} age_s={time.time() - path.stat().st_mtime:.1f}", flush=True)
        return wind

    def _spatial(self, index, longitude, latitude):
        block, local = self.locations[index]
        wind = self._load(block)[local]
        x = (longitude - self.longitude[0]) / (360 / len(self.longitude))
        left = np.floor(x).astype(int) % len(self.longitude)
        right = (left + 1) % len(self.longitude)
        fx = x - np.floor(x)
        upper = np.clip(np.searchsorted(self.latitude, latitude, side="right"), 1, len(self.latitude) - 1)
        lower = upper - 1
        fy = (latitude - self.latitude[lower]) / (self.latitude[upper] - self.latitude[lower])
        result = np.zeros((*longitude.shape, 3))
        valid = np.ones(longitude.shape, dtype=bool)
        for row, column, weight in ((lower, left, (1 - fy) * (1 - fx)), (lower, right, (1 - fy) * fx), (upper, left, fy * (1 - fx)), (upper, right, fy * fx)):
            values = wind[row, column]
            east, north = tangent_basis(self.longitude[column], self.latitude[row])
            vector = values[..., 0, None] * east + values[..., 1, None] * north
            valid &= (weight == 0) | np.isfinite(vector).all(axis=-1)
            result += np.where((weight > 0)[..., None], vector, 0.0) * weight[..., None]
        return np.where(valid[..., None], result, np.nan)

    def sample(self, utc, longitude_deg, latitude_deg):
        epoch = np.datetime64(utc, "us")
        if np.isnat(epoch) or epoch < self.times[0] or epoch > self.times[-1]:
            raise ValueError(
                f"wind date is outside retained time centers: {self.times[0]} through {self.times[-1]}; explicit additional data or a labeled reference epoch is required"
            )
        longitude, latitude = np.broadcast_arrays(np.asarray(longitude_deg, dtype=float), np.asarray(latitude_deg, dtype=float))
        if not np.all(np.isfinite(longitude)) or not np.all(np.isfinite(latitude)) or np.any(abs(latitude) > 90):
            raise ValueError("wind coordinates must be finite with latitude in physical bounds")
        longitude = (longitude - self.longitude[0]) % 360 + self.longitude[0]
        after = min(int(np.searchsorted(self.times, epoch, side="right")), len(self.times) - 1)
        before = max(0, after - 1)
        weight = float((epoch - self.times[before]) / (self.times[after] - self.times[before])) if after != before else 0.0
        first = self._spatial(before, longitude, latitude) if weight < 1 else None
        second = self._spatial(after, longitude, latitude) if weight > 0 else None
        vector = first if weight == 0 else second if weight == 1 else first * (1 - weight) + second * weight
        east, north = tangent_basis(longitude, latitude)
        components = np.stack((np.sum(vector * east, axis=-1), np.sum(vector * north, axis=-1)), axis=-1)
        return {
            "east_north_m_s": components,
            "speed_m_s": np.linalg.norm(components, axis=-1),
            "valid": np.isfinite(components).all(axis=-1),
            "time_centers_utc": [str(self.times[before]), str(self.times[after])],
            "later_weight": weight,
            "source_blocks": [self.manifest["blocks"][self.locations[index][0]]["source"]["sha256"] for index in (before, after)],
            "method": "linear time-center interpolation and bilinear Earth-fixed vector interpolation, projected into the query tangent plane; no extrapolation",
            "identity": self.identity,
        }

    def close(self):
        self.cache.clear()
