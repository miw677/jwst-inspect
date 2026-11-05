"""Source-backed terrain coordinates and immutable full-resolution elevation caches."""

import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np

from .common import atomic_json, cache_contract, knob, sha256, utc


def geodetic_xyz(longitude, latitude, height, a, inverse_flattening):
    lon, lat = np.radians(longitude), np.radians(latitude)
    flattening = 1 / inverse_flattening if inverse_flattening else 0.0
    eccentricity2 = flattening * (2 - flattening)
    normal = a / np.sqrt(1 - eccentricity2 * np.sin(lat) ** 2)
    return np.stack(
        ((normal + height) * np.cos(lat) * np.cos(lon), (normal + height) * np.cos(lat) * np.sin(lon), (normal * (1 - eccentricity2) + height) * np.sin(lat)),
        axis=-1,
    )


def prepare_field(root, path, metadata):
    import rasterio
    from rasterio.windows import Window
    from tqdm import tqdm

    path = Path(path)
    source = json.loads(path.with_name(path.name + ".source.json").read_text())
    digest = sha256(path)
    if digest != source["sha256"]:
        raise ValueError(f"terrain source checksum changed: {path}")
    identity = {
        "source_sha256": digest,
        "metadata": metadata,
        "dtype": "float32",
        "contract": cache_contract("terrain_sources"),
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(root) / "outputs/terrain/sources" / key
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if sha256(manifest["array"]) != manifest["array_sha256"]:
            raise ValueError("cached terrain samples changed")
        print(f"Terrain cache hit path={manifest_path} retrieved_at={source['retrieved_at']} age_s={time.time() - manifest_path.stat().st_mtime}", flush=True)
        return manifest
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / (uuid.uuid4().hex + ".npy")
    started = time.perf_counter()
    print(f"Terrain cache build source={path} sha256={digest} metadata={metadata}", flush=True)
    minimum = np.inf
    maximum = -np.inf
    missing = 0
    with rasterio.open(path) as dataset:
        if dataset.count != 1:
            raise ValueError("terrain elevation source must have one band")
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(dataset.height, dataset.width))
        rows = knob("OBS_TERRAIN_CACHE_ROWS", 256)
        for start in tqdm(range(0, dataset.height, rows), desc="Terrain source rows"):
            block = dataset.read(1, window=Window(0, start, dataset.width, min(rows, dataset.height - start))).astype(np.float32)
            invalid = ~np.isfinite(block)
            if dataset.nodata is not None:
                invalid |= block == dataset.nodata
            missing += int(invalid.sum())
            block[invalid] = np.nan
            if np.any(~invalid):
                minimum = min(minimum, float(np.nanmin(block)))
                maximum = max(maximum, float(np.nanmax(block)))
            array[start : start + len(block)] = block
        array.flush()
        del array
        description = {
            "shape": [dataset.height, dataset.width],
            "transform": list(dataset.transform),
            "crs": str(dataset.crs),
            "tags": dataset.tags(),
            "block_shapes": dataset.block_shapes,
        }
    final = directory / "samples.npy"
    temporary.replace(final)
    manifest = {
        "key": key,
        "identity": identity,
        "source": source,
        "metadata": metadata,
        "array": str(final),
        "array_sha256": sha256(final),
        "raster": description,
        "missing": missing,
        "minimum_source_units": minimum,
        "maximum_source_units": maximum,
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
    }
    atomic_json(manifest_path, manifest)
    print(f"Terrain source retained shape={description['shape']} missing={missing} elapsed_s={manifest['elapsed_s']} manifest={manifest_path}", flush=True)
    return manifest


class GlobalField:
    def __init__(self, manifest):
        self.manifest = manifest
        self.samples = np.load(manifest["array"], mmap_mode="r", allow_pickle=False)
        self.height, self.width = self.samples.shape
        self.factor = manifest["metadata"]["source_unit_to_m"]
        self.poles = np.array([np.nanmean(self.samples[0], dtype=float), np.nanmean(self.samples[-1], dtype=float)])

    def sample(self, longitude, latitude):
        lon, lat = np.broadcast_arrays(np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float))
        if not np.isfinite(lon).all() or not np.isfinite(lat).all() or np.any(abs(lat) > 90):
            raise ValueError("terrain query requires finite longitude and latitude within the poles")
        col = np.mod(lon + 180, 360) / 360 * self.width - 0.5
        row = np.clip((90 - lat) / 180 * self.height - 0.5, 0, self.height - 1)
        x = np.floor(col).astype(int)
        y = np.floor(row).astype(int)
        dx = col - x
        dy = row - y
        upper = (1 - dx) * self.samples[y, x % self.width] + dx * self.samples[y, (x + 1) % self.width]
        lower = (1 - dx) * self.samples[np.minimum(y + 1, self.height - 1), x % self.width] + dx * self.samples[
            np.minimum(y + 1, self.height - 1), (x + 1) % self.width
        ]
        values = (1 - dy) * upper + dy * lower
        polar_fraction = np.clip((90 - abs(lat)) / (90 / self.height), 0, 1)
        pole = np.where(lat >= 0, self.poles[0], self.poles[1])
        values = polar_fraction * values + (1 - polar_fraction) * pole
        if not np.isfinite(values).all():
            raise ValueError("terrain query intersects missing source elevations")
        return values * self.factor


class SurfaceModel:
    def __init__(self, definition):
        self.definition = definition
        self.elevation = GlobalField(definition["elevation"])
        self.geoid = GlobalField(definition["geoid"]) if definition.get("geoid") else None
        self.a = definition["reference"]["semi_major_m"]
        self.inverse_flattening = definition["reference"]["inverse_flattening"]

    def coordinates(self, longitude, latitude):
        height = self.elevation.sample(longitude, latitude)
        if self.geoid is not None:
            height = height + self.geoid.sample(longitude, latitude)
        return geodetic_xyz(longitude, latitude, height, self.a, self.inverse_flattening)

    def normals(self, longitude, latitude):
        lon, lat = np.broadcast_arrays(np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float))
        step = knob("OBS_TERRAIN_NORMAL_DIFFERENCE_DEG", 0.0001)
        east = self.coordinates(lon + step, lat) - self.coordinates(lon - step, lat)
        north = self.coordinates(lon, np.minimum(lat + step, 90)) - self.coordinates(lon, np.maximum(lat - step, -90))
        normal = np.cross(east, north)
        size = np.linalg.norm(normal, axis=-1, keepdims=True)
        pole = np.stack((np.zeros_like(lat), np.zeros_like(lat), np.sign(lat)), axis=-1)
        normal = np.divide(normal, size, out=pole.copy(), where=size > 0)
        at_pole = abs(lat) == 90
        return np.where(at_pole[..., None], pole, normal)

    def patch(self, bounds, segments):
        west, south, east, north = bounds
        longitude = np.linspace(west, east, segments + 1)
        latitude = np.linspace(south, north, segments + 1)
        lon, lat = np.meshgrid(longitude, latitude)
        xyz = self.coordinates(lon, lat)
        center = self.coordinates((west + east) / 2, (south + north) / 2)
        row, col = np.meshgrid(np.arange(segments), np.arange(segments), indexing="ij")
        a = row * (segments + 1) + col
        faces = np.stack((a, a + 1, a + segments + 2, a + segments + 1), axis=-1).reshape(-1, 4)
        return {
            "center_m": center,
            "points_m": (xyz - center).reshape(-1, 3),
            "normals": self.normals(lon, lat).reshape(-1, 3),
            "indices": faces.ravel(),
            "uv": np.stack(((lon - west) / (east - west), (lat - south) / (north - south)), axis=-1).reshape(-1, 2),
            "bounds_deg": np.array(bounds),
        }
