"""Choose illuminated coastal camera routes from retained shoreline classifications."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .common import atomic_json, cache_contract, knob, sha256, utc


def classify(samples, longitude, latitude):
    height, width = samples.shape
    x = np.floor(np.mod(np.asarray(longitude) + 180, 360) / 360 * width).astype(int) % width
    y = np.clip(np.floor((90 - np.asarray(latitude)) / 180 * height).astype(int), 0, height - 1)
    return samples[y, x]


def directions(longitude, latitude):
    lon, lat = np.radians(longitude), np.radians(latitude)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def coordinates(vector):
    return np.degrees(np.arctan2(vector[..., 1], vector[..., 0])), np.degrees(np.arctan2(vector[..., 2], np.hypot(vector[..., 0], vector[..., 1])))


class CoastalNavigation:
    def __init__(self, root):
        root = Path(root)
        index = json.loads((root / "outputs/terrain/water/latest.json").read_text())
        path = Path(index["directory"]) / "manifest.json"
        if sha256(path) != index["sha256"]:
            raise ValueError("coastal navigation shoreline manifest changed")
        source = json.loads(path.read_text())
        step = knob("OBS_COAST_CANDIDATE_SPACING_DEG", 0.25)
        footprint = knob("OBS_COAST_CONTEXT_RADIUS_DEG", 5.0)
        sampling = knob("OBS_COAST_CONTEXT_SAMPLES", 9)
        if not 0 < step < 180 or not 0 < footprint < 90 or sampling < 3:
            raise ValueError("coastal navigation sampling configuration is invalid")
        identity = {
            "shoreline": index,
            "contract": cache_contract("coastal_candidates"),
            "candidate_spacing_deg": step,
            "context_radius_deg": footprint,
            "context_samples": sampling,
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = root / "outputs/terrain/coastal_navigation" / key
        manifest = directory / "manifest.json"
        self.path = manifest
        if manifest.exists():
            self.manifest = json.loads(manifest.read_text())
            data = directory / "candidates.npz"
            if sha256(data) != self.manifest["candidates_sha256"]:
                raise ValueError("coastal navigation candidates changed")
            print(f"Coastal navigation cache hit path={manifest} age_s={time.time() - manifest.stat().st_mtime}", flush=True)
        else:
            started = time.perf_counter()
            print(f"Coastal navigation prepare source={source['array']} spacing_deg={step} context_radius_deg={footprint}", flush=True)
            if sha256(source["array"]) != source["array_sha256"]:
                raise ValueError("coastal navigation shoreline samples changed")
            samples = np.load(source["array"], mmap_mode="r", allow_pickle=False)
            longitude = np.linspace(-180, 180, int(np.ceil(360 / step)), endpoint=False)
            latitude = np.linspace(-90 + step / 2, 90 - step / 2, int(np.ceil(180 / step)))
            height, width = samples.shape
            longitude = (np.floor((longitude + 180) / 360 * width) + 0.5) / width * 360 - 180
            latitude = 90 - (np.floor((90 - latitude) / 180 * height) + 0.5) / height * 180
            lon, lat = np.meshgrid(longitude, latitude)
            classes = classify(samples, lon, lat)
            starts = []
            ends = []
            for axis in (0, 1):
                following = np.roll(classes, -1, axis=axis)
                valid = ((classes == 0) & (following == 1)) | ((classes == 1) & (following == 0))
                if axis == 0:
                    valid[-1] = False
                origin = directions(lon[valid], lat[valid])
                destination = directions(np.roll(lon, -1, axis=axis)[valid], np.roll(lat, -1, axis=axis)[valid])
                ocean = (classes[valid] == 0)[:, None]
                starts.append(np.where(ocean, origin, destination))
                ends.append(np.where(ocean, destination, origin))
            sea = np.concatenate(starts)
            land = np.concatenate(ends)
            if not len(sea):
                raise ValueError("shoreline sampling found no coastal route candidates")
            center = sea + land
            center /= np.linalg.norm(center, axis=1, keepdims=True)
            tangent = land - np.sum(land * center, axis=1, keepdims=True) * center
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            east = np.cross(np.broadcast_to([0.0, 0.0, 1.0], center.shape), center)
            east /= np.linalg.norm(east, axis=1, keepdims=True)
            north = np.cross(center, east)
            counts = np.zeros((len(center), 3), dtype=np.int32)
            offset = np.linspace(-footprint, footprint, sampling)
            total = 0
            for x in offset:
                for y in offset:
                    if np.hypot(x, y) > footprint:
                        continue
                    length = np.radians(np.hypot(x, y))
                    vector = center * np.cos(length) + (east * x + north * y) * np.sinc(length / np.pi) * np.pi / 180
                    sample_lon, sample_lat = coordinates(vector)
                    labels = classify(samples, sample_lon, sample_lat)
                    for label in range(counts.shape[1]):
                        counts[:, label] += labels == label
                    total += 1
            directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / "candidates.partial.npz"
            np.savez_compressed(temporary, center=center, tangent=tangent, sea=sea, land=land, context_fractions=counts / total)
            data = directory / "candidates.npz"
            temporary.replace(data)
            self.manifest = {
                "identity": identity,
                "candidates": len(center),
                "candidates_sha256": sha256(data),
                "created_at": utc(),
                "elapsed_s": time.perf_counter() - started,
                "purpose": "camera route selection only; source geometry and imagery retain full resolution",
                "selection": "land-ocean crossings of a regular global sampling grid; exclude inland water, require mixed coastal context, then choose greatest solar incidence",
                "limitations": "candidate grid may omit small islands; shoreline epoch and ice-front classification do not represent simulated-date coastlines",
            }
            atomic_json(manifest, self.manifest)
            print(f"Coastal navigation prepared candidates={len(center)} elapsed_s={self.manifest['elapsed_s']} path={manifest}", flush=True)
        with np.load(data, allow_pickle=False) as archive:
            self.center = archive["center"]
            self.tangent = archive["tangent"]
            self.fractions = archive["context_fractions"]

    def select(self, sun_direction, span_deg, heading_deg=None):
        sun = np.asarray(sun_direction, dtype=float)
        span = float(span_deg)
        if sun.shape != (3,) or not np.isfinite(sun).all() or not np.linalg.norm(sun) or not np.isfinite(span) or not 0 < span < 180:
            raise ValueError("coastal route needs a finite solar direction and a span below a half-circle")
        sun = sun / np.linalg.norm(sun)
        incidence = self.center @ sun
        minimum_land = knob("OBS_COAST_MIN_LAND_FRACTION", 0.35)
        minimum_ocean = knob("OBS_COAST_MIN_OCEAN_FRACTION", 0.2)
        if not 0 < minimum_land < 1 or not 0 < minimum_ocean < 1 or minimum_land + minimum_ocean > 1:
            raise ValueError("coastal context fractions are inconsistent")
        valid = (self.fractions[:, 1] >= minimum_land) & (self.fractions[:, 0] >= minimum_ocean)
        minimum_sun = knob("OBS_COAST_MIN_SOLAR_COSINE", 0.25)
        if not 0 < minimum_sun < 1:
            raise ValueError("coastal route minimum solar cosine must lie between zero and one")
        valid &= incidence >= minimum_sun
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            raise ValueError("no sunlit coastal route meets the configured land-ocean context; provide explicit coordinates")
        index = int(candidates[np.argmax(incidence[candidates])])
        center = self.center[index]
        tangent = self.tangent[index].copy()
        if heading_deg is not None:
            if not np.isfinite(heading_deg):
                raise ValueError("coastal route heading must be finite")
            east = np.cross([0.0, 0.0, 1.0], center)
            east /= np.linalg.norm(east)
            north = np.cross(center, east)
            angle = np.radians(heading_deg)
            tangent = north * np.cos(angle) + east * np.sin(angle)
        angle = np.radians(span / 2)
        start = center * np.cos(angle) - tangent * np.sin(angle)
        forward = center * np.sin(angle) + tangent * np.cos(angle)
        end = center * np.cos(angle) + tangent * np.sin(angle)
        if min(np.dot(start, sun), np.dot(end, sun)) < minimum_sun:
            raise ValueError("requested coastal route extends outside its configured illumination range; reduce span or provide explicit coordinates")
        lon, lat = coordinates(start)
        east = np.cross([0.0, 0.0, 1.0], start)
        east /= np.linalg.norm(east)
        north = np.cross(start, east)
        heading = float(np.degrees(np.arctan2(np.dot(forward, east), np.dot(forward, north))) % 360)
        coast_lon, coast_lat = coordinates(center)
        return {
            "longitude_deg": float(lon),
            "latitude_deg": float(lat),
            "heading_deg": heading,
            "selection": {
                "mode": "source-derived sunlit coast",
                "manifest": str(self.path),
                "manifest_sha256": sha256(self.path),
                "candidate": index,
                "coast_longitude_deg": float(coast_lon),
                "coast_latitude_deg": float(coast_lat),
                "solar_cosine": float(incidence[index]),
                "context_land_fraction": float(self.fractions[index, 1]),
                "context_ocean_fraction": float(self.fractions[index, 0]),
                "minimum_endpoint_solar_cosine": float(min(np.dot(start, sun), np.dot(end, sun))),
                "heading_convention": "ocean-to-land shoreline crossing" if heading_deg is None else "requested bearing at the coastal midpoint",
            },
        }
