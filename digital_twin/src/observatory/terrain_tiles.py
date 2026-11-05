"""Prepare source-resolution terrain tiles without touching the live USD stage."""

import hashlib
import json
import math
import shutil
import time
import uuid
import warnings
from contextlib import contextmanager
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from .common import atomic_json, cache_contract, input_directory, knob, sha256, utc
from .ocean_material import uv_raster
from .ocean_texture import OceanTexture
from .terrain import SurfaceModel, geodetic_xyz


@contextmanager
def derived_cache_lock(path):
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def lunar_image_description(path, source, documentation):
    """Validate the documented lunar texture before assigning its explicit spherical grid."""
    import html
    import re

    path = Path(path)
    page = Path(documentation["path"])
    expected = "https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/lroc_color_poles.tif"
    if source.get("url") != expected or source.get("path") != str(path) or source.get("sha256") != sha256(path) or source.get("bytes") != path.stat().st_size:
        raise ValueError("lunar texture differs from its retained NASA source identity")
    if documentation.get("url", "").rstrip("/") != "https://svs.gsfc.nasa.gov/4720" or documentation.get("sha256") != sha256(page):
        raise ValueError("lunar texture coordinate documentation identity changed")
    text = re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]*>", " ", page.read_text())))
    dimensions = re.search(r"lroc_color_poles\.tif\s*\((\d+)x(\d+)\)", text)
    if dimensions is None or "The 2019 color map" not in text or "The map is centered on 0° longitude." not in text:
        raise ValueError("retained NASA page does not establish the lunar texture dimensions and prime meridian")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", NotGeoreferencedWarning)
        with rasterio.open(path) as dataset:
            width, height = dataset.width, dataset.height
            if (
                (width, height) != tuple(map(int, dimensions.groups()))
                or width != 2 * height
                or dataset.count < 3
                or any(value != "uint8" for value in dataset.dtypes[:3])
            ):
                raise ValueError("lunar texture raster differs from the documented global RGB map")
            if dataset.crs is not None or not dataset.transform.is_identity or dataset.gcps[0] or dataset.rpcs is not None:
                raise ValueError("lunar texture now contains embedded coordinates; reconcile them before using the declared texture convention")
    expected_warning = "Dataset has no geotransform, gcps, or rpcs. The identity matrix will be returned."
    for warning in captured:
        if issubclass(warning.category, NotGeoreferencedWarning) and str(warning.message) == expected_warning:
            continue
        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    provenance = {
        "source": source,
        "documentation": documentation,
        "dimensions": [width, height],
        "embedded_georeferencing": False,
        "coordinate_extent_deg": [-180, -90, 180, 90],
        "registration": "pixel centers; north-to-south rows; east-positive lunar longitude",
        "frame": "lunar mean Earth/polar axis",
        "mapping": "explicit global spherical texture convention; no Earth datum assigned to the source",
        "handled_warning": expected_warning,
        "appearance": "NASA 2019 CGI Moon Kit processed color; not calibrated reflectance",
    }
    print(
        f"Lunar texture coordinates verified source={path} sha256={source['sha256']} dimensions={width}x{height} reference={documentation['url']} mapping=global spherical texture; embedded GeoTIFF coordinates are absent as expected",
        flush=True,
    )
    return width, height, provenance


def tile_bounds(key):
    level, x, y = key
    side = 90 / (2**level)
    return (-180 + x * side, -90 + y * side, -180 + (x + 1) * side, -90 + (y + 1) * side)


def children(key):
    level, x, y = key
    return [(level + 1, 2 * x + i, 2 * y + j) for j in range(2) for i in range(2)]


def roots():
    return [(0, x, y) for y in range(2) for x in range(4)]


def night_lights_above_floor(pixels, floor):
    """Night-light texels rescaled so values at or below the floor read as unlit and full scale stays full scale."""
    values = np.asarray(pixels, dtype=np.float64) / 255.0
    lifted = np.clip((values - floor) / (1.0 - floor), 0.0, 1.0)
    return np.round(lifted * 255.0).astype(np.uint8)


def published_link(file):
    """A link a hydrated attempt carries into the read-only published assets tree in place of a copy; its bytes are still checked against the tile manifest."""
    return Path(file).is_symlink() and Path(file).resolve().is_relative_to(Path(str(knob("OBS_TERRAIN_PUBLISHED_ROOT", "/data/shared/assets"))).resolve())


def tile_artifact_names(body):
    return ("color.png", "geometry.npz") + (("ocean.png", "ocean_color.tif", "ocean_coverage.npy", "night.png") if body == "Earth" else ())


def repair_descriptors(root, cache_directory, inventory_path, evidence_directory):
    """Repair inventoried descriptors using their retained geometry and numerical identity."""
    import os
    import sys

    from tqdm import tqdm

    root = Path(root).resolve()
    directory = Path(cache_directory).resolve()
    out = Path(evidence_directory)
    if directory.parent != root / "outputs/terrain/tiles":
        raise ValueError("descriptor repair requires an existing attempt terrain cache")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identity = manifest["identity"]
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != directory.name:
        raise ValueError("terrain cache manifest does not match its directory identity")
    for name, actual in (("numpy", np.__version__), ("rasterio", rasterio.__version__), ("contract", cache_contract("terrain_tiles"))):
        if identity[name] != actual:
            raise ValueError(f"descriptor repair requires original {name}: expected={identity[name]} detected={actual}")
    definitions = Path(identity["definitions"]["directory"]) / "manifest.json"
    if sha256(definitions) != identity["definitions"]["sha256"]:
        raise ValueError("descriptor repair terrain definition identity changed")
    inventory_path = Path(inventory_path)
    inventory = json.loads(inventory_path.read_text())
    requests = inventory["invalid_descriptors"]
    levels = set()
    for path in directory.glob("*/*/descriptor.json"):
        try:
            levels.add(json.loads(path.read_bytes())["maximum_level"])
        except (ValueError, KeyError):
            continue
    if levels != {knob("OBS_TERRAIN_MAX_LEVEL", 18)}:
        raise ValueError(f"descriptor repair maximum level differs from retained descriptors: retained={levels}")
    factory = TileFactory.__new__(TileFactory)
    factory.root = root
    factory.directory = directory
    factory.key = directory.name
    factory.definitions = json.loads(definitions.read_text())
    factory.models = {name: SurfaceModel(value) for name, value in factory.definitions["bodies"].items()}
    factory.segments = identity["segments"]
    factory.texture_size = identity["texture_size"]
    factory.gutter = identity["gutter"]
    factory.images = {}
    result_path = out / "result.json"
    previous = json.loads(result_path.read_text()) if result_path.is_file() else {}
    completed = {row["path"]: row for row in previous.get("repaired", [])}
    provenance = {
        "inventory": {"path": str(inventory_path), "sha256": sha256(inventory_path)},
        "cache_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
    }
    if previous and any(previous.get(k) != v for k, v in provenance.items()):
        raise ValueError("descriptor repair resume evidence belongs to different inputs")
    result = {
        "schema": "observatory-terrain-descriptor-repair-v1",
        "status": "running",
        "started_utc": previous.get("started_utc", utc()),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "runtime": {"python": sys.version, "numpy": np.__version__, "rasterio": rasterio.__version__},
        "implementation_sha256": sha256(__file__),
        "repaired": list(completed.values()),
        **provenance,
    }
    atomic_json(result_path, result)
    try:
        for body in factory.models:
            factory.images[body] = rasterio.open(directory / (body + ".vrt"))
        for row in tqdm(requests, desc="Verified terrain descriptor repair"):
            path = Path(row["path"]).resolve()
            relative = path.relative_to(directory)
            if len(relative.parts) != 3 or relative.name != "descriptor.json" or relative.parts[0] not in factory.models:
                raise ValueError(f"descriptor inventory path is invalid: {path}")
            body = relative.parts[0]
            key = tuple(map(int, relative.parts[1].split("_")))
            if str(path) in completed:
                if sha256(path) != completed[str(path)]["sha256"]:
                    raise ValueError(f"completed descriptor repair changed: {path}")
                factory._validate_descriptor(json.loads(path.read_bytes()), body, key)
                continue
            if path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
                raise ValueError(f"descriptor changed since the retained inventory: {path}")
            value = factory.descriptor(body, key)
            factory._validate_descriptor(value, body, key)
            receipts = []
            for receipt_path in directory.glob("quarantine/*/receipt.json"):
                receipt = json.loads(receipt_path.read_text())
                if receipt["retained"][0]["original"] == str(path) and receipt["retained"][0]["sha256"] == row["sha256"]:
                    receipts.append({"path": str(receipt_path), "sha256": sha256(receipt_path)})
            if not receipts:
                raise ValueError(f"descriptor repair lacks original-byte retention proof: {path}")
            repaired = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path), "receipts": receipts}
            completed[str(path)] = repaired
            result["repaired"] = list(completed.values())
            result["updated_utc"] = utc()
            atomic_json(result_path, result)
            print(
                f"Terrain descriptor repair progress completed={len(completed)} total={len(requests)} body={body} tile={key} result={result_path}", flush=True
            )
        result.update(status="passed", completed_utc=utc())
        atomic_json(result_path, result)
        print(f"Terrain descriptor repair passed count={len(completed)} result={result_path}", flush=True)
        return result
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}", updated_utc=utc())
        atomic_json(result_path, result)
        raise
    finally:
        for dataset in factory.images.values():
            dataset.close()


class TileFactory:
    def __init__(self, root):
        self.root = Path(root)
        latest = json.loads((self.root / "outputs/terrain/latest.json").read_text())
        definitions = Path(latest["directory"]) / "manifest.json"
        if sha256(definitions) != latest["sha256"]:
            raise ValueError("terrain definition identity changed")
        self.definitions = json.loads(definitions.read_text())
        latest_water = json.loads((self.root / "outputs/terrain/water/latest.json").read_text())
        water_path = Path(latest_water["directory"]) / "manifest.json"
        if sha256(water_path) != latest_water["sha256"]:
            raise ValueError("water definition identity changed")
        self.water_manifest = json.loads(water_path.read_text())
        self.water = np.load(self.water_manifest["array"], mmap_mode="r")
        self.ocean = OceanTexture(self.root)
        self.models = {name: SurfaceModel(value) for name, value in self.definitions["bodies"].items()}
        self.segments = knob("OBS_TERRAIN_TILE_SEGMENTS", 64)
        self.texture_size = knob("OBS_TERRAIN_TEXTURE_PIXELS", 1024)
        self.gutter = knob("OBS_TERRAIN_TEXTURE_GUTTER_PIXELS", 2)
        # the night composite carries a faint glow over every land pixel; below this fraction of full scale a texel is unlit, so the emission is city light and not a lavender wash under the dark-sky camera
        self.night_floor = knob("OBS_NIGHT_LIGHTS_FLOOR", 0.06)
        if not 0 <= self.night_floor < 1:
            raise ValueError("OBS_NIGHT_LIGHTS_FLOOR must lie in [0, 1)")
        if self.segments < 2 or self.texture_size < 2 or self.gutter < 1:
            raise ValueError("terrain tile geometry and texture dimensions are invalid")
        month = knob("OBS_EARTH_IMAGERY_MONTH", 9)
        self.images = {}
        sources = {
            "Earth": sorted((input_directory(self.root, "surfaces") / "earth").glob(f"world.2004{month:02d}.*_geo.tif")),
            "Moon": [input_directory(self.root, "surfaces") / "moon_color.tif"],
        }
        if len(sources["Earth"]) != 8:
            raise ValueError("Earth imagery month lacks complete source coverage")
        input_metadata = {name: [json.loads(p.with_name(p.name + ".source.json").read_text()) for p in files] for name, files in sources.items()}
        # the night-light composite (NASA Black Marble) is a second Earth raster read through the retained earth-layers manifest; every Earth tile carries a crop of it for emission
        layers_pointer = self.root / "outputs/earth_layers/latest.json"
        if not layers_pointer.is_file():
            raise FileNotFoundError(f"Earth layers are not prepared; run fetch earth_layers first ({layers_pointer})")
        layers_latest = json.loads(layers_pointer.read_text())
        layers_manifest_path = Path(layers_latest["directory"]) / "manifest.json"
        if sha256(layers_manifest_path) != layers_latest["sha256"]:
            raise ValueError("Earth layers manifest identity changed")
        self.earth_layers = json.loads(layers_manifest_path.read_text())
        night_source = Path(self.earth_layers["layers"]["night_lights"]["record"]["path"])
        if sha256(night_source) != self.earth_layers["layers"]["night_lights"]["record"]["sha256"]:
            raise ValueError("night-light source bytes changed since retrieval")
        identity = {
            # only the night-light source bytes shape an Earth tile; the cloud shell is a scene-build input and must not rekey the tile cache
            "night_lights_source_sha256": self.earth_layers["layers"]["night_lights"]["record"]["sha256"],
            "night_lights_floor": self.night_floor,
            "definitions": latest,
            "water": latest_water,
            "images": input_metadata,
            "ocean": self.ocean.identity,
            "ocean_missing": self.ocean.missing,
            "segments": self.segments,
            "texture_size": self.texture_size,
            "gutter": self.gutter,
            "contract": cache_contract("terrain_tiles"),
            "rasterio": rasterio.__version__,
            "numpy": np.__version__,
            "month": month,
        }
        self.key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.directory = self.root / "outputs/terrain/tiles" / self.key
        self.directory.mkdir(parents=True, exist_ok=True)
        image_coordinates = {}
        sources["EarthNight"] = [night_source]
        input_metadata["EarthNight"] = [self.earth_layers["layers"]["night_lights"]["record"]]
        for body, files in sources.items():
            descriptions = []
            for file, metadata in zip(files, input_metadata[body], strict=False):
                if body == "Moon":
                    w, h, provenance = lunar_image_description(file, metadata, self.definitions["bodies"][body]["reference"]["source"])
                    image_coordinates[body] = provenance
                    dx, dy = 360 / w, 180 / h
                    west, north = -180, 90
                elif body == "EarthNight":
                    # the composite carries no georeferencing (rasterio would warn so on stderr, which Kit logs as an error); its whole-Earth equirectangular frame is the product's documented projection
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", NotGeoreferencedWarning)
                        with rasterio.open(file) as dataset:
                            w, h = dataset.width, dataset.height
                    dx, dy = 360 / w, 180 / h
                    west, north = -180, 90
                else:
                    with rasterio.open(file) as dataset:
                        dx, dy = dataset.res
                        west, north = dataset.transform.c, dataset.transform.f
                        w, h = dataset.width, dataset.height
                descriptions.append((file, w, h, round((west + 180) / dx), round((90 - north) / dy)))
            width, height = round(360 / dx), round(180 / dy)
            bands = []
            for channel in range(1, 4):
                content = []
                for repeat in range(3):
                    for file, w, h, x, y in descriptions:
                        content.append(
                            f'<SimpleSource><SourceFilename relativeToVRT="0">{escape(str(file))}</SourceFilename><SourceBand>{channel}</SourceBand><SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/><DstRect xOff="{x + repeat * width}" yOff="{y}" xSize="{w}" ySize="{h}"/></SimpleSource>'
                        )
                bands.append(f'<VRTRasterBand dataType="Byte" band="{channel}">{"".join(content)}</VRTRasterBand>')
            vrt = self.directory / (body + ".vrt")
            srs = "<SRS>EPSG:4326</SRS>" if body == "Earth" else ""
            text = f'<VRTDataset rasterXSize="{width * 3}" rasterYSize="{height}">{srs}<GeoTransform>-540,{dx},0,90,0,{-dy}</GeoTransform>{"".join(bands)}</VRTDataset>'
            if not vrt.exists():
                vrt.write_text(text)
            self.images[body] = rasterio.open(vrt)
        atomic_json(
            self.directory / "manifest.json",
            {
                "identity": identity,
                "created_at": utc(),
                "reference": "full source imagery and elevation retained; tiles are derived levels",
                "imagery_dates": {"Earth": f"2004-{month:02d}", "Moon": "CGI Moon Kit source acquisition and processing dates"},
                "image_coordinates": image_coordinates,
                "limitations": self.definitions["bodies"],
            },
        )

    def classify(self, longitude, latitude):
        height, width = self.water.shape
        x = np.floor(np.mod(np.asarray(longitude) + 180, 360) / 360 * width).astype(int) % width
        y = np.clip(np.floor((90 - np.asarray(latitude)) / 180 * height).astype(int), 0, height - 1)
        return self.water[y, x]

    def descriptor(self, body, key):
        cached = self.directory / body / ("_".join(map(str, key))) / "descriptor.json"
        with derived_cache_lock(cached):
            result = self._read_derived(cached, body, key, "descriptor")
            if result is not None:
                return result
            return self._build_descriptor(body, key, cached)

    def _verify_repair_sources(self, body):
        model = self.models[body]
        records = []
        verified = getattr(self, "_repair_source_checks", {})
        for field in (model.elevation, model.geoid):
            if field is None:
                continue
            path = Path(field.manifest["array"])
            expected = field.manifest["array_sha256"]
            stat = path.stat()
            identity = (expected, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if verified.get(str(path)) != identity:
                if sha256(path) != expected:
                    raise ValueError(f"terrain repair refused because its retained source array changed: {path}")
                verified[str(path)] = identity
            records.append({"path": str(path), "sha256": expected, "metadata": field.manifest["metadata"]})
        self._repair_source_checks = verified
        return records

    def _validate_descriptor(self, value, body, key):
        if not isinstance(value, dict) or value.get("body") != body or value.get("tile") != list(key) or value.get("bounds_deg") != list(tile_bounds(key)):
            raise ValueError("terrain descriptor body, tile or bounds differ from the requested source cell")
        if value.get("identity", self.key) != self.key:
            raise ValueError("terrain descriptor belongs to another source identity")
        for name in ("center_m", "bounding_radius_m", "conservative_error_m", "minimum_m", "maximum_m", "source_spacing_deg", "texture_spacing_deg"):
            if name not in value or not np.isfinite(np.asarray(value[name], dtype=float)).all():
                raise ValueError(f"terrain descriptor has invalid {name}")
        if (
            np.asarray(value["center_m"]).shape != (3,)
            or value["bounding_radius_m"] <= 0
            or value["conservative_error_m"] < 0
            or value["minimum_m"] > value["maximum_m"]
            or min(value["source_spacing_deg"], value["texture_spacing_deg"]) <= 0
        ):
            raise ValueError("terrain descriptor geometry is invalid")
        for name in ("maximum_level", "texture_pixels"):
            if type(value.get(name)) is not int or value[name] < 0:
                raise ValueError(f"terrain descriptor has invalid {name}")
        if value["texture_pixels"] < 2 or not isinstance(value.get("error_components"), dict):
            raise ValueError("terrain descriptor lacks texture or source-error metadata")
        west, south, east, north = tile_bounds(key)
        expected = self.models[body].coordinates((west + east) / 2, (south + north) / 2)
        tolerance = knob("OBS_TERRAIN_CACHE_COORDINATE_TOL_M", 0.000001)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("terrain cache coordinate tolerance must be finite and positive")
        if not np.allclose(value["center_m"], expected, rtol=0, atol=tolerance):
            raise ValueError("terrain descriptor center differs from its retained source geometry")

    def _read_derived(self, path, body, key, kind):
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_bytes())
            self._validate_descriptor(value, body, key)
            if kind == "tile":
                if value.get("identity") != self.key or value.get("directory") != str(path.parent) or not isinstance(value.get("files"), list):
                    raise ValueError("terrain tile manifest identity is invalid")
                required = set(tile_artifact_names(body))
                files = value["files"]
                if {Path(row["path"]).name for row in files} != required or len(files) != len(required):
                    raise ValueError("terrain tile manifest does not contain its complete output set")
                for row in files:
                    file = Path(row["path"])
                    if file.parent != path.parent or (file.is_symlink() and not published_link(file)) or file.stat().st_size != row["bytes"] or sha256(file) != row["sha256"]:
                        raise ValueError(f"terrain tile derived artifact differs from its manifest: {file}")
            return value
        except (ValueError, KeyError, TypeError, UnicodeError, FileNotFoundError) as exc:
            sources = self._verify_repair_sources(body)
            quarantine = self.directory / "quarantine" / uuid.uuid4().hex
            quarantine.mkdir(parents=True)
            retained = []
            candidates = [path] + ([file for file in path.parent.iterdir() if file.suffix in (".png", ".npz", ".tif", ".npy")] if kind == "tile" else [])
            for file in candidates:
                if file.is_symlink() and not published_link(file):
                    raise ValueError(f"terrain cache repair refuses a symlink: {file}")
                target = quarantine / file.name
                shutil.copy2(file, target)
                retained.append({"original": str(file), "retained": str(target), "bytes": target.stat().st_size, "sha256": sha256(target)})
            source_manifest = self.directory / "manifest.json"
            implementation = {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256(__file__),
                "geometry_sha256": sha256(Path(__file__).with_name("terrain.py")),
                "numpy": np.__version__,
                "rasterio": rasterio.__version__,
            }
            receipt = {
                "schema": "observatory-terrain-cache-repair-v1",
                "utc": utc(),
                "source_identity": self.key,
                "source_manifest": {"path": str(source_manifest), "sha256": sha256(source_manifest)} if source_manifest.is_file() else None,
                "repair_implementation": implementation,
                "body": body,
                "tile": list(key),
                "kind": kind,
                "reason": f"{type(exc).__name__}: {exc}",
                "retained": retained,
                "verified_geometry_sources": sources,
                "action": "invalid derived manifest quarantined; regenerate with unchanged source geometry and resolution",
            }
            atomic_json(quarantine / "receipt.json", receipt)
            if sha256(path) != retained[0]["sha256"]:
                raise RuntimeError(f"terrain cache changed during quarantine: {path}")
            # regeneration writes real files; a link into the publication is dropped so nothing writes through it
            for file in candidates:
                if published_link(file):
                    file.unlink()
            path.unlink()
            print(
                f"Terrain derived cache repair body={body} tile={key} kind={kind} reason={receipt['reason']} receipt={quarantine / 'receipt.json'}; regenerating from verified source geometry",
                flush=True,
            )
            return None

    def _build_descriptor(self, body, key, cached):
        started = time.perf_counter()
        model = self.models[body]
        west, south, east, north = tile_bounds(key)
        fields = [model.elevation] + ([model.geoid] if model.geoid else [])
        minimum = 0.0
        maximum = 0.0
        for field in fields:
            x0 = max(0, int((west + 180) / 360 * field.width) - 1)
            x1 = min(field.width, int((east + 180) / 360 * field.width) + 2)
            y0 = max(0, int((90 - north) / 180 * field.height) - 1)
            y1 = min(field.height, int((90 - south) / 180 * field.height) + 2)
            samples = field.samples[y0:y1, x0:x1]
            field_min = float(np.min(samples))
            field_max = float(np.max(samples))
            poles = []
            if north == 90:
                poles.append(field.poles[0])
            if south == -90:
                poles.append(field.poles[1])
            if poles:
                field_min = min(field_min, *poles)
                field_max = max(field_max, *poles)
            minimum += field_min * field.factor
            maximum += field_max * field.factor
        center = model.coordinates((west + east) / 2, (south + north) / 2)
        angular = np.radians((east - west) + (north - south)) / 2
        flattening = 1 / model.inverse_flattening if model.inverse_flattening else 0.0
        curvature_radius = model.a / (1 - flattening)
        radius = (curvature_radius + max(abs(minimum), abs(maximum))) * min(2.0, angular) + maximum - minimum
        bound = self.interpolation_bound(model, (west, south, east, north))
        error = sum(bound[name] for name in ("height_residual_m", "ellipsoid_bilinear_bound_m", "height_normal_bound_m", "triangulation_bound_m"))
        source_spacing = 360 / model.elevation.width
        maximum_level = knob("OBS_TERRAIN_MAX_LEVEL", 18)
        pixels = self.tile_pixels(body, (west, south, east, north))
        result = {
            "schema": "observatory-terrain-descriptor-v1",
            "identity": self.key,
            "body": body,
            "tile": list(key),
            "bounds_deg": [west, south, east, north],
            "center_m": center.tolist(),
            "bounding_radius_m": radius,
            "conservative_error_m": error,
            "minimum_m": minimum,
            "maximum_m": maximum,
            "maximum_level": maximum_level,
            "source_spacing_deg": source_spacing,
            "texture_pixels": pixels,
            "texture_spacing_deg": (east - west) / pixels,
            "error_components": bound,
            "elapsed_s": time.perf_counter() - started,
        }
        atomic_json(cached, result)
        print(f"Terrain error bound body={body} tile={key} samples={bound['sample_count']} bound_m={error} elapsed_s={result['elapsed_s']}", flush=True)
        return result

    def interpolation_bound(self, model, bounds):
        west, south, east, north = bounds
        segments = self.segments
        mesh_lon = np.linspace(west, east, segments + 1)
        mesh_lat = np.linspace(south, north, segments + 1)
        fields = [model.elevation] + ([model.geoid] if model.geoid else [])
        longitude = [mesh_lon]
        latitude = [mesh_lat]
        for field in fields:
            lon = (np.arange(field.width) + 0.5) * 360 / field.width - 180
            lat = 90 - (np.arange(field.height) + 0.5) * 180 / field.height
            longitude.append(lon[(lon >= west) & (lon <= east)])
            latitude.append(lat[(lat >= south) & (lat <= north)])
        longitude = np.unique(np.concatenate(longitude))
        latitude = np.unique(np.concatenate(latitude))
        lon, lat = np.meshgrid(mesh_lon, mesh_lat)
        height = sum(field.sample(lon, lat) for field in fields)
        x = (longitude - west) / (east - west) * segments
        ix = np.minimum(np.floor(x).astype(int), segments - 1)
        dx = x - ix
        residual = 0.0
        count = 0
        rows = knob("OBS_TERRAIN_BOUND_ROWS", 64)
        for start in range(0, len(latitude), rows):
            block = latitude[start : start + rows]
            y = (block - south) / (north - south) * segments
            iy = np.minimum(np.floor(y).astype(int), segments - 1)
            dy = (y - iy)[:, None]
            lower = (1 - dx) * height[iy[:, None], ix] + dx * height[iy[:, None], ix + 1]
            upper = (1 - dx) * height[iy[:, None] + 1, ix] + dx * height[iy[:, None] + 1, ix + 1]
            interpolated = (1 - dy) * lower + dy * upper
            actual = sum(field.sample(longitude[None, :], block[:, None]) for field in fields)
            residual = max(residual, float(np.max(abs(actual - interpolated))))
            count += actual.size
        flattening = 1 / model.inverse_flattening if model.inverse_flattening else 0.0
        e2 = flattening * (2 - flattening)
        normal_max = model.a / np.sqrt(1 - e2)
        normal_first = model.a * e2 / (1 - e2) ** 1.5
        normal_second = normal_first + 3 * model.a * e2**2 / (1 - e2) ** 2.5
        lat_second = (1 + e2) * (normal_max + 2 * normal_first + normal_second)
        dl, dp = np.radians([(east - west) / segments, (north - south) / segments])
        ellipsoid = (normal_max * dl**2 + lat_second * dp**2) / 8
        corners = np.stack((height[:-1, :-1], height[:-1, 1:], height[1:, :-1], height[1:, 1:]))
        lower, upper = np.min(corners, axis=0), np.max(corners, axis=0)
        normal = float(np.max(abs((lower + upper) / 2))) * (dl**2 + dp**2) / 8 + float(np.max(upper - lower)) / 2 * (dl + dp)
        xyz = geodetic_xyz(lon, lat, height, model.a, model.inverse_flattening)
        cross = xyz[:-1, :-1] - xyz[:-1, 1:] - xyz[1:, :-1] + xyz[1:, 1:]
        triangulation = float(np.max(np.linalg.norm(cross, axis=-1))) / 4
        return {
            "height_residual_m": residual,
            "ellipsoid_bilinear_bound_m": float(ellipsoid),
            "height_normal_bound_m": normal,
            "triangulation_bound_m": triangulation,
            "sample_count": count,
            "method": "full union of native raster and mesh knots; scalar bilinear residual plus ellipsoid derivative, height-normal and either-diagonal triangulation bounds",
        }

    def tile_pixels(self, body, bounds):
        spacing = min(self.images[body].transform.a, -self.images[body].transform.e)
        return min(self.texture_size, max(2, math.ceil((bounds[2] - bounds[0]) / spacing)))

    def crop(self, source, bounds, size):
        """Crop one equirectangular source for a tile on the shared gutter and pixel grid, clamping rows past the poles to the last valid row."""
        west, south, east, north = bounds
        gutter = self.gutter
        n = size + 2 * gutter
        step = (east - west) / size
        west -= gutter * step
        north += gutter * step
        dataset = self.images[source]
        dx = dataset.transform.a
        dy = -dataset.transform.e
        window = Window((west + 540) / dx, (90 - north) / dy, n * step / dx, n * step / dy)
        pixels = dataset.read((1, 2, 3), window=window, out_shape=(3, n, n), resampling=Resampling.bilinear, boundless=True)
        lat = north - (np.arange(n) + 0.5) * step
        lon = west + (np.arange(n) + 0.5) * step
        valid = np.flatnonzero(abs(lat) <= 90)
        pixels[:, lat > 90, :] = pixels[:, valid[0] : valid[0] + 1, :]
        pixels[:, lat < -90, :] = pixels[:, valid[-1] : valid[-1] + 1, :]
        return np.moveaxis(pixels, 0, -1), np.meshgrid(lon, np.clip(lat, -90, 90))

    def texture(self, body, bounds, size=None):
        return self.crop(body, bounds, self.tile_pixels(body, bounds) if size is None else size)

    def night_texture(self, bounds, size):
        """Crop the night-light composite for one Earth tile on the colour tile's gutter and pixel grid, so the two textures share every texel."""
        return self.crop("EarthNight", bounds, size)[0]

    def build(self, body, key):
        out = self.directory / body / ("_".join(map(str, key)))
        manifest_path = out / "manifest.json"
        with derived_cache_lock(manifest_path):
            manifest = self._read_derived(manifest_path, body, key, "tile")
            if manifest is not None:
                print(f"Terrain tile cache hit body={body} tile={key} path={manifest_path} age_s={time.time() - manifest_path.stat().st_mtime}", flush=True)
                return manifest
            return self._build_tile(body, key, out, manifest_path)

    def _build_tile(self, body, key, out, manifest_path):
        started = time.perf_counter()
        out.mkdir(parents=True, exist_ok=True)
        model = self.models[body]
        descriptor = self.descriptor(body, key)
        bounds = descriptor["bounds_deg"]
        print(f"Terrain tile build body={body} tile={key} bounds={bounds}", flush=True)
        data = model.patch(bounds, self.segments)
        size = descriptor["texture_pixels"]
        gutter = self.gutter
        n = size + 2 * gutter
        data["uv"] = (data["uv"] * size + gutter) / n
        pixels, (lon, lat) = self.texture(body, bounds, size)
        temporary = out / (uuid.uuid4().hex + ".png")
        Image.fromarray(pixels).save(temporary)
        temporary.replace(out / "color.png")
        if body == "Earth":
            west, south, east, north = bounds
            longitude, latitude = np.meshgrid(np.linspace(west, east, self.segments + 1), np.linspace(south, north, self.segments + 1))
            height = model.geoid.sample(longitude, latitude)
            ocean = geodetic_xyz(longitude, latitude, height, model.a, model.inverse_flattening)
            data["ocean_points_m"] = (ocean - data["center_m"]).reshape(-1, 3)
            normals = geodetic_xyz(longitude, latitude, 0, 1.0, 0.0)
            data["ocean_normals"] = normals.reshape(-1, 3)
            water = (self.classify(lon, lat) == 0).astype(np.uint8) * 255
            temporary = out / (uuid.uuid4().hex + ".png")
            Image.fromarray(water).save(temporary)
            temporary.replace(out / "ocean.png")
            color, coverage = self.ocean.sample(lon, lat, pixels)
            temporary = out / "ocean_color.partial.tif"
            with uv_raster(temporary, "w", driver="GTiff", width=n, height=n, count=3, dtype="float32", compress="deflate", predictor=3) as texture:
                texture.write(np.moveaxis(color, -1, 0))
            temporary.replace(out / "ocean_color.tif")
            temporary = out / "ocean_coverage.partial.npy"
            np.save(temporary, coverage)
            temporary.replace(out / "ocean_coverage.npy")
            night = night_lights_above_floor(self.night_texture(bounds, size), self.night_floor)
            temporary = out / (uuid.uuid4().hex + ".png")
            Image.fromarray(night).save(temporary)
            temporary.replace(out / "night.png")
        temporary = out / "geometry.partial.npz"
        np.savez_compressed(temporary, **data)
        temporary.replace(out / "geometry.npz")
        files = [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in (out / name for name in tile_artifact_names(body))]
        manifest = {
            **descriptor,
            "files": files,
            "directory": str(out),
            "identity": self.key,
            "created_at": utc(),
            "elapsed_s": time.perf_counter() - started,
            "mesh": "unexaggerated measured terrain; no collision API",
            "ocean": "static EGM2008 geoid surface with full-resolution shoreline cutout; no daily tides, waves or sea ice",
        }
        if body == "Earth":
            manifest["ocean_color"] = {
                "source": self.ocean.identity,
                "reference_period": self.ocean.manifest["reference_period"],
                "missing_mode": self.ocean.missing,
                "mean_measured_coverage_on_water": float(coverage[water > 0].mean()) if np.any(water > 0) else None,
                "model": self.ocean.manifest["material"],
                "fallback": "NASA Blue Marble reference imagery is an appearance proxy, not measured reflectance or current conditions"
                if self.ocean.missing == "reference_imagery"
                else "unobserved pixels have no modeled water-leaving term; zero is not a water measurement",
            }
            manifest["night_lights"] = {
                "source": self.earth_layers["layers"]["night_lights"]["record"],
                "product": self.earth_layers["layers"]["night_lights"]["product"],
                "qualification": "2016 composite; reference appearance, not the lights of the simulation epoch",
            }
        atomic_json(manifest_path, manifest)
        print(f"Terrain tile ready body={body} tile={key} elapsed_s={manifest['elapsed_s']} path={manifest_path}", flush=True)
        return manifest

    def close(self):
        self.ocean.close()
        for dataset in self.images.values():
            dataset.close()
