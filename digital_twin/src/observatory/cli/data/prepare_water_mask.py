"""Rasterize retained shoreline hierarchies at the native Earth imagery spacing."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import shapefile
from rasterio.features import rasterize
from rasterio.transform import from_origin
from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, input_directory, knob, sha256, utc


def main(root):
    shoreline_path = input_directory(root, "surfaces") / "shorelines/manifest.json"
    source = json.loads(shoreline_path.read_text())
    imagery = sorted((input_directory(root, "surfaces") / "earth").glob("*_geo.tif"))[0]
    with rasterio.open(imagery) as image:
        dx, dy = image.res
        width = round(360 / dx)
        height = round(180 / dy)
    if not np.isclose(width * dx, 360) or not np.isclose(height * dy, 180):
        raise ValueError("Earth imagery does not tile a global angular grid")
    identity = {
        "source_manifest_sha256": sha256(shoreline_path),
        "imagery_spacing_deg": [dx, dy],
        "shape": [height, width],
        "code": sha256(__file__),
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
        "pyshp": shapefile.__version__,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = root / "outputs/terrain/water" / key
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if sha256(manifest["array"]) != manifest["array_sha256"]:
            raise ValueError("water mask cache checksum changed")
        print(f"Water mask cache hit path={manifest_path} created_at={manifest['created_at']} age_s={time.time() - manifest_path.stat().st_mtime}", flush=True)
        atomic_json(root / "outputs/terrain/water/latest.json", {"directory": str(out), "sha256": sha256(manifest_path)})
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    levels = []
    for level, value in ((1, 1), (5, 1), (2, 2), (3, 1), (4, 2)):
        file = next(item for item in source["files"] if Path(item["path"]).name == f"GSHHS_f_L{level}.shp")
        if sha256(file["path"]) != file["sha256"]:
            raise ValueError("shoreline source checksum changed")
        geometries = []
        bounds = []
        with shapefile.Reader(file["path"]) as reader:
            print(f"Water hierarchy loading level={level} polygons={len(reader)} source={file['path']}", flush=True)
            for shape in tqdm(reader.iterShapes(), total=len(reader), desc=f"Shoreline level {level}"):
                if shape is None:
                    raise ValueError("unexpected missing shoreline geometry")
                geometries.append(shape.__geo_interface__)
                bounds.append(shape.bbox)
        levels.append((level, value, np.asarray(bounds), geometries))
    temporary = out / "classes.partial.npy"
    checkpoint = out / "checkpoint.json"
    if temporary.exists() and checkpoint.exists():
        first_row = json.loads(checkpoint.read_text())["next_row"]
        array = np.load(temporary, mmap_mode="r+")
        if array.shape != (height, width):
            raise ValueError("partial water mask dimensions changed")
        print(f"Water mask resume row={first_row} path={temporary}", flush=True)
    else:
        first_row = 0
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(height, width))
        print(f"Water mask build native_shape={array.shape} classes=ocean,land,inland_water", flush=True)
    rows = knob("OBS_WATER_MASK_STRIPE_ROWS", 1024)
    for start in tqdm(range(first_row, height, rows), desc="Water mask latitude stripes"):
        count = min(rows, height - start)
        north = 90 - start * dy
        south = north - count * dy
        block = np.zeros((count, width), dtype=np.uint8)
        counts = {}
        for level, value, bounds, geometries in levels:
            selected = np.flatnonzero((bounds[:, 1] <= north) & (bounds[:, 3] >= south))
            counts[str(level)] = len(selected)
            if len(selected):
                rasterize(((geometries[i], value) for i in selected), out=block, transform=from_origin(-180, north, dx, dy), all_touched=False)
        array[start : start + count] = block
        array.flush()
        atomic_json(checkpoint, {"next_row": start + count, "updated_at": utc()})
        print(f"Water mask progress rows={start + count}/{height} selected_polygons={counts} elapsed_s={time.perf_counter() - started}", flush=True)
    del array
    final = out / "classes.npy"
    temporary.replace(final)
    classes = np.load(final, mmap_mode="r")
    counts = np.zeros(3, dtype=np.int64)
    for start in range(0, height, rows):
        counts += np.bincount(classes[start : start + rows].ravel(), minlength=3)
    manifest = {
        "identity": identity,
        "key": key,
        "array": str(final),
        "array_sha256": sha256(final),
        "shape": [height, width],
        "transform": list(from_origin(-180, 90, dx, dy)),
        "classes": {"0": "ocean", "1": "land including islands and Antarctic ice-front interior", "2": "inland water"},
        "counts": counts.tolist(),
        "source": source,
        "created_at": utc(),
        "elapsed_s": time.perf_counter() - started,
        "rule": "pixel-center polygon inclusion; L1 land, L5 Antarctic ice-front interior, L2 lakes, L3 islands, L4 ponds; ocean is complement",
        "limitations": "historic coastline registration and changing shorelines differ from imagery; inland water heights require terrain data; sea ice and daily tides are not encoded",
    }
    atomic_json(manifest_path, manifest)
    atomic_json(root / "outputs/terrain/water/latest.json", {"directory": str(out), "sha256": sha256(manifest_path)})
    print(f"Water mask complete counts={counts.tolist()} elapsed_s={manifest['elapsed_s']} manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
