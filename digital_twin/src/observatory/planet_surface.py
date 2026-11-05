"""Georeferenced global surface mosaics as planet base colour: read the GeoTIFF frame, audit coverage, and resample to an equirectangular texture on the device."""

from __future__ import annotations

import json
import math
import mmap
import struct
from pathlib import Path

import numpy as np

from .common import knob

# GeoTIFF tags (OGC GeoTIFF 1.1): model pixel scale, model tiepoint, GeoKey directory
PIXEL_SCALE, TIEPOINT, GEOKEYS, NODATA = 33550, 33922, 34735, 42113
TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8)}


def config(study):
    """The planet surface configuration of a package."""
    return json.loads((Path(study) / "config/observatory/planet_surfaces.json").read_text())


def _tags(path):
    """The first image directory of a classic or BigTIFF file as {tag: values}, read without decoding pixels."""
    with Path(path).open("rb") as stream:
        head = stream.read(16)
        order = {b"II": "<", b"MM": ">"}[head[:2]]
        version = struct.unpack(order + "H", head[2:4])[0]
        big = version == 43
        if version not in (42, 43):
            raise ValueError(f"{path} is not a TIFF (version {version})")
        offset = struct.unpack(order + ("Q" if big else "I"), head[8:16] if big else head[4:8])[0]
        stream.seek(offset)
        count = struct.unpack(order + ("Q" if big else "H"), stream.read(8 if big else 2))[0]
        entry = 20 if big else 12
        tags = {}
        raw = stream.read(count * entry)
        for i in range(count):
            block = raw[i * entry : (i + 1) * entry]
            tag, kind = struct.unpack(order + "HH", block[:4])
            n = struct.unpack(order + ("Q" if big else "I"), block[4 : 12 if big else 8])[0]
            fmt, size = TYPES[kind]
            inline = block[12:] if big else block[8:]
            if n * size <= len(inline):
                data = inline[: n * size]
            else:
                where = struct.unpack(order + ("Q" if big else "I"), inline)[0]
                here = stream.tell()
                stream.seek(where)
                data = stream.read(n * size)
                stream.seek(here)
            tags[tag] = data.rstrip(b"\0").decode("ascii", "replace") if fmt == "s" else list(struct.unpack(order + fmt * n, data))
    return {"order": order, "bigtiff": big, "tags": tags}


def frame(path, sphere_radius_m):
    """Size, sample layout and geographic extent of a simple-cylindrical GeoTIFF on a sphere of the given radius."""
    read = _tags(path)
    t = read["tags"]
    width, height = t[256][0], t[257][0]
    bits, samples = t[258][0], t.get(277, [1])[0]
    compression = t.get(259, [1])[0]
    scale, tie = t.get(PIXEL_SCALE), t.get(TIEPOINT)
    if scale is None or tie is None:
        raise ValueError(f"{path} carries no GeoTIFF pixel scale and tiepoint; refusing to assume a georeference")
    # projected metres to degrees on the mosaic's sphere; a degree-unit file reads directly
    metres = abs(scale[0]) > 1.0
    to_deg = (180.0 / (math.pi * sphere_radius_m)) if metres else 1.0
    west, north = (tie[3] - tie[0] * scale[0]) * to_deg, (tie[4] + tie[1] * scale[1]) * to_deg
    east, south = west + width * scale[0] * to_deg, north - height * scale[1] * to_deg
    nodata = t.get(NODATA)
    return {
        "width": width,
        "height": height,
        "bits_per_sample": bits,
        "samples_per_pixel": samples,
        "compression": compression,
        "bigtiff": read["bigtiff"],
        "tiled": 322 in t,
        "rows_per_strip": t.get(278, [height])[0],
        "strip_offsets": len(t.get(273, [])),
        "pixel_scale": scale[:2],
        "tiepoint": tie[:6],
        "units": "metres" if metres else "degrees",
        "extent_deg": {"west": west, "east": east, "north": north, "south": south},
        "nodata": None if nodata is None else float(nodata),
        "byte_order": read["order"],
    }


def check_global(geo, tolerance_deg=None):
    """Refuse a mosaic that is not a whole-globe simple-cylindrical map from -180 to 180 and 90 to -90 with a 2:1 raster."""
    tol = float(knob("OBS_PLANET_SURFACE_EXTENT_TOL_DEG", 0.01) if tolerance_deg is None else tolerance_deg)
    e = geo["extent_deg"]
    problems = [f"{name} {e[name]:.6f} against {want}" for name, want in (("west", -180.0), ("east", 180.0), ("north", 90.0), ("south", -90.0)) if abs(e[name] - want) > tol]
    if geo["width"] != 2 * geo["height"]:
        problems.append(f"raster {geo['width']}x{geo['height']} is not 2:1")
    if problems:
        raise ValueError(f"mosaic is not a global equirectangular map within {tol} deg: {'; '.join(problems)}")
    return {"extent_tolerance_deg": tol, "extent_deg": e, "raster": [geo["width"], geo["height"]]}


def read_band(path, geo):
    """The single 8-bit band of an uncompressed stripped mosaic, memory-mapped from disk without decoding."""
    if geo["compression"] != 1 or geo["tiled"] or geo["bits_per_sample"] != 8 or geo["samples_per_pixel"] != 1:
        raise ValueError(f"mosaic layout compression={geo['compression']} tiled={geo['tiled']} bits={geo['bits_per_sample']} samples={geo['samples_per_pixel']} needs a TIFF decoder this recipe does not carry")
    t = _tags(path)["tags"]
    offsets, counts = np.asarray(t[273], dtype=np.int64), np.asarray(t[279], dtype=np.int64)
    contiguous = bool(np.all(offsets[1:] == offsets[:-1] + counts[:-1]))
    if not contiguous or int(counts.sum()) != geo["width"] * geo["height"]:
        raise ValueError(f"mosaic strips are not one contiguous {geo['width']}x{geo['height']} block")
    handle = Path(path).open("rb")
    view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    return np.frombuffer(view, dtype=np.uint8, count=geo["width"] * geo["height"], offset=int(offsets[0])).reshape(geo["height"], geo["width"])


def audit(band, nodata, pole_deg=None, rows_per_chunk=None):
    """No-data share overall, in each pole cap and in latitude bands, counted on the device chunk by chunk."""
    import cupy as cp

    height = band.shape[0]
    pole = float(knob("OBS_PLANET_SURFACE_POLE_CAP_DEG", 5.0) if pole_deg is None else pole_deg)
    chunk = int(knob("OBS_PLANET_SURFACE_AUDIT_ROWS", 2048) if rows_per_chunk is None else rows_per_chunk)
    bands = int(knob("OBS_PLANET_SURFACE_AUDIT_BANDS", 18))
    cap_rows = int(round(height * pole / 180.0))
    missing_rows = np.zeros(height, dtype=np.int64)
    minimum, maximum, total = 255, 0, 0.0
    for start in range(0, height, chunk):
        block = cp.asarray(band[start : start + chunk])
        empty = block == int(nodata) if nodata is not None else cp.zeros(block.shape, dtype=bool)
        missing_rows[start : start + block.shape[0]] = cp.asnumpy(empty.sum(axis=1))
        valid = block[~empty]
        if valid.size:
            minimum, maximum = min(minimum, int(valid.min())), max(maximum, int(valid.max()))
            total += float(valid.sum(dtype=cp.float64))
    width = band.shape[1]
    edges = np.linspace(0, height, bands + 1).astype(int)
    per_band = [{"north_deg": 90.0 - 180.0 * a / height, "south_deg": 90.0 - 180.0 * b / height, "nodata_fraction": float(missing_rows[a:b].sum() / ((b - a) * width))} for a, b in zip(edges[:-1], edges[1:], strict=False)]
    valid_count = band.size - int(missing_rows.sum())
    return {
        "nodata_value": nodata,
        "nodata_fraction": float(missing_rows.sum() / band.size),
        "north_cap_nodata_fraction": float(missing_rows[:cap_rows].sum() / (cap_rows * width)),
        "south_cap_nodata_fraction": float(missing_rows[height - cap_rows :].sum() / (cap_rows * width)),
        "pole_cap_deg": pole,
        "valid_min": minimum,
        "valid_max": maximum,
        "valid_mean": total / max(valid_count, 1),
        "latitude_bands": per_band,
    }


def check_coverage(record, maximum=None, cap_maximum=None):
    """Refuse a mosaic whose no-data share, overall or in either pole cap, exceeds its knob."""
    overall = float(knob("OBS_PLANET_SURFACE_MAX_NODATA", 0.001) if maximum is None else maximum)
    caps = float(knob("OBS_PLANET_SURFACE_MAX_CAP_NODATA", 0.01) if cap_maximum is None else cap_maximum)
    failures = []
    if record["nodata_fraction"] > overall:
        failures.append(f"no-data {record['nodata_fraction']:.6f} over {overall}")
    for side in ("north", "south"):
        if record[f"{side}_cap_nodata_fraction"] > caps:
            failures.append(f"{side} cap no-data {record[f'{side}_cap_nodata_fraction']:.6f} over {caps}")
    return {"passed": not failures, "failures": failures, "max_nodata_fraction": overall, "max_cap_nodata_fraction": caps}


def texture(band, nodata, width, rows_per_chunk=None):
    """Area-average the mosaic to an integer-factor equirectangular grey texture on the device, excluding no-data pixels from each mean."""
    import cupy as cp

    height, full = band.shape
    factor = full // width if width else 0
    if not factor or full % width or height % factor:
        raise ValueError(f"texture width {width} is not an integer divisor of the {full}x{height} mosaic in both axes")
    out_h = height // factor
    rows = int(knob("OBS_PLANET_SURFACE_RESAMPLE_ROWS", 4096) if rows_per_chunk is None else rows_per_chunk)
    rows -= rows % factor
    result = np.empty((out_h, width), dtype=np.uint8)
    empty_cells = 0
    for start in range(0, height, rows):
        block = cp.asarray(band[start : start + rows]).astype(cp.float32)
        mask = (block != float(nodata)) if nodata is not None else cp.ones(block.shape, dtype=bool)
        h = block.shape[0] // factor
        values = cp.where(mask, block, 0.0).reshape(h, factor, width, factor).sum(axis=(1, 3))
        counts = mask.reshape(h, factor, width, factor).sum(axis=(1, 3))
        empty_cells += int((counts == 0).sum())
        mean = cp.where(counts > 0, values / cp.maximum(counts, 1), 0.0)
        result[start // factor : start // factor + h] = cp.asnumpy(cp.clip(cp.rint(mean), 0, 255).astype(cp.uint8))
    return result, {"factor": factor, "texture": [width, out_h], "empty_cells": empty_cells, "method": "unweighted area mean of valid source pixels per output cell on the device"}
