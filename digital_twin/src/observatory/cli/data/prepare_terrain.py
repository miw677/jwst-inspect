"""Build full-resolution elevation caches with sourced body datums and explicit conventions."""

import argparse
import hashlib
import html
import json
import re
from pathlib import Path

import rasterio

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, input_directory, sha256
from observatory.inputs import fetch
from observatory.terrain import prepare_field


def text_of(path):
    return re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]*>", " ", path.read_text())))


def main(root):
    raw = input_directory(root, "surfaces")
    pages = []
    for url, name in [
        ("https://svs.gsfc.nasa.gov/4720/", "moon_kit_source.html"),
        ("https://earth-info.nga.mil/?action=wgs84&dir=wgs84", "wgs84_source.html"),
        ("https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/docs/1.2%20ETOPO%202022%20User%20Guide.pdf", "etopo2022_user_guide.pdf"),
    ]:
        pages.append(fetch(url, raw / name))
    wgs = text_of(raw / "wgs84_source.html")
    moon = text_of(raw / "moon_kit_source.html")
    a = float(re.search(r"Semi-major Axis a ([\d.]+) meters", wgs).group(1))
    inverse = float(re.search(r"Flattening Factor of the Earth 1/f ([\d.]+)", wgs).group(1))
    lunar_radius = float(re.search(r"sphere of radius ([\d.]+) km", moon).group(1)) * 1000
    common = {
        "extent_deg": [-180.0, -90.0, 180.0, 90.0],
        "sample_registration": "pixel centers; north-to-south rows; east-positive longitude",
        "interpolation": "bilinear sample-center interpolation with periodic longitude and polar-cap convergence to source-row mean",
        "missing_policy": "retain missing samples and reject affected geometry queries",
    }
    elevation = prepare_field(
        root,
        raw / "earth_surface_height_egm2008_m.tif",
        {
            **common,
            "source_unit_to_m": 1.0,
            "role": "surface topography and bathymetry; negative land elevations preserved",
            "vertical_datum": "EGM2008 orthometric height",
        },
    )
    geoid = prepare_field(
        root, raw / "earth_geoid_height_m.tif", {**common, "source_unit_to_m": 1.0, "role": "geoid undulation", "vertical_datum": "EGM2008 relative to WGS84"}
    )
    lunar = prepare_field(
        root, raw / "moon_height_km.tif", {**common, "source_unit_to_m": 1000.0, "role": "LOLA radial elevation", "vertical_datum": "lunar reference sphere"}
    )
    for field in [elevation, geoid]:
        transform = field["raster"]["transform"]
        height, width = field["raster"]["shape"]
        if abs(transform[0] * width - 360) > 1e-8 or abs(transform[4] * height + 180) > 1e-8 or transform[2] != -180 or transform[5] != 90:
            raise ValueError("Earth source does not match its expected global geodetic grid")
    bodies = {
        "Earth": {
            "reference": {
                "semi_major_m": a,
                "inverse_flattening": inverse,
                "source": pages[1],
                "frame": "WGS84 ECEF aligned with ITRF; native rotation uses ITRF93; realization differences are not terrain measurements",
            },
            "elevation": elevation,
            "geoid": geoid,
            "height_equation": "ellipsoidal height = orthometric height + geoid undulation",
            "water": "bathymetry retained; ocean and inland-water surface classification remains separate",
        },
        "Moon": {
            "reference": {
                "semi_major_m": lunar_radius,
                "inverse_flattening": 0.0,
                "source": pages[0],
                "frame": "lunar mean Earth/polar axis; native rotation uses MOON_ME_DE440_ME421",
            },
            "elevation": lunar,
            "color_limitations": "CGI Moon color imagery is aesthetically processed and partly inpainted; it is not a calibrated reflectance measurement",
        },
    }
    key = hashlib.sha256(json.dumps(bodies, sort_keys=True).encode()).hexdigest()
    directory = root / "outputs/terrain/definitions" / key
    manifest = {
        "key": key,
        "bodies": bodies,
        "pages": pages,
        "rasterio": rasterio.__version__,
        "status": "source coordinates prepared; native terrain and water acceptance pending",
    }
    atomic_json(directory / "manifest.json", manifest)
    atomic_json(root / "outputs/terrain/latest.json", {"directory": str(directory), "sha256": sha256(directory / "manifest.json")})
    print(f"Terrain definitions complete path={directory}/manifest.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
