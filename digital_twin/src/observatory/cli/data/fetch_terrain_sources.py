"""Retain the matching ETOPO surface and geoid products for datum-correct terrain."""

import argparse
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory
from observatory.inputs import fetch


def main(root):
    directory = fetch_directory(root, "surfaces")
    products = {"surface": ("60s_surface_elev_gtif", "earth_surface_height_egm2008_m.tif"), "geoid": ("60s_geoid_gtif", "earth_geoid_height_m.tif")}
    records = []
    for product, (folder, name) in products.items():
        url = f"https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/{folder}/ETOPO_2022_v1_60s_N90W180_{product}.tif"
        records.append(
            fetch(
                url,
                directory / name,
                {
                    "role": f"ETOPO 2022 {product}; retain native global samples",
                    "horizontal_reference": "WGS 84 geodetic longitude/latitude",
                    "vertical_reference": "EGM2008 orthometric surface height" if product == "surface" else "geoid undulation relative to WGS 84 ellipsoid",
                    "source_index": f"https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/{folder}/",
                    "license": "NOAA public scientific data; cite ETOPO 2022",
                },
            )
        )
        atomic_json(directory / "terrain_datum_sources.json", records)
    print(f"Terrain datum sources ready products={len(records)} path={directory / 'terrain_datum_sources.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
