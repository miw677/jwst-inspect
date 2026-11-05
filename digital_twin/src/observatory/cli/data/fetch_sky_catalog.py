"""Retrieve complete magnitude-selected Gaia records and audit the service row count."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, knob, sha256
from observatory.inputs import fetch

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
root = fetch_directory(a.attempt, "sky")
root.mkdir(parents=True, exist_ok=True)
endpoint = knob("OBS_GAIA_TAP_URL", "https://gea.esac.esa.int/tap-server/tap/sync")
magnitude = knob("OBS_GAIA_CATALOG_MAGNITUDE", 12.0)
ceiling = knob("OBS_GAIA_SERVICE_MAXREC", 10000000)
selection = f"phot_g_mean_mag < {magnitude}"
columns = (
    "source_id,ref_epoch,ra,dec,parallax,parallax_error,pmra,pmdec,radial_velocity,phot_g_mean_mag,phot_g_mean_flux,phot_bp_mean_mag,phot_rp_mean_mag,ruwe"
)
queries = {
    "gaia_count": f"SELECT COUNT(*) AS rows FROM gaiadr3.gaia_source WHERE {selection}",
    "hipparcos_schema": "SELECT column_name,datatype,unit,description FROM tap_schema.columns WHERE table_name='public.hipparcos'",
    "hipparcos_bright": f"SELECT hip,ra,de,plx,e_plx,pmra,pmde,vmag,btmag,vtmag FROM public.hipparcos WHERE vmag < {knob('OBS_HIPPARCOS_MAGNITUDE', 6.0)}",
}


def retrieve(item):
    name, query = item
    url = endpoint + "?" + urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": ceiling, "QUERY": query})
    return fetch(
        url, root / f"{name}.csv", {"query": query, "selection": selection, "purpose": "astrometric and photometric sky; missing distances remain explicit"}
    )


for item in queries.items():
    retrieve(item)
tiles = knob("OBS_GAIA_RA_TILES", 72)
tile_queries = {
    f"gaia_ra_{i:03d}": f"SELECT {columns} FROM gaiadr3.gaia_source WHERE {selection} AND ra >= {360 * i / tiles} AND ra < {360 * (i + 1) / tiles}"
    for i in range(tiles)
}
with ThreadPoolExecutor(max_workers=knob("OBS_CATALOG_DOWNLOAD_WORKERS", 3)) as pool:
    records = list(pool.map(retrieve, tile_queries.items()))
count = list(csv.DictReader((root / "gaia_count.csv").open()))
expected = int(next(iter(count[0].values())))
merged = root / "gaia_selected.csv"
temporary = merged.with_suffix(".part")
ids = set()
missing = {}
total = 0
with temporary.open("w") as output:
    writer = csv.DictWriter(output, fieldnames=columns.split(","))
    writer.writeheader()
    for name in tile_queries:
        with (root / f"{name}.csv").open() as f:
            for row in csv.DictReader(f):
                if row["source_id"] in ids:
                    raise ValueError("duplicate Gaia source identifier")
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"truncated catalog row in {name}")
                ids.add(row["source_id"])
                total += 1
                writer.writerow(row)
                for field, value in row.items():
                    if value in ("", "null"):
                        missing[field] = missing.get(field, 0) + 1
if total != expected:
    raise ValueError(f"Gaia response truncated: retrieved={total} expected={expected}")
temporary.replace(merged)
atomic_json(
    root / "catalog_audit.json",
    {
        "expected": expected,
        "rows": total,
        "duplicates": 0,
        "missing": missing,
        "magnitude_limit": magnitude,
        "sha256": sha256(merged),
        "raw_tiles": records,
        "cleaning": "retain every selected row; partition the query by nonoverlapping RA tiles; do not replace missing astrometry or distance with fabricated values",
    },
)
print(f"Gaia source audit passed: rows={total} expected={expected} missing={missing}", flush=True)
