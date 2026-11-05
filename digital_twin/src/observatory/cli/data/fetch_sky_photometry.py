"""Retain Gaia XP-derived optical fluxes and their validity flags for the selected sky."""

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
out = root / "photometry"
out.mkdir(parents=True, exist_ok=True)
schema = list(csv.DictReader((root / "gspc_schema.csv").open()))
fields = [row["column_name"] for row in schema if row["column_name"] == "source_id" or "_jkc_" in row["column_name"] or row["column_name"] == "c_star"]
endpoint = knob("OBS_GAIA_TAP_URL", "https://gea.esac.esa.int/tap-server/tap/sync")
selection = f"g.phot_g_mean_mag < {knob('OBS_GAIA_CATALOG_MAGNITUDE', 12.0):g}"
join = "FROM gaiadr3.gaia_source AS g JOIN gaiadr3.synthetic_photometry_gspc AS p ON g.source_id=p.source_id"


def retrieve(name, query):
    url = (
        endpoint + "?" + urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": knob("OBS_GAIA_SERVICE_MAXREC", 10000000), "QUERY": query})
    )
    return fetch(
        url,
        out / (name + ".csv"),
        {
            "query": query,
            "purpose": "Gaia XP synthetic Johnson-Kron-Cousins band fluxes; retain errors and validity flags",
            "documentation": "https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_spectroscopic_tables/ssec_dm_synthetic_photometry_gspc.html",
        },
    )


retrieve("count", f"SELECT COUNT(*) AS rows {join} WHERE {selection}")
expected = int(next(iter(next(csv.DictReader((out / "count.csv").open())).values())))
tiles = knob("OBS_GAIA_RA_TILES", 72)


def tile(index):
    query = (
        f"SELECT {','.join('p.' + name for name in fields)} {join} WHERE {selection} AND g.ra >= {360 * index / tiles} AND g.ra < {360 * (index + 1) / tiles}"
    )
    return retrieve(f"ra_{index:03d}", query)


with ThreadPoolExecutor(max_workers=knob("OBS_CATALOG_DOWNLOAD_WORKERS", 3)) as pool:
    manifests = list(pool.map(tile, range(tiles)))
ids = set()
missing = {}
count = 0
flags = {}
temporary = out / "selected.part"
target = out / "selected.csv"
with temporary.open("w") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for index in range(tiles):
        for row in csv.DictReader((out / f"ra_{index:03d}.csv").open()):
            if None in row or any(v is None for v in row.values()):
                raise ValueError("truncated synthetic-photometry response")
            if row["source_id"] in ids:
                raise ValueError("duplicate synthetic-photometry source")
            ids.add(row["source_id"])
            count += 1
            writer.writerow(row)
            for key, value in row.items():
                if value in ("", "null"):
                    missing[key] = missing.get(key, 0) + 1
                if key.endswith("_flag"):
                    flags.setdefault(key, {})[value] = flags.setdefault(key, {}).get(value, 0) + 1
if count != expected:
    raise ValueError(f"synthetic photometry is incomplete: rows={count} expected={expected}")
temporary.replace(target)
atomic_json(
    out / "audit.json",
    {
        "rows": count,
        "expected": expected,
        "sha256": sha256(target),
        "source_tiles": manifests,
        "missing": missing,
        "validity_flags": flags,
        "cleaning": "retain all selected rows, including invalid-band flags; downstream radiometry must respect each band validity domain",
    },
)
print(f"Sky photometry audit passed rows={count} expected={expected} path={target}", flush=True)
