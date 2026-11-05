"""Compile audited sky catalogs without inventing missing astrometry or distances."""

import argparse
import csv
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.astrometry import CATALOG_DTYPE
from observatory.common import atomic_json, input_directory, knob, sha256
from observatory.inputs import fetch

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
a = p.parse_args()
root = input_directory(a.attempt, "sky")
out = a.attempt / "outputs/sky/catalog"
out.mkdir(parents=True, exist_ok=True)
audit = json.loads((root / "catalog_audit.json").read_text())
if sha256(root / "gaia_selected.csv") != audit["sha256"]:
    raise ValueError("Gaia input no longer matches its completeness audit")
magnitude = knob("OBS_GAIA_CATALOG_MAGNITUDE", 12.0)
hip_limit = knob("OBS_HIPPARCOS_MAGNITUDE", 6.0)
query = f"SELECT h.hip,x.source_id,x.angular_distance,x.number_of_neighbours,x.xm_flag,g.phot_g_mean_mag FROM public.hipparcos AS h JOIN gaiadr3.hipparcos2_best_neighbour AS x ON h.hip=x.original_ext_source_id JOIN gaiadr3.gaia_source AS g ON x.source_id=g.source_id WHERE h.vmag < {hip_limit:g} AND g.phot_g_mean_mag < {magnitude:g}"
endpoint = knob("OBS_GAIA_TAP_URL", "https://gea.esac.esa.int/tap-server/tap/sync")
url = endpoint + "?" + urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": knob("OBS_GAIA_SERVICE_MAXREC", 10000000), "QUERY": query})
match_source = fetch(url, root / "hipparcos_gaia_matches.csv", {"query": query, "purpose": "official crossmatch prevents counting catalog sources twice"})
matches = list(csv.DictReader((root / "hipparcos_gaia_matches.csv").open()))
matched = {int(row["hip"]) for row in matches}
hip_rows = list(csv.DictReader((root / "hipparcos_bright.csv").open()))
supplement = [row for row in hip_rows if int(row["hip"]) not in matched]
records = np.empty(audit["rows"] + len(supplement), dtype=CATALOG_DTYPE)
for name in records.dtype.names:
    records[name] = 0 if records.dtype[name].kind in "iu" else np.nan


def number(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", "null", None) else np.nan


mapping = {
    "epoch_jyear": "ref_epoch",
    "parallax_mas": "parallax",
    "parallax_error_mas": "parallax_error",
    "pmra_cosdec_mas_yr": "pmra",
    "pmdec_mas_yr": "pmdec",
    "radial_velocity_km_s": "radial_velocity",
    "magnitude": "phot_g_mean_mag",
    "flux": "phot_g_mean_flux",
    "blue_magnitude": "phot_bp_mean_mag",
    "red_magnitude": "phot_rp_mean_mag",
    "ruwe": "ruwe",
}
last = time.monotonic()
with (root / "gaia_selected.csv").open() as f:
    for i, row in enumerate(csv.DictReader(f)):
        records["source_id"][i] = int(row["source_id"])
        records["ra_rad"][i] = np.radians(number(row, "ra"))
        records["dec_rad"][i] = np.radians(number(row, "dec"))
        for dest, source in mapping.items():
            records[dest][i] = number(row, source)
        if time.monotonic() - last >= knob("OBS_CATALOG_PROGRESS_S", 10.0):
            print(f"Catalog compile rows={i + 1} expected={audit['rows']}", flush=True)
            last = time.monotonic()
if i + 1 != audit["rows"]:
    raise ValueError("Gaia row count changed during compilation")
for i, row in enumerate(supplement, start=audit["rows"]):
    records["catalog"][i] = 1
    records["source_id"][i] = int(row["hip"])
    records["epoch_jyear"][i] = 1991.25
    records["ra_rad"][i] = np.radians(number(row, "ra"))
    records["dec_rad"][i] = np.radians(number(row, "de"))
    for dest, source in {
        "parallax_mas": "plx",
        "parallax_error_mas": "e_plx",
        "pmra_cosdec_mas_yr": "pmra",
        "pmdec_mas_yr": "pmde",
        "magnitude": "vmag",
        "blue_magnitude": "btmag",
        "red_magnitude": "vtmag",
    }.items():
        records[dest][i] = number(row, source)
usable = np.isfinite(records["ra_rad"]) & np.isfinite(records["dec_rad"]) & np.isfinite(records["epoch_jyear"]) & np.isfinite(records["magnitude"])
unlocated = records[~usable]
atomic_json(
    out / "unlocated.json",
    {
        "records": [
            {
                "catalog": int(row["catalog"]),
                "source_id": int(row["source_id"]),
                "reason": "source has no usable celestial position or photometry; no position invented",
            }
            for row in unlocated
        ]
    },
)
records = records[usable]
tiles = knob("OBS_SKY_CATALOG_RA_TILES", 72)
indices = np.floor((records["ra_rad"] % (2 * np.pi)) * tiles / (2 * np.pi)).astype(int)
outputs = []
for tile in range(tiles):
    selected = records[indices == tile]
    selected = selected[np.argsort(selected["magnitude"], kind="stable")]
    path = out / f"ra_{tile:03d}.npy"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, selected, allow_pickle=False)
    tmp.replace(path)
    outputs.append(
        {"path": str(path), "rows": len(selected), "sha256": sha256(path), "ra_min_rad": 2 * np.pi * tile / tiles, "ra_max_rad": 2 * np.pi * (tile + 1) / tiles}
    )
atomic_json(
    out / "manifest.json",
    {
        "schema": "observatory-sky-catalog-v1",
        "gaia_rows": audit["rows"],
        "hipparcos_rows": len(hip_rows),
        "hipparcos_matches": len(matched),
        "hipparcos_supplement_rows": len(supplement),
        "unlocated_rows": len(unlocated),
        "duplicate_policy": "omit Hipparcos entries with an official Gaia DR3 best-neighbour association inside the retained Gaia selection; preserve neighbour multiplicity and match flags in the source",
        "missing_policy": "retain NaN; unsupported distance has no 3D realization; unavailable motion and radial velocity remain flagged at query time; unlocated entries are recorded separately and retained in the original catalogs",
        "photometry": {"0": "Gaia DR3 G mean flux in e-/s, G/BP/RP Vega magnitudes", "1": "Hipparcos Johnson V and Tycho BT/VT magnitudes; no G flux invented"},
        "sources": {"gaia_sha256": audit["sha256"], "hipparcos_sha256": sha256(root / "hipparcos_bright.csv"), "crossmatch": match_source},
        "tiles": outputs,
    },
)
print(f"Catalog ready rows={len(records)} Gaia={audit['rows']} Hipparcos_supplement={len(supplement)} tiles={tiles} path={out}", flush=True)
