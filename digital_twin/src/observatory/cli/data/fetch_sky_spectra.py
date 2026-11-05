"""Retrieve all available sampled Gaia spectra for the retained magnitude selection."""

import argparse
import csv
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, knob, sha256
from observatory.inputs import fetch


def main(attempt, stage):
    root = fetch_directory(attempt, "sky") / "spectra"
    root.mkdir(parents=True, exist_ok=True)
    tap = knob("OBS_GAIA_TAP_URL", "https://gea.esac.esa.int/tap-server/tap/sync")
    endpoint = knob("OBS_GAIA_DATALINK_URL", "https://gea.esac.esa.int/data-server/data")
    selection = f"phot_g_mean_mag < {knob('OBS_GAIA_CATALOG_MAGNITUDE', 12.0)} AND has_xp_sampled = 't'"
    source = "https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_spectroscopic_tables/ssec_dm_xp_sampled_mean_spectrum.html"

    def query(name, expression):
        params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": knob("OBS_GAIA_SERVICE_MAXREC", 10000000), "QUERY": expression}
        return fetch(tap + "?" + urlencode(params), root / f"{name}.csv", {"query": expression, "selection": selection, "source_documentation": source})

    query("count", f"SELECT COUNT(*) AS rows FROM gaiadr3.gaia_source WHERE {selection}")
    tiles = knob("OBS_GAIA_RA_TILES", 72)

    def index_tile(i):
        return query(
            f"index_{i:03d}", f"SELECT source_id FROM gaiadr3.gaia_source WHERE {selection} AND ra >= {360 * i / tiles} AND ra < {360 * (i + 1) / tiles}"
        )

    with ThreadPoolExecutor(max_workers=knob("OBS_CATALOG_DOWNLOAD_WORKERS", 3)) as pool:
        index_records = list(pool.map(index_tile, range(tiles)))
    ids = []
    for i in range(tiles):
        with (root / f"index_{i:03d}.csv").open() as f:
            ids.extend(int(row["source_id"]) for row in csv.DictReader(f))
    with (root / "count.csv").open() as f:
        expected = int(next(iter(next(csv.DictReader(f)).values())))
    if len(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError("spectral index is truncated or duplicated")
    ids = np.sort(np.asarray(ids, dtype=np.int64))
    atomic_json(
        root / "index.json",
        {
            "rows": len(ids),
            "expected": expected,
            "selection": selection,
            "raw_tiles": index_records,
            "sampling_nm": {"first": 336, "last": 1020, "step": 2, "source": source},
            "flux_unit": "W m-2 nm-1",
            "full_source_selection_preserved": True,
        },
    )
    print(f"Spectral index complete rows={len(ids)} path={root}/index.json", flush=True)
    if stage == "index":
        return
    batch_size = knob("OBS_GAIA_SPECTRUM_BATCH", 5000)
    if not 1 <= batch_size <= 5000:
        raise ValueError("Gaia documented data-link batch limit is 5000 sources")
    batches = [ids[start : start + batch_size] for start in range(0, len(ids), batch_size)]
    if stage == "probe":
        batches = batches[:1]

    def retrieve(item):
        index, selected = item
        started = time.perf_counter()
        params = {
            "RETRIEVAL_TYPE": "XP_SAMPLED",
            "ID": ",".join(map(str, selected)),
            "RELEASE": "Gaia DR3",
            "DATA_STRUCTURE": "RAW",
            "FORMAT": "csv",
            "USE_ZIP_ALWAYS": "true",
        }
        path = root / "bundles" / f"{index:06d}.zip"
        record = fetch(
            endpoint, path, {"source_documentation": source, "rows_requested": len(selected), "sampling_index": str(root / "index.json")}, data=params
        )
        with zipfile.ZipFile(path) as bundle:
            names = [name for name in bundle.namelist() if name.endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"unexpected spectral bundle members: {names}")
            with bundle.open(names[0]) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream)))
        returned = [int(row["source_id"]) for row in rows]
        if sorted(returned) != selected.tolist():
            raise ValueError(f"spectral bundle {index} returned different source identities")
        for row in rows:
            for field in ("flux", "flux_error"):
                values = np.fromstring(row[field].strip("()[]"), sep=",")
                if len(values) != 343 or not np.isfinite(values).all():
                    raise ValueError(f"invalid sampled spectrum {row['source_id']} {field}")
        result = {
            "index": index,
            "rows": len(rows),
            "path": str(path),
            "sha256": record["sha256"],
            "elapsed_s": time.perf_counter() - started,
            "bytes": record["bytes"],
        }
        atomic_json(path.with_suffix(".audit.json"), result)
        print(f"Spectra bundle validated index={index} rows={len(rows)} elapsed_s={result['elapsed_s']} path={path}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=knob("OBS_SPECTRA_DOWNLOAD_WORKERS", 3)) as pool:
        records = list(pool.map(retrieve, enumerate(batches)))
    count = sum(row["rows"] for row in records)
    if stage == "all" and count != expected:
        raise ValueError("full spectral archive is incomplete")
    atomic_json(
        root / (stage + "_audit.json"),
        {
            "stage": stage,
            "rows": count,
            "expected_full_rows": expected,
            "bundles": records,
            "complete_selection": stage == "all" and count == expected,
            "index_sha256": sha256(root / "index.json"),
        },
    )
    print(f"Spectra retrieval complete stage={stage} rows={count} expected_full_rows={expected} path={root}/{stage}_audit.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--stage", choices=["index", "probe", "all"], default="all")
    args = parser.parse_args()
    main(args.attempt, args.stage)
