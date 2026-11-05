"""Fetch the Horizons vector tables the solar-system demo needs, over windows wide enough for launch-to-orbit replay.

Every window is a knob (DT_<NAME>); the defaults are the Horizons coverage bounds probed on 2026-09-17 (JWST from
2021-12-25 13:01 TDB, Roman 2026-08-30 11:59 to 2026-10-12 13:01 TDB), rounded inward to the shared 6 h grid. The
tables land in one raw directory with a manifest (path, sha256, source, retrieved-at, rows) that
flight_physics_validation reads through DT_DEMO_RAW_DIR, so the validation and the stages consume the same bytes.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import flightstate  # noqa: E402


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=knob("DT_DEMO_RAW_DIR", f"/data/scratch/{os.environ.get('USER', 'apmc5')}/digital_twin/raw/demo_ephemerides_v1"))
    parser.add_argument("--api-url", default=knob("DT_HORIZONS_API_URL", "https://ssd.jpl.nasa.gov/api/horizons.api"))
    parser.add_argument("--step", default=knob("DT_HORIZONS_STEP", "6 h"))
    parser.add_argument("--timeout-s", type=float, default=float(knob("DT_HORIZONS_TIMEOUT_S", "120")))
    parser.add_argument("--jwst-command", default=knob("DT_JWST_HORIZONS_COMMAND", "-170"))
    parser.add_argument("--roman-command", default=knob("DT_ROMAN_HORIZONS_COMMAND", "-211"))
    parser.add_argument("--moon-command", default=knob("DT_MOON_HORIZONS_COMMAND", "301"))
    parser.add_argument("--jwst-start", default=knob("DT_JWST_FETCH_START_TDB", "2021-12-25 18:00:00"))
    parser.add_argument("--jwst-stop", default=knob("DT_JWST_FETCH_STOP_TDB", "2026-12-31 00:00:00"))
    parser.add_argument("--roman-start", default=knob("DT_ROMAN_FETCH_START_TDB", "2026-08-30 12:00:00"))
    parser.add_argument("--roman-stop", default=knob("DT_ROMAN_FETCH_STOP_TDB", "2026-10-12 12:00:00"))
    args = parser.parse_args()
    out = Path(args.out)
    raw = out / "horizons_raw"
    manifest = out / "manifest.csv"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[DEMO EPHEMERIDES] out={out} step={args.step} jwst={args.jwst_start}..{args.jwst_stop} roman={args.roman_start}..{args.roman_stop} moon={args.jwst_start}..{args.jwst_stop}", flush=True)
    jobs = (
        ("jwst_vectors_sun", args.jwst_command, "500@10", args.jwst_start, args.jwst_stop),
        ("jwst_vectors_earth", args.jwst_command, "500@399", args.jwst_start, args.jwst_stop),
        ("roman_vectors_sun", args.roman_command, "500@10", args.roman_start, args.roman_stop),
        ("roman_vectors_earth", args.roman_command, "500@399", args.roman_start, args.roman_stop),
        ("moon_vectors_earth", args.moon_command, "500@399", args.jwst_start, args.jwst_stop),
    )
    summary = {}
    for dataset, command, center, start, stop in jobs:
        frame = flightstate.fetch_horizons_vectors(api_url=args.api_url, command=command, center=center, start_tdb=start, stop_tdb=stop, step=args.step, dataset=dataset, out_csv=out / f"{dataset}.csv", raw_dir=raw, manifest_csv=manifest, timeout_s=args.timeout_s)
        summary[dataset] = (len(frame), str(frame["datetime_tdb"].iloc[0]), str(frame["datetime_tdb"].iloc[-1]))
        print(f"[DEMO EPHEMERIDES] {dataset} rows={len(frame)} first={summary[dataset][1]} last={summary[dataset][2]}", flush=True)
    jwst = flightstate.merge_states(flightstate.load_horizons_csv(out / "jwst_vectors_sun.csv"), flightstate.load_horizons_csv(out / "jwst_vectors_earth.csv"), float(knob("DT_AU_IN_METRES", "149597870700.0")))
    roman = flightstate.merge_states(flightstate.load_horizons_csv(out / "roman_vectors_sun.csv"), flightstate.load_horizons_csv(out / "roman_vectors_earth.csv"), float(knob("DT_AU_IN_METRES", "149597870700.0")))
    print(f"[DEMO EPHEMERIDES] merged jwst_rows={len(jwst)} roman_rows={len(roman)} manifest={manifest} elapsed_s={time.time() - t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
