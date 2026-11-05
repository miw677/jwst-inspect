"""Prebuild the annotation path importance pyramid for every calendar year a film crosses, so the native session only loads cache hits."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from observatory.common import atomic_json, utc
from observatory.ephemeris import Reference
from observatory.orbit_context import load_or_build_pyramid, pyramid_identity_for
from observatory.paths import reference_paths


def main(root, years, output):
    root = Path(root)
    config = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, config)
    curve_keys = [(frame, body["name"]) for frame in config["frames"] for body in config["bodies"]]
    started = time.perf_counter()
    rows = []
    for year in years:
        print(f"Path pyramid preparation year={year} curves={len(curve_keys)}", flush=True)
        manifest = reference_paths(root, reference, year)
        source = Path(manifest["path"])
        key, payload = pyramid_identity_for(source)
        directory = root / "outputs/paths_pyramid" / key
        paths = dict(np.load(source, allow_pickle=False))
        built, origin = load_or_build_pyramid(directory, payload, paths, year, curve_keys, log=lambda line: print(line, flush=True))
        rows.append({"year": year, "paths": str(source), "pyramid": str(directory / "importance.npz"), "curves": len(built), "source": origin})
        print(f"Path pyramid year={year} {origin} curves={len(built)} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    output = Path(output) if output else root / "outputs/paths_pyramid" / f"prefetch_{utc().replace(':', '').replace('-', '')[:15]}.json"
    atomic_json(output, {"schema": "observatory-path-pyramid-prefetch-v1", "utc": utc(), "years": rows, "elapsed_s": time.perf_counter() - started})
    print(f"Path pyramid preparation finished years={[row['year'] for row in rows]} manifest={output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--year", type=int, action="append", required=True, help="calendar year; repeat for every year the film crosses")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.attempt, args.year, args.output)
