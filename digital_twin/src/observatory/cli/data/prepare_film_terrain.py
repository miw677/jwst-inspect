"""Prefetch every terrain tile a film script will request, with one raster-holding process per worker."""

import argparse
from pathlib import Path

from observatory.film_terrain import prefetch

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--script", required=True, help="film script name under config/observatory or an absolute path")
    parser.add_argument("--workers", type=int, help="process count; defaults to OBS_TERRAIN_WORKERS")
    parser.add_argument("--samples", type=int, help="camera directions sampled per standoff view; defaults to OBS_FILM_TERRAIN_SPHERE_SAMPLES")
    parser.add_argument("--output", type=Path, help="manifest directory; defaults under outputs/terrain/film_prefetch")
    args = parser.parse_args()
    prefetch(args.attempt, args.script, args.workers, args.samples, args.output)
