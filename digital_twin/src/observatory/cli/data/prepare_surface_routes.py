"""Prepare complete source-backed surface routes on the CPU before native rendering."""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np

from observatory.coastal_navigation import CoastalNavigation
from observatory.common import atomic_json, knob, sha256
from observatory.ephemeris import Reference
from observatory.surface_route import SurfaceRoute, prepare_route
from observatory.terrain_tiles import TileFactory


def main(args):
    factory = TileFactory(args.attempt)
    config = json.loads((args.attempt / "outputs/config.json").read_text())
    ref = Reference(args.attempt, config)
    et = ref.epoch(config["epoch_utc"])
    states, _ = ref.states(et)
    camera = json.loads((args.attempt / "outputs/camera.json").read_text())
    if sha256(args.attempt / "outputs/solar_system_observatory.usdc") != camera["stage_sha256"]:
        raise ValueError("camera calibration belongs to a different stage")
    focal = camera["focal_length"]
    horizontal = camera["horizontal_aperture"]
    vertical = camera["vertical_aperture"]
    output = args.attempt / "outputs/validation/surface_routes" / uuid.uuid4().hex
    output.mkdir(parents=True)
    results = []
    print(
        f"Surface route CPU preparation job={os.environ.get('SLURM_JOB_ID')} python={sys.version} numpy={np.__version__} terrain={factory.key} output={output}",
        flush=True,
    )
    try:
        coast = CoastalNavigation(args.attempt) if not args.body or "Earth" in args.body else None
        for body in args.body or factory.models:
            if body not in factory.models:
                raise ValueError(f"no measured terrain for {body}")
            basis = ref.body_orientation(body, et)
            local = basis.T @ (states[ref.indices["Sun"], :3] - states[ref.indices[body], :3])
            lon = float(np.degrees(np.arctan2(local[1], local[0]))) if args.longitude is None else args.longitude
            lat = float(np.degrees(np.arctan2(local[2], np.hypot(local[0], local[1])))) if args.latitude is None else args.latitude
            heading = knob("OBS_FLYOVER_HEADING_DEG", 90.0)
            span = knob("OBS_FLYOVER_SPAN_DEG", 10.0)
            selection = {"mode": "explicit coordinates" if args.longitude is not None or args.latitude is not None else "subsolar point"}
            if body == "Earth" and args.longitude is None and args.latitude is None:
                chosen = coast.select(local, span, heading if "OBS_FLYOVER_HEADING_DEG" in os.environ else None)
                lon = chosen["longitude_deg"]
                lat = chosen["latitude_deg"]
                heading = chosen["heading_deg"]
                selection = chosen["selection"]
            route = SurfaceRoute(factory, body, lon, lat, heading, span, knob("OBS_SURFACE_ALTITUDE_M", 100000.0))
            prepared = prepare_route(
                route,
                knob("OBS_RENDER_WIDTH", 2560) * focal / horizontal,
                (horizontal / (2 * focal), vertical / (2 * focal)),
                output / (body + "_progress.json"),
            )
            manifest = Path(prepared["directory"]) / "manifest.json"
            results.append({"body": body, "path": str(manifest), "sha256": sha256(manifest), "selection": selection})
        atomic_json(
            output / "result.json",
            {
                "status": "prepared",
                "routes": results,
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "terrain_key": factory.key,
                "epoch_et": et,
                "python": sys.version,
                "numpy": np.__version__,
            },
        )
        print(f"Surface route CPU preparation complete path={output}/result.json", flush=True)
    finally:
        factory.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--body", action="append")
    parser.add_argument("--longitude", type=float)
    parser.add_argument("--latitude", type=float)
    main(parser.parse_args())
