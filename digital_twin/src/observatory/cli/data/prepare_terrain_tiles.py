"""Prefetch complete planetary root coverage and requested measured-detail tiles."""

import argparse
from pathlib import Path

from tqdm import tqdm

from observatory.layout import package_root

study = package_root()
from observatory.terrain_tiles import TileFactory, repair_descriptors, roots


def main(root, tiles):
    factory = TileFactory(root)
    try:
        requests = [(body, key) for body in factory.models for key in roots()]
        for value in tiles:
            body, level, x, y = value.split(":")
            requests.append((body, (int(level), int(x), int(y))))
        for body, key in tqdm(requests, desc="Terrain tile prefetch"):
            factory.build(body, key)
        print(f"Terrain tiles prefetched count={len(requests)} directory={factory.directory}", flush=True)
    finally:
        factory.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--tile", action="append", default=[])
    parser.add_argument("--repair-cache", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--repair-evidence", type=Path)
    args = parser.parse_args()
    if args.repair_cache:
        if not args.inventory or not args.repair_evidence or args.tile:
            parser.error("repair requires --inventory and --repair-evidence, without --tile")
        repair_descriptors(args.attempt, args.repair_cache, args.inventory, args.repair_evidence)
    else:
        if args.inventory or args.repair_evidence:
            parser.error("repair inputs require --repair-cache")
        main(args.attempt, args.tile)
