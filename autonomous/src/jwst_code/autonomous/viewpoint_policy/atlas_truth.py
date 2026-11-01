"""Truth layer of a viewpoint atlas: uniform poses on the safe shell and what the real survey geometry sees from each.

The pinned scene is composed exactly as the viewpoint-table builder composes it (pxr only, the flights' load_scene
path) and checked against the repository's viewpoint table, so the truth belongs to the scene the flights fly. Then
for D directions (fibonacci_sphere) at the mission standoff, the camera aimed at the mission origin with the
planner's own aim solver, it records the body pose and the surface samples the eight-family survey geometry sees
(the component-clear visibility the regional campaigns measure). The table's own candidates are recorded the same
way, for comparison.

    python -m autonomous.viewpoint_policy.atlas_truth OUT.npz [--directions 512] [--scene-mode jwst]
A python with pxr (the Isaac Lab or the Raster environment), a CPU job: about 0.2 s per pose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from autonomous.environment.flight_math import fibonacci_sphere
from autonomous.environment.surface_survey import aim_camera_rotation


def shell_poses(geometry, standoff_m: float, count: int):
    """(directions, positions, body rotations) of count uniform shell poses aiming the camera at the origin."""
    directions = np.asarray(fibonacci_sphere(count), dtype=float)
    positions = float(standoff_m) * directions
    rotations = np.stack([aim_camera_rotation(geometry, position, np.zeros(3)) for position in positions])
    return directions, positions, rotations


def visibility(geometry, positions, rotations, *, label: str = "poses", log=print) -> np.ndarray:
    """(P, S) booleans: the survey samples each pose sees."""
    started, rows = time.perf_counter(), []
    for k, (position, rotation) in enumerate(zip(positions, rotations)):
        rows.append(np.asarray(geometry.visible_samples(position, rotation), dtype=bool))
        if k % 100 == 0:
            log(f"[atlas truth] {label} {k + 1}/{len(positions)}: {int(rows[-1].sum())} samples visible, "
                f"{time.perf_counter() - started:.0f} s")
    return np.stack(rows)


def compose(scene_mode: str):
    """(loaded scene, eight-family survey geometry, verified repository viewpoint table) of the pinned scene."""
    from pxr import Usd, UsdGeom

    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.group1.viewpoint_table import read_viewpoint_table, verify_viewpoint_table
    from interface.isaac.isaac_scene_loader import DEFAULT_SIMPLE_SCENE_USD, load_scene

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    loaded = load_scene(stage, scene_source="group1", simple_scene_usd_path=DEFAULT_SIMPLE_SCENE_USD,
                        group1_scene_usd_path="", target_usd_path=None, mission=FreeFlyerConfig(),
                        group1_scene_mode=scene_mode, enable_region_inspection=True)
    geometry = loaded.regional_geometry_factory()
    table = read_viewpoint_table(scene_mode)
    verify_viewpoint_table(table, survey_geometry=loaded.survey_geometry, standoff_m=loaded.mission.standoff_m)
    return loaded, geometry, table


def build(out: Path, *, directions: int = 512, scene_mode: str = "jwst", log=print) -> dict:
    started = time.perf_counter()
    loaded, geometry, table = compose(scene_mode)
    standoff = float(loaded.mission.standoff_m)
    log(f"[atlas truth] scene composed, table verified, standoff {standoff:.3f} m, regions {geometry.region_names}, "
        f"{time.perf_counter() - started:.1f} s")
    unit, positions, rotations = shell_poses(geometry, standoff, directions)
    visible = visibility(geometry, positions, rotations, label="shell", log=log)
    table_positions = np.asarray(table["candidates"]["position_m"], dtype=float)
    table_rotations = np.asarray(table["candidates"]["body_rotation"], dtype=float)
    table_visible = visibility(geometry, table_positions, table_rotations, label="table", log=log)
    regions = np.asarray(geometry.region)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, directions=unit, positions_m=positions, rotations=rotations, visible=visible,
        table_positions_m=table_positions, table_rotations=table_rotations, table_visible=table_visible,
        sample_region=regions, sample_weight_m2=np.asarray(geometry.weights_m2),
        sample_points=np.asarray(geometry.points), region_names=np.asarray(geometry.region_names),
        mission_origin_m=np.asarray(loaded.mission_origin_m), camera_rotation=np.asarray(geometry.camera_rotation),
        camera_offset_m=np.asarray(geometry.camera_offset_m), standoff_m=standoff, table_sha256=table["table_sha256"])

    def per_region(mask):
        return {str(name): round(float(mask[regions == r].mean()), 3) for r, name in enumerate(geometry.region_names)}

    counts = visible.sum(1)
    return {"out": str(out), "directions": directions, "samples": int(visible.shape[1]),
            "visible_per_view": [int(counts.min()), int(np.median(counts)), int(counts.max())],
            "shell_union_per_region": per_region(visible.any(0)),
            "table_union_per_region": per_region(table_visible.any(0)),
            "seconds": round(time.perf_counter() - started, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--directions", type=int, default=512)
    parser.add_argument("--scene-mode", default="jwst")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.out, directions=args.directions, scene_mode=args.scene_mode,
                           log=lambda line: print(line, flush=True)), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
