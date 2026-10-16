"""What the camera could cover: camera-aware reach of a Group 1 target from its inspection shells.

Loads the pinned Group 1 scene (USD only, no simulator), its labelled surface samples and the inspector camera, and
reports per region and for the whole labelled surface: the area any aiming could see from the standoff shell (and from
the close-up radius), and what pointing at the target centre covers for several camera fields of view. CPU only; run
it inside a Slurm job.

  python -m launchers.run_coverage_reach --scene jwst --out reach.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="jwst", help="Group 1 scene mode (jwst, roman).")
    parser.add_argument("--viewpoints", type=int, default=600, help="Viewpoints per shell (Fibonacci sphere).")
    parser.add_argument("--out", default="", help="Optional JSON file for the result.")
    parser.add_argument("--write-cache", action="store_true",
                        help="Also store the reach mask (union of both shells) in autonomous/evaluation/coverage_reach_cache/, "
                             "where flights look it up to report camera coverage of the reachable area and its ceiling.")
    args = parser.parse_args(argv)

    from pxr import Usd, UsdGeom
    from autonomous.environment.definitions import FreeFlyerConfig
    from autonomous.evaluation.coverage_reach import reach, shell_viewpoints, summarize, write_reach_cache
    from interface.isaac.isaac_scene_loader import load_scene

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)            # the simulation stage's units and axis
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    loaded = load_scene(stage, scene_source="group1", simple_scene_usd_path="",
                        group1_scene_usd_path="", target_usd_path=None, mission=FreeFlyerConfig(),
                        group1_scene_mode=args.scene)
    geometry, mission = loaded.survey_geometry, loaded.mission
    half_fov = [math.degrees(math.atan(t)) for t in geometry.tan_half_fov]
    shells = {"standoff": mission.standoff_m, "close_up": mission.close_up_target_radius_m}
    result = {"scene": args.scene, "keepout_m": mission.keepout_m, "standoff_m": mission.standoff_m,
              "camera": {"half_fov_deg": half_fov, "half_diagonal_deg": math.degrees(math.atan(math.hypot(*geometry.tan_half_fov))),
                         "focal_pixels": [float(f) for f in geometry.focal_pixels]},
              "viewpoints_per_shell": args.viewpoints, "shells": {}}
    union = None
    for name, radius in shells.items():
        found = reach(geometry, shell_viewpoints(args.viewpoints, radius))
        result["shells"][name] = {"radius_m": radius, **summarize(geometry, found)}
        union = found["seen"] if union is None else union | found["seen"]
    labelled = geometry.region >= 0
    result["ceiling_fraction"] = float(geometry.weights_m2[union & labelled].sum() / geometry.weights_m2[labelled].sum())
    if args.write_cache:
        result["cache"] = str(write_reach_cache(geometry, union, scene=args.scene, shells=shells, viewpoints=args.viewpoints))
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
