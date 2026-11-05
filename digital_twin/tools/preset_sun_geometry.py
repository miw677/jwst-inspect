"""Measure each lighting preset of a published target release against the mission contract's shield-to-Sun ceiling: the angle between the craft's sunward body axis and the direction to the preset's Sun, the regime that angle puts the craft in, and whether flight can reach it; writes data/calibration/evaluation_lighting_<target>.json (G1-04, G1-27, OI-20)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom

TEAM_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contract_ceiling(contract: Path, entry_id: str) -> dict:
    """The contract entry that bounds the shield-to-Sun angle."""
    document = yaml.safe_load(contract.read_text(encoding="utf-8"))
    for section in document.values():
        if isinstance(section, list):
            for entry in section:
                if isinstance(entry, dict) and entry.get("id") == entry_id:
                    return entry
    raise KeyError(f"{contract} carries no entry {entry_id!r}")


def regime(angle_deg: float, ceiling_deg: float) -> str:
    """The regime an angle between the sunward axis and the Sun puts the craft in: inside the flight ceiling, past it on the sunward hemisphere, or with the Sun on the cold side."""
    if angle_deg <= ceiling_deg:
        return "flight_attitude"
    return "off_attitude_sunward" if angle_deg <= 90.0 else "cold_side_sunlit"


def measure(target: str, stage_path: Path, frames_path: Path, contract: Path, ceiling_id: str, variant_prim: str, variant_set: str, sun_prim: str) -> dict:
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    stage_sha = sha256(stage_path)
    if frames.get("scene_package_sha256") != stage_sha:
        raise RuntimeError(f"{frames_path} was computed on a package hashing {frames.get('scene_package_sha256')}, not on {stage_path} ({stage_sha}); its sunward axis does not apply")
    sunward = Gf.Vec3d(*frames["sunward_asset"]).GetNormalized()
    ceiling = contract_ceiling(contract, ceiling_id)
    ceiling_deg = float(ceiling["value"])
    stage = Usd.Stage.Open(str(stage_path))
    variants = stage.GetPrimAtPath(variant_prim).GetVariantSets().GetVariantSet(variant_set)
    presets = {}
    for name in variants.GetVariantNames():
        # the selection lives on the session layer, so no published layer is edited even in memory
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            variants.SetVariantSelection(name)
        light = stage.GetPrimAtPath(sun_prim)
        if not light.IsValid():
            raise RuntimeError(f"preset {name!r} composes no {sun_prim}")
        world = UsdGeom.Xformable(light).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        # a distant light emits along its local minus z, so the Sun sits along its local plus z
        to_sun = world.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
        angle = math.degrees(math.acos(max(-1.0, min(1.0, Gf.Dot(sunward, to_sun)))))
        presets[name] = {"to_sun_stage": [round(v, 6) for v in to_sun], "sunward_angle_deg": round(angle, 2), "regime": regime(angle, ceiling_deg), "flight_reachable": angle <= ceiling_deg}
        print(f"[preset sun] target={target} preset={name} sunward_angle_deg={angle:.2f} ceiling_deg={ceiling_deg} regime={presets[name]['regime']} reachable={presets[name]['flight_reachable']}", flush=True)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        variants.ClearVariantSelection()
    reachable = sorted(name for name, row in presets.items() if row["flight_reachable"])
    return {"schema": "evaluation_lighting_v1", "target": target, "task_cards": ["G1-04", "G1-27"], "open_item": "OI-20",
            "stage": str(stage_path), "stage_sha256": stage_sha, "mission_frames": str(frames_path.relative_to(TEAM_ROOT)), "sunward_asset": [round(v, 6) for v in sunward],
            "ceiling": {"contract": str(contract.relative_to(TEAM_ROOT)), "id": ceiling_id, "value_deg": ceiling_deg, "classification": ceiling.get("classification"), "source": ceiling.get("source")},
            "regimes": {"flight_attitude": f"the Sun within {ceiling_deg:g} deg of the sunward axis, the attitude the mission contract allows in flight",
                        "off_attitude_sunward": f"the Sun past the {ceiling_deg:g} deg ceiling but still on the sunward hemisphere",
                        "cold_side_sunlit": "the Sun on the cold side, lighting the optics; unreachable in flight"},
            "presets": presets, "flight_reachable": reachable,
            "measured": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "none"), "tool": "tools/preset_sun_geometry.py"}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--stage", type=Path, required=True, help="the published release root, by its pinned versions/<version> path")
    parser.add_argument("--frames", type=Path, default=None, help="the target's mission frames record; default data/calibration/mission_frames_<target>.json")
    parser.add_argument("--contract", type=Path, default=TEAM_ROOT / "interface" / "v2" / "mission_contract_v1_3.yaml")
    parser.add_argument("--ceiling-id", default="shield_sun_angle_max")
    parser.add_argument("--variant-prim", default="/World/Environment")
    parser.add_argument("--variant-set", default="lighting")
    parser.add_argument("--sun-prim", default="/World/Environment/Sun")
    parser.add_argument("--out", type=Path, default=None, help="default data/calibration/evaluation_lighting_<target>.json")
    args = parser.parse_args(argv)
    if "current" in args.stage.parts:
        raise SystemExit(f"--stage names a current pointer ({args.stage}); measure a pinned version")
    frames = args.frames or TEAM_ROOT / "data" / "calibration" / f"mission_frames_{args.target}.json"
    record = measure(args.target, args.stage, frames, args.contract, args.ceiling_id, args.variant_prim, args.variant_set, args.sun_prim)
    out = args.out or TEAM_ROOT / "data" / "calibration" / f"evaluation_lighting_{args.target}.json"
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(f"[evaluation lighting] target={args.target} reachable={record['flight_reachable']} out={out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
