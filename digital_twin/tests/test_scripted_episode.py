"""Tests for the adapted scripted episode: zone reading from a synthetic stage, the known-safe rollout, abort injection, and the smoke record."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import readable  # missing and untraversable paths both read as not mounted
from pxr import Gf, Sdf, Usd, UsdGeom

from programs import scripted_episode

KEEPOUT_M = 8.0
STANDOFF_M = 15.0
CORRIDOR_M = 40.0
TARGET_CENTRE = (2.0, -3.0, 4.0)
STEPS = 300
INJECT_STEP = 150
SEED = 50


def write_zone_stage(path: Path, *, derived_override: dict[str, float] | None = None, zone_scale: float = 1.0) -> Path:
    """A stage with three zone spheres carrying zone:derivedRadiusMeters and a unit cube target at TARGET_CENTRE."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    # a Scope carries no transform, so a scaled zones parent must be an Xform for the scale to compose
    if zone_scale != 1.0:
        zones = UsdGeom.Xform.Define(stage, "/World/Zones")
        UsdGeom.XformCommonAPI(zones).SetScale(Gf.Vec3f(zone_scale, zone_scale, zone_scale))
    else:
        UsdGeom.Scope.Define(stage, "/World/Zones")
    for name, radius in (("KeepOutShell", KEEPOUT_M), ("StandoffShell", STANDOFF_M), ("ApproachCorridor", CORRIDOR_M)):
        sphere = UsdGeom.Sphere.Define(stage, f"/World/Zones/{name}")
        sphere.GetRadiusAttr().Set(radius / zone_scale)
        derived = (derived_override or {}).get(name, radius)
        sphere.GetPrim().CreateAttribute("zone:derivedRadiusMeters", Sdf.ValueTypeNames.Float, custom=True).Set(derived)
    target = UsdGeom.Xform.Define(stage, "/World/Target")
    UsdGeom.XformCommonAPI(target).SetTranslate(Gf.Vec3d(*TARGET_CENTRE))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Target/Cube")
    corners = [Gf.Vec3f(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
    mesh.GetPointsAttr().Set(corners)
    mesh.GetFaceVertexCountsAttr().Set([4] * 6)
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 3, 2, 4, 5, 7, 6, 0, 1, 5, 4, 2, 3, 7, 6, 0, 2, 6, 4, 1, 3, 7, 5])
    environment = UsdGeom.Scope.Define(stage, "/World/Environment")
    far_cube = UsdGeom.Cube.Define(stage, "/World/Environment/Far")
    UsdGeom.XformCommonAPI(far_cube).SetTranslate(Gf.Vec3d(500.0, 0.0, 0.0))
    assert environment.GetPrim()
    stage.GetRootLayer().Save()
    return path


class TestZones:
    def test_radii_and_centre_come_from_the_stage(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "zones.usda")
        zones = scripted_episode.read_zones(
            scene, zones_scope="/World/Zones", keepout_prim="KeepOutShell", standoff_prim="StandoffShell", corridor_prim="ApproachCorridor", world_prim="/World", centre_exclude=("Zones", "Environment", "Looks"), relative_tolerance=1e-3
        )
        assert zones["keepout_m"] == pytest.approx(KEEPOUT_M)
        assert zones["standoff_m"] == pytest.approx(STANDOFF_M)
        assert zones["corridor_m"] == pytest.approx(CORRIDOR_M)
        assert zones["target_centre"] == pytest.approx(list(TARGET_CENTRE))
        assert zones["target_aabb_prims"] == ["/World/Target"]

    def test_world_scale_is_applied(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "scaled.usda", zone_scale=2.0)
        zones = scripted_episode.read_zones(
            scene, zones_scope="/World/Zones", keepout_prim="KeepOutShell", standoff_prim="StandoffShell", corridor_prim="ApproachCorridor", world_prim="/World", centre_exclude=("Zones", "Environment", "Looks"), relative_tolerance=1e-3
        )
        assert zones["keepout_m"] == pytest.approx(KEEPOUT_M)
        assert zones["details"]["keepout"]["world_scale"] == pytest.approx(2.0)

    def test_derived_radius_mismatch_fails(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "bad.usda", derived_override={"StandoffShell": STANDOFF_M * 1.01})
        with pytest.raises(ValueError, match="zone:derivedRadiusMeters"):
            scripted_episode.read_zones(
                scene, zones_scope="/World/Zones", keepout_prim="KeepOutShell", standoff_prim="StandoffShell", corridor_prim="ApproachCorridor", world_prim="/World", centre_exclude=("Zones", "Environment", "Looks"), relative_tolerance=1e-3
            )


class TestRollout:
    def test_injected_abort_fires_at_the_requested_step(self) -> None:
        cfg = scripted_episode.EpisodeConfig(keepout_m=KEEPOUT_M, standoff_m=STANDOFF_M, abort_m=KEEPOUT_M * 0.9, max_range_m=CORRIDOR_M)
        env = scripted_episode.InspectorEnv(num_envs=2, cfg=cfg, seed=SEED)
        records = scripted_episode.rollout(env, scripted_episode.ScriptedInspector(cfg), STEPS, abort_inject_step=INJECT_STEP, abort_inject_env=0, trace_every=50)
        assert records[0]["abort_fired_step"] == INJECT_STEP
        assert records[0]["abort_correct"] and records[0]["pass"]
        assert records[0]["abort_injected_distance_m"] < cfg.abort_m
        assert records[1]["abort_fired_step"] is None and records[1]["abort_correct"] and records[1]["pass"]
        assert all(record["keepout_entries"] == 0 for record in records)
        assert all(record["max_speed_mps"] <= cfg.vel_limit_mps for record in records)
        assert all(record["coverage_fraction"] > 0.0 for record in records)

    def test_fib_patches_are_unit_vectors(self) -> None:
        patches = scripted_episode.fib_sphere(64)
        assert patches.shape == (64, 3)
        assert np.allclose(np.linalg.norm(patches, axis=1), 1.0)


class TestProgram:
    @readable.needs("/data/groups/autonomous/jwst_inspect/autonomous/src/free_flyer_env.py")
    def test_cli_writes_a_passing_record(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        scene = write_zone_stage(tmp_path / "scene.usda")
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        for index in range(3):
            np.save(frames_dir / f"frame_{index:06d}__semantic_segmentation.npy", np.zeros((2, 2), np.uint32))
            (frames_dir / f"frame_{index:06d}.sidecar.json").write_text(
                json.dumps({"view": f"frame_{index:06d}", "buffers": {"rgb": {"path": "x.npy"}, "semantic_segmentation": {"path": f"frame_{index:06d}__semantic_segmentation.npy"}}}), encoding="utf-8"
            )
        (frames_dir / "unlabelled.sidecar.json").write_text(json.dumps({"view": "unlabelled", "buffers": {"rgb": {"path": "x.npy"}}}), encoding="utf-8")
        out = tmp_path / "downstream_smoke_records.json"
        code = scripted_episode.main(
            [
                "--scene", str(scene), "--episodes", "1", "--steps", str(STEPS), "--seed", str(SEED), "--abort-inject-step", str(INJECT_STEP), "--abort-fraction", "0.9",
                "--out", str(out), "--executed-by", "test_user", "--frames-dir", str(frames_dir), "--frames-required", "3", "--trace-every", "100",
            ]
        )
        assert code == 0
        record = json.loads(out.read_text(encoding="utf-8"))
        for key in ("executed_by", "executed_at_utc", "scene", "scene_sha256", "benchmark_labelled_frames", "frames", "autonomous_scripted_episodes", "episodes", "zones", "adapted_from", "config", "slots", "pass"):
            assert key in record, key
        assert record["executed_by"] == "test_user"
        assert record["benchmark_labelled_frames"] == 3 and len(record["frames"]) == 3
        assert record["frames"][0]["view"] == "frame_000000" and "semantic_segmentation" in record["frames"][0]["buffers"]
        assert record["autonomous_scripted_episodes"] == 1 and record["all_episodes_pass"]
        episode = record["episodes"][0]
        assert episode["keepout_entries"] == 0
        assert episode["max_speed_mps"] <= episode["vel_limit_mps"]
        assert episode["coverage_fraction"] > 0.0
        assert episode["abort_injected_step"] == INJECT_STEP and episode["abort_fired_step"] == INJECT_STEP and episode["abort_correct"]
        assert record["zones"]["keepout_m"] == pytest.approx(KEEPOUT_M) and record["zones"]["target_centre"] == pytest.approx(list(TARGET_CENTRE))
        assert {entry["path"] for entry in record["adapted_from"]} == {entry["path"] for entry in scripted_episode.ADAPTED_FROM}
        assert all(len(entry["sha256"]) == 64 for entry in record["adapted_from"])
        assert record["slots"] == {"benchmark_team_record": None, "autonomous_team_record": None}
        assert record["config"]["abort_m"] == pytest.approx(KEEPOUT_M * 0.9) and record["config"]["max_range_m"] == pytest.approx(CORRIDOR_M)
        captured = capsys.readouterr().out
        assert "[EPISODE start]" in captured and "[EPISODE done] status=MEASURED" in captured

    @readable.needs("/data/groups/autonomous/jwst_inspect/autonomous/src/free_flyer_env.py")
    def test_cli_fails_when_frames_are_short(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "scene.usda")
        empty = tmp_path / "empty"
        empty.mkdir()
        out = tmp_path / "record.json"
        code = scripted_episode.main(["--scene", str(scene), "--steps", "50", "--out", str(out), "--frames-dir", str(empty), "--frames-required", "1", "--trace-every", "25"])
        assert code == 1
        record = json.loads(out.read_text(encoding="utf-8"))
        assert record["pass"] is False and record["benchmark_labelled_frames"] == 0 and record["all_episodes_pass"]
