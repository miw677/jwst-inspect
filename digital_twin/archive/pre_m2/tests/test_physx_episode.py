"""Tests for the host-side parts of the PhysX episode: spawn determinism, coverage math, session and probe authoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from programs import physx_episode
from programs.scripted_episode import EpisodeConfig, fib_sphere
from tests.test_scripted_episode import KEEPOUT_M, STANDOFF_M, TARGET_CENTRE, write_zone_stage

CFG = EpisodeConfig(keepout_m=KEEPOUT_M, standoff_m=STANDOFF_M, standoff_band_m=3.0)
ZONES = {"target_centre": list(TARGET_CENTRE)}
SEED = 50


class TestSpawnAndCoverage:
    def test_spawn_is_deterministic_and_on_the_standoff_shell(self) -> None:
        first = physx_episode.spawn_position(ZONES, CFG, SEED)
        second = physx_episode.spawn_position(ZONES, CFG, SEED)
        assert np.array_equal(first, second)
        radius = float(np.linalg.norm(first - np.asarray(TARGET_CENTRE)))
        assert CFG.standoff_m - CFG.standoff_band_m <= radius <= CFG.standoff_m + CFG.standoff_band_m
        assert not np.array_equal(first, physx_episode.spawn_position(ZONES, CFG, SEED + 1))

    def test_coverage_marks_the_facing_patch_only_inside_the_band(self) -> None:
        patches = fib_sphere(CFG.n_patches)
        empty = np.zeros(CFG.n_patches, bool)
        on_shell = physx_episode.update_coverage(empty, patches[0] * CFG.standoff_m, patches, CFG)
        assert on_shell[0] and on_shell.sum() >= 1
        far = physx_episode.update_coverage(empty, patches[0] * CFG.standoff_m * 3.0, patches, CFG)
        assert not far.any()
        assert not empty.any()


class TestAuthoring:
    def test_session_stage_holds_the_dynamic_inspector_over_the_scene(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "scene.usda")
        overlay = Usd.Stage.Open(str(scene))
        UsdPhysics.Scene.Define(overlay, "/World/PhysicsScene").CreateGravityMagnitudeAttr().Set(0.0)
        overlay.GetRootLayer().Save()
        spawn = np.asarray(TARGET_CENTRE) + np.asarray([STANDOFF_M, 0.0, 0.0])
        stage = physx_episode.author_session_stage(tmp_path / "session.usda", scene, inspector_prim="/World/Inspector", inspector_radius_m=0.5, mass_kg=12.0, spawn=spawn)
        body = stage.GetPrimAtPath("/World/Inspector")
        assert body.HasAPI(UsdPhysics.RigidBodyAPI) and body.HasAPI(UsdPhysics.MassAPI)
        assert body.GetAttribute("physics:mass").Get() == pytest.approx(12.0)
        translate = UsdGeom.XformCommonAPI(body).GetXformVectors(Usd.TimeCode.Default())[0]
        assert list(translate) == pytest.approx(list(spawn))
        collider = stage.GetPrimAtPath("/World/Inspector/Collider")
        assert collider.IsA(UsdGeom.Sphere) and collider.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Sphere(collider).GetRadiusAttr().Get() == pytest.approx(0.5)
        assert stage.GetPrimAtPath("/World/Zones/KeepOutShell")

    def test_missing_physics_scene_fails_before_authoring(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "bare.usda")
        with pytest.raises(ValueError, match="UsdPhysics.Scene"):
            physx_episode.author_session_stage(tmp_path / "session.usda", scene, inspector_prim="/World/Inspector", inspector_radius_m=0.5, mass_kg=12.0, spawn=np.zeros(3))

    def test_probe_carries_velocity_and_contact_report(self, tmp_path: Path) -> None:
        scene = write_zone_stage(tmp_path / "scene.usda")
        overlay = Usd.Stage.Open(str(scene))
        UsdPhysics.Scene.Define(overlay, "/World/PhysicsScene")
        overlay.GetRootLayer().Save()
        stage = physx_episode.author_session_stage(tmp_path / "session.usda", scene, inspector_prim="/World/Inspector", inspector_radius_m=0.5, mass_kg=12.0, spawn=np.zeros(3))
        physx_episode.author_probe(stage, probe_prim="/World/ContactProbe", position=np.asarray([1.0, 2.0, 3.0]), velocity=np.asarray([0.0, 0.0, -2.0]), radius_m=0.1, mass_kg=1.0)
        probe = stage.GetPrimAtPath("/World/ContactProbe")
        assert probe.HasAPI(UsdPhysics.RigidBodyAPI)
        # the host registry lacks PhysxSchema, so the applied listing is checked on the authored metadata
        assert "PhysxContactReportAPI" in probe.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
        velocity = probe.GetAttribute("physics:velocity").Get()
        assert list(velocity) == pytest.approx([0.0, 0.0, -2.0])
        assert probe.GetAttribute("physxContactReport:threshold").Get() == pytest.approx(0.0)
        collider = stage.GetPrimAtPath("/World/ContactProbe/Collider")
        assert collider.HasAPI(UsdPhysics.CollisionAPI)


class TestParser:
    def test_defaults_are_knob_driven_and_paths_required(self) -> None:
        parser = physx_episode.build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(["--scene", "s.usd", "--contract", "c.json", "--out-dir", "o", "--report", "r.json"])
        assert args.steps > 0 and args.dt_s > 0 and args.probe_speed_mps > 0
        assert args.inspector_prim == "/World/Inspector" and args.probe_prim == "/World/ContactProbe"
