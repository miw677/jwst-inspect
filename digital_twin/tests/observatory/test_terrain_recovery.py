"""Preserve physical and rendered state while retrying repaired terrain preparation."""

import ast
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
import uuid
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade

STUDY = Path(__file__).resolve().parents[2]
from observatory.common import atomic_json, knob, sha256, utc
from observatory.provider_runtime import immutable, serializable
from observatory.terrain_planner import TerrainPlanner
from observatory.terrain_tiles import roots


def runtime_type():
    path = STUDY / "src/observatory/terrain_runtime.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TerrainRuntime")
    node.body = [
        n
        for n in node.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in (
            "retry_after_repair",
            "preload",
            "pinned_pending",
            "evict",
            "update",
            "commit_uploads",
            "commit_available",
            "record_commit",
            "author",
            "_begin_author_normal_diagnostics",
            "retry_normal_diagnostic_cleanup",
            "stitch",
            "_record_stitch_diagnostics",
            "poll_normal_diagnostics",
            "_normal_diagnostic_error",
            "atmosphere_record",
            "refresh_atmosphere_sun",
        )
    ]
    helpers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in (
            "_array_evidence",
            "_attribute_agrees",
            "_mesh_evidence",
            "_mesh_at_evidence",
            "_fabric_mesh_evidence",
            "mesh",
            "texture_input",
            "night_texture_path",
            "default_ocean_roughness",
            "author_tile",
        )
    ]
    namespace = {
        "__package__": "observatory",
        "os": os,
        "json": json,
        "TerrainPlanner": TerrainPlanner,
        "roots": roots,
        "time": time,
        "knob": knob,
        "np": np,
        "Sdf": Sdf,
        "UsdGeom": UsdGeom,
        "Usd": Usd,
        "UsdShade": UsdShade,
        "Gf": Gf,
        "Tf": Tf,
        "hashlib": hashlib,
        "uuid": uuid,
        "atomic_json": atomic_json,
        "utc": utc,
        "sha256": sha256,
        "Path": Path,
        "serializable": serializable,
    }
    exec(compile(ast.Module(body=helpers + [node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["TerrainRuntime"]


def no_atmosphere():
    """The state __init__ gives a runtime whose stage carries no Earth atmosphere shell."""
    return {"atmosphere_resolved": True, "atmosphere": None, "sun_direction": None, "sun_checked": 0.0, "lit_shaders": set()}


class TerrainRecoveryTests(unittest.TestCase):
    def setUp(self):
        kind = runtime_type()
        self.terrain = kind.__new__(kind)
        self.terrain.ocean_request = None
        self.terrain.ocean_tile_ready = Mock(return_value=True)
        self.terrain.runtime = SimpleNamespace(playing=False, transition=None, flyover=None, tour=None, capture_hold=None, activity=Mock(), snapshot=object())
        for name, value in dict(
            closed=False,
            external_uploads={},
            prepared_tile=None,
            stitch_future=None,
            stitch_visible=set(),
            authored_geometry={},
            committed_this_update=False,
            commit_started=time.perf_counter(),
            failure="JSONDecodeError: retained empty descriptor",
            future=None,
            factory=SimpleNamespace(models={"Earth": object()}, build=Mock()),
            pending_key=("Earth", (2, 1, 1)),
            loaded={("Earth", (0, 0, 0)): object()},
            visible={("Earth", (0, 0, 0))},
            geometry=object(),
            plan=object(),
            queue=[],
            last_plan=1.0,
            **no_atmosphere(),
        ).items():
            setattr(self.terrain, name, value)

    def test_preload_pins_tiles_ahead_of_the_camera_and_survives_a_new_plan(self):
        terrain = self.terrain
        terrain.failure = None
        terrain.pending_key = None
        terrain.pinned = set()
        terrain.metrics = {}
        terrain.queue = [("Earth", (1, 0, 0))]
        receipt = terrain.preload({"Earth": [[0, 0, 0], [3, 5, 2], [1, 0, 0]]})
        self.assertEqual(receipt, {"requested": 3, "resident": 1, "queued": 2, "pinned": 3})
        self.assertEqual(terrain.queue, [("Earth", (1, 0, 0)), ("Earth", (3, 5, 2))])
        self.assertEqual(set(terrain.pinned_pending()), {("Earth", (1, 0, 0)), ("Earth", (3, 5, 2))})
        with self.assertRaisesRegex(ValueError, "unknown surface model"):
            terrain.preload({"Pluto": [[0, 0, 0]]})
        # a camera-driven plan replaces the queue but keeps pinned tiles that are not resident yet
        terrain.update_ocean = Mock()
        terrain.ocean_tile_ready = Mock(return_value=True)
        plan = Future()
        plan.set_result(
            {
                "requests": [("Earth", (2, 2, 2))],
                "desired": {("Earth", (0, 0, 0))},
                "source_resolution_limited": False,
                "maximum_bound_px": 1.0,
                "selection_started": 5.0,
            }
        )
        terrain.future = plan
        terrain.pool = Mock()
        terrain.route_release_started = None
        terrain.route_desired = set()
        terrain.route_tiles = set()
        terrain.route_body = None
        terrain.stitch = Mock()
        terrain.coverage = Mock(return_value={("Earth", (0, 0, 0))})
        terrain.runtime.stage = SimpleNamespace(GetPrimAtPath=lambda path: SimpleNamespace(), RemovePrim=Mock())
        terrain.update()
        self.assertEqual(terrain.pending_key, ("Earth", (2, 2, 2)), "the plan's own request is built first")
        self.assertIn(("Earth", (3, 5, 2)), terrain.queue)
        self.assertIn(("Earth", (1, 0, 0)), terrain.queue)
        # pinned tiles are never evicted, however many hidden tiles are kept
        terrain.loaded.update({("Earth", (3, 5, 2)): SimpleNamespace(GetPath=lambda: "/T"), ("Earth", (4, 0, 0)): SimpleNamespace(GetPath=lambda: "/U")})
        terrain.geometry = {key: object() for key in terrain.loaded}
        terrain.manifests = {}
        terrain.ocean_bound_manifests = {}
        terrain.commit_started = time.perf_counter()
        terrain.committed_this_update = False
        with patch.dict(os.environ, {"OBS_TERRAIN_KEEP_HIDDEN_TILES": "0"}):
            terrain.evict()
        self.assertIn(("Earth", (3, 5, 2)), terrain.loaded)
        self.assertNotIn(("Earth", (4, 0, 0)), terrain.loaded)

    def test_retry_preserves_geometry_and_physical_state(self):
        terrain = self.terrain
        retained = {name: getattr(terrain, name) for name in ("factory", "loaded", "geometry", "visible")}
        snapshot = terrain.runtime.snapshot
        prior = terrain.retry_after_repair()
        self.assertIn("JSONDecodeError", prior["failure"])
        self.assertIsNone(terrain.failure)
        self.assertIsNone(terrain.pending_key)
        for name, value in retained.items():
            self.assertIs(getattr(terrain, name), value)
        self.assertIs(terrain.runtime.snapshot, snapshot)
        self.assertIs(terrain.planner.factory, terrain.factory)
        terrain.runtime.activity.emit.assert_called_once()

    def test_sun_direction_refresh_waits_for_the_tolerance(self):
        terrain = self.terrain
        stage = Usd.Stage.CreateInMemory()
        earth = UsdGeom.Xform.Define(stage, "/World/Bodies/Earth").AddTranslateOp()
        earth.Set(Gf.Vec3d(1.5e8, 0.0, 0.0))
        UsdGeom.Xform.Define(stage, "/World/Bodies/Sun").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        shader = UsdShade.Shader.Define(stage, "/World/Looks/Land/Surface")
        shader.CreateInput("sun_direction", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(-1.0, 0.0, 0.0))
        terrain.runtime = SimpleNamespace(stage=stage)
        terrain.atmosphere = {"identity_key": "0" * 64}
        terrain.sun_direction = np.array([-1.0, 0.0, 0.0])
        terrain.lit_shaders = {"/World/Looks/Land/Surface", "/World/Looks/Unloaded/Surface"}
        # an orbital step below the tolerance writes nothing
        earth.Set(Gf.Vec3d(1.5e8, 1.5e8 * np.tan(np.radians(0.01)), 0.0))
        terrain.refresh_atmosphere_sun()
        self.assertEqual(tuple(shader.GetInput("sun_direction").Get()), (-1.0, 0.0, 0.0))
        # past it every live lit shader takes the new direction and unloaded ones leave the registry
        position = np.array([1.5e8, 1.5e8 * np.tan(np.radians(1.0)), 0.0])
        earth.Set(Gf.Vec3d(*position))
        terrain.sun_checked = 0.0
        terrain.refresh_atmosphere_sun()
        np.testing.assert_allclose(np.array(shader.GetInput("sun_direction").Get()), -position / np.linalg.norm(position), atol=1e-6)
        self.assertEqual(terrain.lit_shaders, {"/World/Looks/Land/Surface"})

    def test_running_worker_and_active_navigation_are_not_discarded(self):
        terrain = self.terrain
        terrain.future = Future()
        prior = terrain.future
        with self.assertRaisesRegex(RuntimeError, "still running"):
            terrain.retry_after_repair()
        self.assertIs(terrain.future, prior)
        self.assertIsNotNone(terrain.failure)
        terrain.future = None
        terrain.runtime.transition = object()
        with self.assertRaisesRegex(RuntimeError, "settle navigation"):
            terrain.retry_after_repair()

    def test_failed_root_tile_resumes_startup_preparation(self):
        terrain = self.terrain
        terrain.update_ocean = Mock()
        terrain.pool = Mock()
        terrain.route_body = None
        terrain.metrics = {}
        terrain.retry_after_repair()
        missing = [("Earth", key) for key in roots() if ("Earth", key) not in terrain.loaded]
        self.assertEqual(terrain.queue, missing)
        terrain.update()
        terrain.pool.submit.assert_called_once_with(terrain.factory.build, *missing[0])
        self.assertFalse(terrain.ready)
        self.assertEqual(terrain.pending_key, missing[0])
        self.assertIs(terrain.future, terrain.pool.submit.return_value)

    def test_failed_initialization_and_healthy_service_cannot_be_reset(self):
        terrain = self.terrain
        terrain.factory = None
        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            terrain.retry_after_repair()
        terrain.failure = None
        with self.assertRaisesRegex(RuntimeError, "no retained failure"):
            terrain.retry_after_repair()

    def test_failed_future_is_consumed_and_error_remains_visible(self):
        terrain = self.terrain
        terrain.failure = None
        terrain.update_ocean = Mock()
        terrain.future = Future()
        terrain.future.set_exception(ValueError("invalid cached descriptor"))
        with self.assertRaisesRegex(ValueError, "invalid cached descriptor"):
            terrain.update()
        self.assertIsNone(terrain.future)
        self.assertEqual(terrain.failure, "ValueError: invalid cached descriptor")
        terrain.runtime.activity.emit.assert_called_once_with("terrain.error", message=terrain.failure)

    def test_newly_selected_tiles_preserve_hidden_world_and_sibling_opinions(self):
        terrain = self.terrain
        stage = Usd.Stage.CreateInMemory()
        world = UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Xform.Define(stage, "/World/Bodies")
        earth = UsdGeom.Xform.Define(stage, "/World/Bodies/Earth")
        surface = UsdGeom.Xform.Define(stage, "/World/Bodies/Earth/Surface")
        sibling = UsdGeom.Xform.Define(stage, "/World/Environment")
        world.GetVisibilityAttr().Set("invisible")
        terrain.runtime.stage = stage
        terrain.failure = None
        terrain.update_ocean = Mock()
        terrain.future = Future()
        terrain.pending_key = None
        terrain.metrics = {}
        terrain.visible = set()
        terrain.route_desired = set()
        terrain.stitch = Mock()
        terrain.evict = Mock()
        terrain.loaded = {("Earth", key): UsdGeom.Xform.Define(stage, f"/World/Bodies/Earth/Terrain/T_{i}").GetPrim() for i, key in enumerate(roots())}
        desired = set(terrain.loaded)
        terrain.plan = {"desired": desired}
        terrain.coverage = Mock(return_value=desired)
        prepared = {"changes": [], "committed": {}, "boundaries": [], "prepare_s": 0.0}
        terrain.stitch_future = Future()
        terrain.stitch_future.set_result(prepared)
        terrain.stitch_visible = desired
        terrain.update()
        terrain.stitch.assert_called_once_with(desired, prepared=prepared)
        self.assertEqual(world.ComputeVisibility(), "invisible")
        self.assertFalse(sibling.GetVisibilityAttr().HasAuthoredValueOpinion())
        self.assertFalse(earth.GetVisibilityAttr().HasAuthoredValueOpinion())
        self.assertEqual(terrain.visible, desired)
        for prim in terrain.loaded.values():
            self.assertEqual(UsdGeom.Imageable(prim).GetVisibilityAttr().Get(), "inherited")
        self.assertEqual(surface.GetVisibilityAttr().Get(), "invisible")


class TerrainStitchPublicationTests(unittest.TestCase):
    def publication(self, change_normals, diagnostics=False):
        stage = Usd.Stage.CreateInMemory()
        surface = UsdGeom.Mesh.Define(stage, "/Tile/Surface")
        ocean = UsdGeom.Mesh.Define(stage, "/Tile/Ocean")
        original = np.zeros((4, 3))
        normals = np.tile([0.0, 0.0, 1.0], (4, 1))
        updated = np.ones((4, 3))
        updated_normals = np.tile([1.0, 0.0, 0.0], (4, 1)) if change_normals else normals
        for shape in (surface, ocean):
            shape.CreatePointsAttr(original)
            shape.CreateNormalsAttr(normals)
            shape.SetNormalsInterpolation("vertex")
        kind = runtime_type()
        terrain = kind.__new__(kind)
        key = (0, 0, 0)
        terrain.factory = SimpleNamespace(models={"Earth": None})
        terrain.runtime = SimpleNamespace(
            stage=stage,
            units=1.0,
            session="cpu-terrain-diagnostic",
            root=Path(self.temp.name) if diagnostics else None,
            view=SimpleNamespace(frame_info={"frame_number": 1}),
            snapshot=immutable({"clock": {"utc": "2026-09-19T00:00:00", "tdb_et_s": np.float64(1234.5), "convention": {"leap_seconds": np.int64(37)}}}),
            activity=Mock(),
            capture_hold=None,
        )
        terrain.loaded = {("Earth", key): stage.GetPrimAtPath("/Tile")}
        terrain.geometry = {("Earth", key): {}}
        terrain.metrics = {}
        terrain.stitch.__func__.__globals__["stitch_boundaries"] = lambda tiles: (
            {key: {"points_m": updated, "normals": updated_normals, "ocean_points_m": updated, "ocean_normals": updated_normals}},
            [],
        )
        observed = []

        def changed(notice, sender):
            observed.append(
                {
                    "paths": set(str(path) for path in notice.GetChangedInfoOnlyPaths()),
                    "pairs": [
                        (np.array(shape.GetPointsAttr().Get()), np.array(shape.GetNormalsAttr().Get()) if shape.GetNormalsAttr().Get() is not None else None)
                        for shape in (surface, ocean)
                    ],
                }
            )

        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, stage)
        try:
            with patch.dict("os.environ", {"OBS_TERRAIN_NORMAL_DIAGNOSTICS": str(int(diagnostics))}):
                terrain.stitch({("Earth", key)})
                terrain.stitch({("Earth", key)})
        finally:
            listener.Revoke()
        self.assertEqual(len(observed), 1)
        expected_paths = {"/Tile/Surface.points", "/Tile/Ocean.points", "/Tile/Surface.normals", "/Tile/Ocean.normals"}
        self.assertEqual(observed[0]["paths"], expected_paths)
        (surface_points, surface_normals), (ocean_points, ocean_normals) = observed[0]["pairs"]
        np.testing.assert_array_equal(surface_points, updated)
        np.testing.assert_array_equal(surface_normals, updated_normals)
        np.testing.assert_array_equal(ocean_points, updated)
        np.testing.assert_array_equal(ocean_normals, updated_normals)
        return terrain

    def test_observers_receive_points_and_changed_normals_together(self):
        self.publication(True)

    def test_unchanged_normals_are_republished_atomically_when_points_move(self):
        self.publication(False)

    def test_diagnostics_default_off_creates_no_pending_observer(self):
        terrain = self.publication(False)
        self.assertFalse(getattr(terrain, "normal_diagnostics_pending", None))
        terrain.runtime.activity.emit.assert_not_called()

    def test_frozen_runtime_clock_exports_without_changing_physical_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            self.temp = SimpleNamespace(name=directory)
            terrain = self.publication(False, True)
            self.assertFalse(getattr(terrain, "normal_diagnostics_failure", None))
            snapshot = terrain.runtime.snapshot
            entry = next(iter(terrain.normal_diagnostics_pending.values()))
            record = json.loads(Path(entry["path"]).read_text())
            self.assertEqual(record["epoch"], serializable(snapshot["clock"]))
            self.assertIsNot(entry["record"]["epoch"], snapshot["clock"])
            entry["record"]["epoch"]["convention"]["leap_seconds"] = 0
            self.assertEqual(snapshot["clock"]["convention"]["leap_seconds"], 37)
            self.assertIs(terrain.runtime.snapshot, snapshot)
            with self.assertRaises(TypeError):
                snapshot["clock"]["utc"] = "changed"

    def test_diagnostic_notices_and_later_fabric_snapshot_preserve_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            self.temp = SimpleNamespace(name=directory)
            terrain = self.publication(False, True)
            self.assertEqual(len(terrain.normal_diagnostics_pending), 1)
            entry = next(iter(terrain.normal_diagnostics_pending.values()))
            record = json.loads(Path(entry["path"]).read_text())
            self.assertEqual(len(record["meshes"]), 2)
            self.assertEqual(len(record["usd_notices"]), 1)
            for row in record["meshes"]:
                self.assertFalse(row["normals_changed"])
                self.assertEqual(row["before"]["normals"], row["after"]["normals"])
                self.assertNotEqual(row["before"]["points"], row["after"]["points"])
                self.assertEqual(row["expected_normals"], row["after"]["normals"])
                self.assertEqual(row["expected_points"], row["after"]["points"])
                self.assertEqual(next(item for item in record["usd_notices"][0]["meshes"] if item["path"] == row["after"]["path"]), row["after"])
            before = terrain.runtime.stage.GetRootLayer().ExportToString()
            terrain.poll_normal_diagnostics()
            self.assertEqual(len(terrain.normal_diagnostics_pending), 1)

            def fabric(runtime, path):
                row = next(row for row in record["meshes"] if row["after"]["path"] == path)
                return {"available": True, "prefetch_from_usd": False, "attributes": {name: row["after"][name] for name in ("points", "normals")}}

            terrain.runtime.view.frame_info = {"frame_number": 2}
            with patch.dict(terrain.poll_normal_diagnostics.__func__.__globals__, {"_fabric_mesh_evidence": fabric}):
                terrain.poll_normal_diagnostics()
            self.assertFalse(terrain.normal_diagnostics_pending)
            self.assertEqual(terrain.runtime.stage.GetRootLayer().ExportToString(), before)
            result = json.loads(Path(entry["path"]).with_name("observed.json").read_text())
            for row in result["meshes"]:
                self.assertFalse(row["source_superseded_before_observation"])
                self.assertEqual(row["fabric_matches_current_usd"], {"points": True, "normals": True})

    def test_missing_fabric_and_superseded_source_do_not_claim_renderer_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            self.temp = SimpleNamespace(name=directory)
            terrain = self.publication(True, True)
            entry = next(iter(terrain.normal_diagnostics_pending.values()))
            shape = UsdGeom.Mesh.Get(terrain.runtime.stage, "/Tile/Ocean")
            shape.GetPointsAttr().Set(np.full((4, 3), 2.0))
            terrain.runtime.view.frame_info = {"frame_number": 2}
            with patch.dict(
                terrain.poll_normal_diagnostics.__func__.__globals__,
                {"_fabric_mesh_evidence": lambda *args: {"available": False, "reason": "no resident data"}},
            ):
                terrain.poll_normal_diagnostics()
            result = json.loads(Path(entry["path"]).with_name("observed.json").read_text())
            ocean = next(row for row in result["meshes"] if row["path"] == "/Tile/Ocean")
            self.assertTrue(ocean["source_superseded_before_observation"])
            self.assertFalse(ocean["fabric"]["available"])
            self.assertIn("does not establish shading acceptance", result["qualification"])

    def test_fabric_reader_disables_prefetch_and_never_authors_missing_data(self):
        import types

        globals_ = runtime_type().poll_normal_diagnostics.__globals__
        stage = Usd.Stage.CreateInMemory()
        calls = []

        class FabricPrim:
            def IsValid(self):
                return True

            def GetAttribute(self, name):
                return None

        class FabricStage:
            def GetPrimAtPath(self, path, prefetch):
                calls.append((path, prefetch))
                return FabricPrim()

        usd = types.ModuleType("omni.usd")
        usd.get_context = lambda: SimpleNamespace(get_stage=lambda: stage, get_stage_id=lambda: 7)
        omni = types.ModuleType("omni")
        omni.usd = usd
        usdrt = types.ModuleType("usdrt")
        usdrt.Usd = SimpleNamespace(Stage=SimpleNamespace(Attach=lambda value: FabricStage()))
        with patch.dict(sys.modules, {"omni": omni, "omni.usd": usd, "usdrt": usdrt}):
            result = globals_["_fabric_mesh_evidence"](SimpleNamespace(stage=stage), "/Tile/Ocean")
        self.assertEqual(calls, [("/Tile/Ocean", False)])
        self.assertTrue(result["available"])
        self.assertTrue(all(not row["available"] for row in result["attributes"].values()))


@unittest.skipUnless(os.environ.get("OBS_TERRAIN_NORMAL_TEST_INPUTS"), "retained measured Earth tile input required")
class TerrainAuthorPublicationTests(unittest.TestCase):
    def setUp(self):
        inputs = json.loads(Path(os.environ["OBS_TERRAIN_NORMAL_TEST_INPUTS"]).read_text())
        self.tile = json.loads(Path(inputs["tile_manifest"]).read_text())
        self.key = tuple(self.tile["tile"])
        self.temp = tempfile.TemporaryDirectory(dir=inputs.get("temporary_root"))
        self.addCleanup(self.temp.cleanup)
        self.source_hash = sha256(Path(self.tile["directory"]) / "geometry.npz")

    def terrain(self):
        kind = runtime_type()
        terrain = kind.__new__(kind)
        terrain.runtime = SimpleNamespace(
            stage=Usd.Stage.CreateInMemory(),
            units=1000.0,
            session=uuid.uuid4().hex,
            root=Path(self.temp.name),
            view=SimpleNamespace(frame_info={"frame_number": 1}),
            snapshot=immutable({"clock": {"utc": "2026-09-19T00:00:00", "tdb_et_s": 1234.5}}),
            activity=Mock(),
            capture_hold=None,
        )
        terrain.loaded = {}
        terrain.visible = set()
        terrain.geometry = {}
        terrain.metrics = {}
        terrain.manifests = {}
        for name, value in no_atmosphere().items():
            setattr(terrain, name, value)
        terrain.ocean_prepared = None
        return terrain

    def author(self, terrain, enabled=True):
        with patch.dict(os.environ, {"OBS_TERRAIN_NORMAL_DIAGNOSTICS": str(int(enabled))}):
            terrain.author("Earth", self.key, self.tile)
        self.assertEqual(self.source_hash, sha256(Path(self.tile["directory"]) / "geometry.npz"))

    def record(self, terrain):
        entry = list(terrain.normal_diagnostics_pending.values())[-1]
        return entry, json.loads(Path(entry["path"]).read_text())

    def test_republished_visible_tile_does_not_reveal_hidden_parent(self):
        terrain = self.terrain()
        stage = terrain.runtime.stage
        world = UsdGeom.Xform.Define(stage, "/World")
        sibling = UsdGeom.Xform.Define(stage, "/World/Environment")
        self.author(terrain, False)
        prim = terrain.loaded[("Earth", self.key)]
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set("inherited")
        world.GetVisibilityAttr().Set("invisible")
        self.author(terrain, False)
        self.assertEqual(world.ComputeVisibility(), "invisible")
        self.assertFalse(sibling.GetVisibilityAttr().HasAuthoredValueOpinion())
        self.assertEqual(UsdGeom.Imageable(terrain.loaded[("Earth", self.key)]).GetVisibilityAttr().Get(), "inherited")
        self.assertIn(("Earth", self.key), terrain.visible)

    def test_copy_diagnostics_preserve_complete_measured_geometry_and_materials(self):
        disabled = self.terrain()
        enabled = self.terrain()
        snapshot = enabled.runtime.snapshot
        self.author(disabled, False)
        self.author(enabled)
        self.assertEqual(disabled.runtime.stage.GetRootLayer().ExportToString(), enabled.runtime.stage.GetRootLayer().ExportToString())
        self.assertIs(enabled.runtime.snapshot, snapshot)
        self.assertFalse(getattr(disabled, "normal_diagnostics_pending", None))
        disabled.runtime.activity.emit.assert_not_called()
        entry, record = self.record(enabled)
        self.assertEqual(record["operation"], "author_copy")
        self.assertEqual(record["context"]["author_outcome"], "completed")
        self.assertEqual(record["context"]["geometry_sha256"], self.source_hash)
        self.assertEqual(record["context"]["observation_errors"], [])
        self.assertTrue(record["meshes"])
        self.assertTrue(any(row["phase"] == "copy_spec" for row in record["usd_notices"]))
        for row in record["meshes"]:
            self.assertFalse(row["before"]["available"])
            self.assertTrue(row["geometry_changed"])
            for field in ("points", "normals", "normals_interpolation", "face_vertex_indices", "face_vertex_counts"):
                self.assertEqual(row["expected"][field], row["after_copy"][field])
                self.assertEqual(row["after_copy"][field], row["after"][field])
            for notice in record["usd_notices"]:
                if notice["phase"] == "copy_spec":
                    self.assertEqual(next(mesh for mesh in notice["meshes"] if mesh["path"] == row["after"]["path"]), row["after_copy"])
        notice_count = len(entry["record"]["usd_notices"])
        UsdGeom.Xform.Define(enabled.runtime.stage, "/Unrelated")
        self.assertEqual(len(entry["record"]["usd_notices"]), notice_count)
        before = enabled.runtime.stage.GetRootLayer().ExportToString()
        reader = Mock(return_value={"available": False, "reason": "no resident data"})
        with patch.dict(enabled.poll_normal_diagnostics.__globals__, {"_fabric_mesh_evidence": reader}):
            enabled.poll_normal_diagnostics()
            reader.assert_not_called()
            enabled.runtime.view.frame_info["frame_number"] = 2
            enabled.runtime.capture_hold = object()
            enabled.poll_normal_diagnostics()
            reader.assert_not_called()
            enabled.runtime.capture_hold = None
            enabled.poll_normal_diagnostics()
        self.assertEqual(reader.call_count, len(record["meshes"]))
        self.assertEqual(before, enabled.runtime.stage.GetRootLayer().ExportToString())
        observed = json.loads(Path(entry["path"]).with_name("observed.json").read_text())
        self.assertEqual(observed["operation"], "author_copy")
        self.assertTrue(all(not row["source_superseded_before_observation"] for row in observed["meshes"]))

    def test_identical_republication_is_recorded_with_existing_destination(self):
        terrain = self.terrain()
        self.author(terrain, False)
        before = terrain.runtime.stage.GetRootLayer().ExportToString()
        self.author(terrain)
        self.assertEqual(before, terrain.runtime.stage.GetRootLayer().ExportToString())
        _, record = self.record(terrain)
        for row in record["meshes"]:
            self.assertFalse(row["geometry_changed"])
            self.assertFalse(row["normals_changed"])
            self.assertEqual(row["before"], row["after"])

    def test_material_binding_notices_are_separate_from_copy_notices(self):
        terrain = self.terrain()
        terrain.ocean_prepared = {"water_leaving": {"sha256": self.tile["ocean_color"]["source"]["sha256"]}}
        terrain.ocean_applied_tiles = 0

        def apply(body, key, manifest):
            base = terrain.loaded[(body, key)].GetPath()
            shader = UsdShade.Shader.Get(terrain.runtime.stage, str(base) + "/Looks/Ocean/Surface")
            shader.GetInput("roughness").Set(0.25)
            return True

        terrain.apply_ocean = apply
        self.author(terrain)
        _, record = self.record(terrain)
        self.assertTrue(
            any(row["phase"] == "ocean_material" and any("roughness" in path for path in row["changed_info_only"]) for row in record["usd_notices"])
        )
        for row in record["meshes"]:
            self.assertEqual(row["after_copy"], row["after"])

    def test_copy_failure_is_retained_and_listener_is_revoked(self):
        terrain = self.terrain()
        with patch.object(Sdf, "CopySpec", return_value=False), self.assertRaisesRegex(RuntimeError, "tile composition failed"):
            self.author(terrain)
        entry, record = self.record(terrain)
        self.assertEqual(record["context"]["author_outcome"], "failed")
        self.assertEqual(record["context"]["last_phase"], "copy_spec")
        self.assertTrue(all(not row["after"]["available"] for row in record["meshes"]))
        count = len(entry["record"]["usd_notices"])
        UsdGeom.Xform.Define(terrain.runtime.stage, "/Unrelated")
        self.assertEqual(len(entry["record"]["usd_notices"]), count)
        terrain.runtime.view.frame_info["frame_number"] = 2
        with patch.dict(terrain.poll_normal_diagnostics.__globals__, {"_fabric_mesh_evidence": lambda *args: {"available": False}}):
            terrain.poll_normal_diagnostics()
        self.assertTrue(Path(entry["path"]).with_name("observed.json").exists())

    def test_diagnostic_setup_or_persistence_failure_does_not_change_scene(self):
        baseline = self.terrain()
        self.author(baseline, False)
        for method in ("_begin_author_normal_diagnostics", "_record_stitch_diagnostics"):
            with self.subTest(method=method):
                terrain = self.terrain()
                with patch.object(terrain, method, side_effect=OSError("injected diagnostic failure")):
                    self.author(terrain)
                self.assertEqual(terrain.runtime.stage.GetRootLayer().ExportToString(), baseline.runtime.stage.GetRootLayer().ExportToString())
                self.assertIn("injected diagnostic failure", terrain.normal_diagnostics_failure)

    def test_cleanup_failure_preserves_success_copy_and_material_outcomes(self):
        for mode in ("success", "copy_failure", "material_failure"):
            with self.subTest(mode=mode):
                terrain = self.terrain()
                baseline = self.terrain()
                begin = terrain._begin_author_normal_diagnostics
                retained = {}

                def instrument(*args):
                    diagnostic = begin(*args)
                    listener = diagnostic["listener"]
                    retained["listener"] = listener
                    diagnostic["listener"] = Mock(Revoke=Mock(side_effect=OSError("injected listener cleanup failure")))
                    return diagnostic

                if mode == "material_failure":
                    for value in (terrain, baseline):
                        value.ocean_prepared = {"water_leaving": {"sha256": self.tile["ocean_color"]["source"]["sha256"]}}
                        value.ocean_applied_tiles = 0
                        value.apply_ocean = Mock(side_effect=ValueError("original material failure"))
                terrain.runtime.activity.emit.side_effect = OSError("injected activity failure")
                with (
                    patch.object(terrain, "_begin_author_normal_diagnostics", side_effect=instrument),
                    patch("builtins.print", side_effect=OSError("injected console failure")),
                ):
                    if mode == "copy_failure":
                        with patch.object(Sdf, "CopySpec", return_value=False), self.assertRaisesRegex(RuntimeError, "terrain tile composition failed"):
                            self.author(terrain)
                    elif mode == "material_failure":
                        with self.assertRaisesRegex(ValueError, "original material failure"):
                            self.author(terrain)
                    else:
                        self.author(terrain)
                if mode == "material_failure":
                    with self.assertRaisesRegex(ValueError, "original material failure"):
                        self.author(baseline, False)
                elif mode == "success":
                    self.author(baseline, False)
                if mode != "copy_failure":
                    self.assertEqual(terrain.runtime.stage.GetRootLayer().ExportToString(), baseline.runtime.stage.GetRootLayer().ExportToString())
                entry, record = self.record(terrain)
                self.assertEqual(record["context"]["listener_cleanup"]["status"], "pending")
                self.assertIn("injected listener cleanup failure", record["context"]["listener_cleanup"]["error"])
                diagnostic = terrain.normal_diagnostics_cleanup[0]
                self.assertFalse(diagnostic["active"])
                count = len(diagnostic["notices"])
                UsdGeom.Xform.Define(terrain.runtime.stage, "/Unrelated")
                self.assertEqual(count, len(diagnostic["notices"]))
                diagnostic["listener"] = retained["listener"]
                result = terrain.retry_normal_diagnostic_cleanup()
                self.assertEqual(result[0]["status"], "revoked")
                self.assertFalse(terrain.normal_diagnostics_cleanup)
                self.assertNotIn("callback", diagnostic)
                self.assertEqual(result[0]["authored_record"], entry["path"])
                self.assertTrue(list(Path(entry["path"]).parent.glob("cleanup_*.json")))

    def test_notice_path_exception_is_recorded_without_escaping_callback(self):
        terrain = self.terrain()
        begin = terrain._begin_author_normal_diagnostics

        def instrument(*args):
            diagnostic = begin(*args)
            notice = Mock()
            notice.GetChangedInfoOnlyPaths.side_effect = ValueError("injected notice path failure")
            diagnostic["callback"](notice, terrain.runtime.stage)
            return diagnostic

        with patch.object(terrain, "_begin_author_normal_diagnostics", side_effect=instrument):
            self.author(terrain)
        _, record = self.record(terrain)
        self.assertEqual(record["context"]["author_outcome"], "completed")
        self.assertIn("notice: ValueError: injected notice path failure", record["context"]["observation_errors"])


if __name__ == "__main__":
    unittest.main()
