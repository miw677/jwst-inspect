"""Exercise durable observation choices against retained NASA and MERRA-2 sources."""

import copy
import importlib.util
import json
import os
import shutil
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Usd, UsdShade

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from pxr import UsdGeom  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import Activity, atomic_json, knob, sha256
from observatory.ocean_material import OceanMaterial  # noqa: F401  names reached through exec namespaces built from globals()
from observatory.ocean_selection import calibration_service, configuration, selection_path, validate_selection
from observatory.terrain_runtime import TerrainRuntime


@unittest.skipUnless(os.environ.get("OBS_OCEAN_SELECTION_TEST_INPUTS"), "retained observation inputs and isolated output directory required")
class OceanSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["OBS_OCEAN_SELECTION_TEST_INPUTS"])
        cls.inputs = json.loads(path.read_text())
        cls.directory = path.parent
        cls.source = Path(cls.inputs["attempt"])
        cls.color = Path(cls.inputs["color_manifest"])
        cls.tile = json.loads(Path(cls.inputs["tile_manifest"]).read_text())
        cls.reference = cls.inputs["reference_utc"]
        cls.simulation = cls.inputs["simulation_utc"]

    def setUp(self):
        self.root = self.directory / "cases" / self._testMethodName
        self.root.mkdir(parents=True, exist_ok=False)
        for kind in ("color", "wind"):
            target = self.root / f"outputs/ocean/{kind}/latest.json"
            target.parent.mkdir(parents=True)
            shutil.copyfile(self.source / f"outputs/ocean/{kind}/latest.json", target)
        for relative in (
            "outputs/solar/photometry/latest.json",
            "inputs/sky/colorimetry/CIE_xyz_1931_2deg.csv",
            "inputs/sky/colorimetry/CIE_xyz_1931_2deg.csv_metadata.json",
        ):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.source / relative, target)
        self.pointers = {kind: (self.root / f"outputs/ocean/{kind}/latest.json").read_bytes() for kind in ("color", "wind")}
        self.terrains = []
        self.holds = {}
        self.terrain, self.runtime = self.start("first")
        self.advance(self.terrain, lambda: self.terrain.ocean_status == "unavailable")

    def tearDown(self):
        for terrain in self.terrains:
            if not terrain.closed:
                terrain.close()
            terrain.pool.shutdown(wait=True)
        self.assertFalse(self.holds)

    def start(self, session, epoch=None):
        def acquire(owner, reason):
            token = (session, owner)
            self.holds[token] = reason
            return token

        def release(token):
            self.holds.pop(token)

        runtime = SimpleNamespace(
            root=self.root,
            session=session,
            stage=Usd.Stage.CreateInMemory(),
            units=1000.0,
            snapshot={"clock": {"utc": epoch or self.simulation}, "branch": "unchanged"},
            activity=Activity(self.root / session),
            capture_hold=None,
            acquire_transport_hold=acquire,
            release_transport_hold=release,
        )
        with (
            patch("observatory.terrain_runtime.TileFactory", return_value=SimpleNamespace(close=lambda: None)),
            patch("observatory.terrain_runtime.CoastalNavigation", return_value=None),
        ):
            terrain = TerrainRuntime(runtime)
        terrain.author("Earth", tuple(self.tile["tile"]), self.tile)
        self.terrains.append(terrain)
        return terrain, runtime

    def advance(self, terrain, predicate):
        changed = time.monotonic()
        last = None
        while not predicate():
            terrain.update_ocean()
            current = (terrain.ocean_status, len(terrain.ocean_apply_queue), terrain.ocean_work_kind, terrain.ocean_applied_tiles)
            if current != last:
                changed = time.monotonic()
                last = current
            if time.monotonic() - changed > knob("OBS_OCEAN_TEST_STALL_S", 30.0):
                self.fail(f"ocean selection stopped progressing: {terrain.ocean_state()}")
            time.sleep(knob("OBS_OCEAN_TEST_POLL_S", 0.005))

    def accept(self, terrain=None, reference=None):
        terrain = terrain or self.terrain
        pending = terrain.set_ocean(reference or self.reference, str(self.color))
        self.advance(terrain, pending.future.done)
        result = pending.future.result()
        self.assertEqual(result["water_leaving"]["provider"], "nasa")
        return result

    def saved(self):
        return json.loads(selection_path(self.root).read_text())

    def test_success_pins_exact_sources_without_latest_or_physics_mutation(self):
        snapshot = copy.deepcopy(self.runtime.snapshot)
        record = self.accept()
        saved = self.saved()
        self.assertEqual(validate_selection(saved), saved)
        self.assertEqual(saved["provider"], "nasa")
        self.assertEqual(saved["epoch_mode"], "explicit reference")
        self.assertEqual(np.datetime64(saved["reference_utc"]), np.datetime64(self.reference))
        self.assertNotEqual(record["wind_utc"], record["simulation_utc"])
        self.assertEqual(saved["color_manifest"]["sha256"], sha256(self.color))
        self.assertTrue(any(row["path"].endswith(".nc4") for row in saved["sources"]))
        self.assertEqual(self.runtime.snapshot, snapshot)
        self.assertTrue((self.root / "outputs/ocean/material/sessions/first.json").exists())
        for kind, value in self.pointers.items():
            self.assertEqual((self.root / f"outputs/ocean/{kind}/latest.json").read_bytes(), value)

    def test_restart_uses_pinned_provider_wind_date_and_preserves_prior_session(self):
        self.accept()
        first = (self.root / "outputs/ocean/material/sessions/first.json").read_bytes()
        saved = self.saved()
        for kind in ("color", "wind"):
            atomic_json(self.root / f"outputs/ocean/{kind}/latest.json", {"directory": "/unavailable/default", "sha256": "changed"})
        terrain, runtime = self.start("second", "2030-01-01T00:00:00")
        before = copy.deepcopy(runtime.snapshot)
        self.advance(terrain, lambda: terrain.ocean_status in ("applied", "failed", "selection invalid"))
        self.assertEqual(terrain.ocean_status, "applied", terrain.ocean_state())
        self.assertEqual(terrain.ocean_service.color_identity["sha256"], saved["color_manifest"]["sha256"])
        self.assertEqual(terrain.ocean_service.wind.identity["sha256"], saved["wind_manifest"]["sha256"])
        self.assertEqual(np.datetime64(terrain.ocean_reference_utc), np.datetime64(self.reference))
        self.assertEqual(runtime.snapshot, before)
        self.assertEqual((self.root / "outputs/ocean/material/sessions/first.json").read_bytes(), first)
        self.assertEqual(
            json.loads((self.root / "outputs/ocean/material/sessions/second.json").read_text())["reference_selection"],
            "restored validated observation selection",
        )

    def test_calibration_uses_accepted_observations_after_latest_pointer_changes(self):
        self.accept()
        saved = self.saved()
        for kind in ("color", "wind"):
            atomic_json(self.root / f"outputs/ocean/{kind}/latest.json", {"directory": "/unavailable/default", "sha256": "changed"})
        for selected in (None, saved):
            service, prepared, record = calibration_service(self.root, self.simulation, selected)
            try:
                self.assertEqual(record, saved)
                self.assertEqual(service.color_identity["provider"], "nasa")
                self.assertEqual(prepared["water_leaving"]["sha256"], saved["color_manifest"]["sha256"])
                self.assertEqual(prepared["identity"]["wind"]["sha256"], saved["wind_manifest"]["sha256"])
                self.assertEqual(np.datetime64(prepared["wind_utc"]), np.datetime64(self.reference))
            finally:
                service.close()

    def test_calibration_rejects_missing_or_changed_selection_without_default_substitution(self):
        with self.assertRaises(FileNotFoundError):
            calibration_service(self.root, self.simulation)
        self.accept()
        saved = self.saved()
        saved["color_manifest"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "checksum changed"):
            calibration_service(self.root, self.simulation, saved)

    def test_calibration_rejects_unapplied_simulation_epoch_wind(self):
        self.accept()
        saved = self.saved()
        saved.update(epoch_mode="simulation epoch", reference_utc=None)
        service, prepared, record = calibration_service(self.root, self.reference, saved)
        service.close()
        self.assertEqual(prepared["manifest_sha256"], record["prepared_manifest"]["sha256"])
        changed = np.datetime64(self.reference) - np.timedelta64(15, "m")
        with self.assertRaisesRegex(ValueError, "accepted material is stale"):
            calibration_service(self.root, str(changed), saved)

    def test_source_tampering_rejects_restart_without_default_fallback(self):
        self.accept()
        saved = self.saved()
        private = self.root / "changed_color.json"
        shutil.copyfile(self.color, private)
        saved["color_manifest"]["path"] = str(private)
        saved["sources"] = [{**row, "path": str(private)} if row["path"] == str(self.color) else row for row in saved["sources"]]
        private.write_text(private.read_text() + "\n")
        atomic_json(selection_path(self.root), saved)
        original = selection_path(self.root).read_bytes()
        terrain, _ = self.start("stale")
        self.advance(terrain, lambda: terrain.ocean_status == "selection invalid")
        self.assertIsNone(terrain.ocean_service)
        self.assertIsNone(terrain.ocean_prepared)
        self.assertIn("checksum changed", terrain.ocean_selection_error)
        for args in ({}, {"reference_utc": "nearest"}, {"color_manifest": str(self.color)}):
            with self.assertRaisesRegex(RuntimeError, "checksum changed"):
                terrain.set_ocean(**args)
        self.assertEqual(selection_path(self.root).read_bytes(), original)
        self.accept(terrain)
        self.assertIsNone(terrain.ocean_selection_error)
        self.assertEqual(self.saved()["color_manifest"]["path"], str(self.color))

    def test_material_configuration_change_is_an_explicit_reselection(self):
        self.accept()
        saved = self.saved()
        saved["configuration"]["model_parameters"]["ior"] += knob("OBS_OCEAN_TEST_PARAMETER_DELTA", 0.01)
        atomic_json(selection_path(self.root), saved)
        terrain, _ = self.start("stale-config")
        self.advance(terrain, lambda: terrain.ocean_status == "selection invalid")
        self.assertIn("configuration or implementation changed", terrain.ocean_selection_error)
        self.assertIsNone(terrain.ocean_service)

    def test_invalid_schema_and_consumed_file_changes_are_rejected(self):
        self.accept()
        saved = self.saved()
        for field, value in (("schema", "unknown"), ("reference_utc", "nearest"), ("provider", "different")):
            wrong = copy.deepcopy(saved)
            wrong[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_selection(wrong)
        row = next(row for row in saved["sources"] if row["path"].endswith("spectral_response.json"))
        original = Path(row["path"])
        private = self.root / "spectral.json"
        shutil.copyfile(original, private)
        color = json.loads(self.color.read_text())
        next(item for item in color["artifacts"] if item["path"] == str(original))["path"] = str(private)
        candidate = self.root / "color.json"
        atomic_json(candidate, color)
        pending = self.terrain.set_ocean(self.reference, str(candidate))
        self.advance(self.terrain, pending.future.done)
        pending.future.result()
        private.write_text(private.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "checksum changed"):
            validate_selection(self.saved())

    def test_failed_and_cancelled_operations_do_not_overwrite_selection(self):
        self.accept()
        saved = selection_path(self.root).read_bytes()
        invalid = self.root / "invalid.json"
        atomic_json(invalid, {})
        pending = self.terrain.set_ocean(self.reference, str(invalid))
        self.advance(self.terrain, pending.future.done)
        with self.assertRaises(KeyError):
            pending.future.result()
        self.assertEqual(selection_path(self.root).read_bytes(), saved)
        pending = self.terrain.set_ocean("nearest", str(self.color))
        self.terrain.update_ocean()
        self.assertTrue(pending.future.cancel())
        self.advance(self.terrain, lambda: self.terrain.ocean_request is None)
        self.assertEqual(self.terrain.ocean_status, "applied")
        self.assertEqual(selection_path(self.root).read_bytes(), saved)
        self.assertTrue(json.loads((self.root / "outputs/ocean/material/sessions/first.json").read_text())["caller_cancelled"])

    def test_failed_native_authoring_never_records_successful_selection(self):
        self.accept()
        saved = selection_path(self.root).read_bytes()
        pending = self.terrain.set_ocean(self.reference, str(self.color))
        with patch.object(self.terrain, "apply_ocean", side_effect=RuntimeError("injected native authoring failure")):
            self.advance(self.terrain, pending.future.done)
        with self.assertRaisesRegex(RuntimeError, "native authoring failure"):
            pending.future.result()
        self.assertEqual(selection_path(self.root).read_bytes(), saved)

    def test_receipt_write_failure_does_not_replace_the_accepted_selection(self):
        self.accept()
        saved = selection_path(self.root).read_bytes()
        pending = self.terrain.set_ocean("nearest", str(self.color))
        with patch("observatory.terrain_runtime.atomic_json", side_effect=OSError("injected receipt write failure")):
            self.advance(self.terrain, pending.future.done)
        with self.assertRaisesRegex(OSError, "receipt write failure"):
            pending.future.result()
        self.assertEqual(selection_path(self.root).read_bytes(), saved)

    def test_completion_and_error_logging_failures_settle_the_pending_action(self):
        self.accept()
        old = self.saved()
        pending = self.terrain.set_ocean("nearest", str(self.color))
        emit = self.runtime.activity.emit

        def failed(event, **fields):
            if event in ("ocean.applied", "ocean.error"):
                raise OSError(f"injected {event} logging failure")
            return emit(event, **fields)

        with patch.object(self.runtime.activity, "emit", side_effect=failed):
            self.advance(self.terrain, pending.future.done)
        with self.assertRaisesRegex(OSError, "ocean.applied logging failure"):
            pending.future.result()
        self.assertIsNone(self.terrain.ocean_request)
        self.assertFalse(self.holds)
        self.assertEqual(self.terrain.ocean_status, "failed")
        self.assertEqual(self.saved(), self.terrain.ocean_selection)
        self.assertNotEqual(self.saved()["selected_at_utc"], old["selected_at_utc"])
        self.assertEqual(validate_selection(self.saved()), self.saved())

    def test_request_logging_failure_leaves_no_unobserved_material_work(self):
        self.accept()
        saved = selection_path(self.root).read_bytes()
        with patch.object(self.runtime.activity, "emit", side_effect=OSError("injected request logging failure")):
            with self.assertRaisesRegex(OSError, "request logging failure"):
                self.terrain.set_ocean(self.reference, str(self.color))
        self.assertIsNone(self.terrain.ocean_request)
        self.assertIsNone(self.terrain.ocean_future)
        self.assertFalse(self.holds)
        self.assertEqual(selection_path(self.root).read_bytes(), saved)

    def test_refresh_preserves_current_service_and_streamed_tiles_use_selected_source(self):
        self.accept()
        terrain = self.terrain
        selected = selection_path(self.root).read_bytes()
        fields = ("pool", "future", "ocean_service", "ocean_prepared", "ocean_init", "loaded", "geometry", "manifests")
        before = {name: getattr(terrain, name) for name in fields}
        terrain.initialize_ocean()
        for name, value in before.items():
            self.assertIs(getattr(terrain, name), value)
        self.assertEqual(selection_path(self.root).read_bytes(), selected)
        next_tile = json.loads((Path(self.tile["directory"]).parent / "0_1_0/manifest.json").read_text())
        terrain.author("Earth", tuple(next_tile["tile"]), next_tile)
        self.advance(terrain, lambda: terrain.ocean_status == "applied")
        material = UsdShade.Shader.Get(self.runtime.stage, "/World/Bodies/Earth/Terrain/T_0_1_0/Looks/Ocean/WindSurface")
        self.assertIn("/color_tiles/", material.GetInput("water_leaving").Get().path)
        self.assertEqual(selection_path(self.root).read_bytes(), selected)

    def test_successful_simulation_epoch_switch_does_not_restore_an_old_reference(self):
        self.accept()
        self.runtime.snapshot["clock"]["utc"] = self.reference
        pending = self.terrain.set_ocean()
        self.advance(self.terrain, pending.future.done)
        pending.future.result()
        self.assertIsNone(self.saved()["reference_utc"])
        self.assertEqual(self.saved()["epoch_mode"], "simulation epoch")
        terrain, _ = self.start("outside-coverage")
        self.advance(terrain, lambda: terrain.ocean_status == "failed")
        self.assertIsNone(terrain.ocean_prepared)
        self.assertIn("unavailable", terrain.ocean_failure)

    def test_validation_and_prepare_stay_off_main_thread(self):
        from observatory.terrain_runtime import create_selection as original

        calls = []
        main = threading.get_ident()

        def checked(*args, **kwargs):
            calls.append(threading.get_ident())
            return original(*args, **kwargs)

        with patch("observatory.terrain_runtime.create_selection", side_effect=checked):
            self.accept()
        self.assertTrue(calls)
        self.assertTrue(all(thread != main for thread in calls))

    def test_configuration_identity_survives_a_new_frozen_source_directory(self):
        frozen = self.root / "frozen"
        target = frozen / "src/observatory"
        target.mkdir(parents=True)
        for name in ("ocean_selection.py", "ocean_material.py", "ocean_wind.py", "ocean_texture.py"):
            shutil.copyfile(STUDY / "src/observatory" / name, target / name)
        (frozen / "assets/materials/observatory").mkdir(parents=True)
        shutil.copyfile(STUDY / "assets/materials/observatory/OceanSurface.mdl", frozen / "assets/materials/observatory/OceanSurface.mdl")
        spec = importlib.util.spec_from_file_location("observatory.selection_frozen_test", target / "ocean_selection.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.configuration(), configuration())


if __name__ == "__main__":
    unittest.main()
