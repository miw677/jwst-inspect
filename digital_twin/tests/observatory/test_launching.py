"""Exercise launch admission and failure reporting without opening native windows."""

import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from observatory.common import atomic_json, sha256
from observatory.launching import (
    LaunchJournal,
    SessionLease,
    allocation_cpu_ids,
    capture_render_settings,
    digest,
    duration_seconds,
    file_identity,
    hash_launch_inputs,
    launch_mode,
    live_scene_record,
    maneuver_reconstruction_preflight,
    mcp_result,
    publish_scene_selection,
    render_launch_policy,
    require_capture_render_policy,
    resolve_scene,
    revalidate_scene_reference_paths,
    startup_scene,
    validate_launch_maneuvers,
    validate_scene_selection,  # noqa: F401  names reached through exec namespaces built from globals()
)


class LaunchingTests(unittest.TestCase):
    def maneuver_fixture(self, directory):
        retained = os.environ.get("OBS_TEST_MANEUVER_ATTEMPT")
        if not retained:
            self.skipTest("retained maneuver attempt not selected")
        retained = Path(retained)
        root = Path(directory)
        (root / "inputs").symlink_to(retained / "inputs", target_is_directory=True)
        (root / "outputs/mission").mkdir(parents=True)
        for name in ("config.json", "mission/published_events.json", "mission/maneuver_reconstruction.json"):
            shutil.copyfile(retained / "outputs" / name, root / "outputs" / name)
        return root

    def test_maneuver_preflight_uses_real_loader_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.maneuver_fixture(directory)
            path = root / "outputs/mission/maneuver_reconstruction.json"
            before = path.read_bytes()
            result = maneuver_reconstruction_preflight(root)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["configuration"]["sha256"], sha256(root / "outputs/config.json"))
            self.assertEqual(result["reconstruction"]["sha256"], sha256(path))
            self.assertEqual(result["force_identity"], json.loads(before)["force_identity"])
            self.assertEqual(path.read_bytes(), before)

    def test_maneuver_preflight_real_loader_rejects_force_config_and_input_drift(self):
        for defect in ("force", "configuration", "mission_source", "input", "missing"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                root = self.maneuver_fixture(directory)
                path = root / "outputs/mission/maneuver_reconstruction.json"
                record = json.loads(path.read_text())
                if defect == "configuration":
                    config_path = root / "outputs/config.json"
                    config = json.loads(config_path.read_text())
                    config["presets"].append("unreconstructed_camera_extension")
                    atomic_json(config_path, config)
                elif defect == "missing":
                    path.unlink()
                else:
                    if defect == "force":
                        record["force_identity"]["implementations"]["ephemeris.py"] = "changed implementation"
                    elif defect == "mission_source":
                        record["mission_sources_sha256"] = "changed event source"
                    else:
                        record["input_hashes"][next(iter(record["input_hashes"]))] = "changed reference data"
                    atomic_json(path, record)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    maneuver_reconstruction_preflight(root)

    def test_maneuver_launcher_preflight_binds_frozen_source_and_reports_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_root = root / "frozen"
            source_root.mkdir(parents=True)
            logs = root / "logs"
            result = {"status": "passed", "source_root": str(source_root)}
            with patch("observatory.launching.subprocess.run", return_value=Mock(returncode=0, stdout=json.dumps(result), stderr="")) as process:
                record = validate_launch_maneuvers(root, source_root, logs)
            self.assertEqual(record["status"], "passed")
            self.assertEqual(process.call_args.args[0][-2:], [str(source_root / "src"), str(root)])
            self.assertNotIn("PYTHONPATH", process.call_args.kwargs["env"])
            self.assertEqual(process.call_args.kwargs["env"]["OBS_PACKAGE_ROOT"], str(source_root))
            self.assertEqual(process.call_args.kwargs["cwd"], source_root)
            for response in (
                Mock(returncode=1, stdout="", stderr="ValueError: stale force identity"),
                Mock(returncode=0, stdout=json.dumps({"status": "passed", "source_root": "wrong source"}), stderr=""),
            ):
                with (
                    patch("observatory.launching.subprocess.run", return_value=response),
                    self.assertRaisesRegex(RuntimeError, "before GPU allocation.*reconstruct_maneuvers.py"),
                ):
                    validate_launch_maneuvers(root, source_root, logs)
                retained = json.loads((logs / "maneuver_preflight.json").read_text())
                self.assertEqual(retained["status"], "failed")
                self.assertEqual(retained["rebuild_command"][1], str(source_root / "tools/observatory/reconstruct_maneuvers.py"))

    def test_synchronous_startup_policy_is_explicit_and_read_only_guard_rejects_unknown(self):
        with patch.dict(os.environ, {"OBS_CAPTURE_RENDER_POLICY": "synchronous"}):
            policy = render_launch_policy()
            settings = Mock()
            settings.get.side_effect = capture_render_settings().get
            result = require_capture_render_policy(settings)
        self.assertTrue(policy["capture_compatible"])
        self.assertEqual(result["requested_policy"], "synchronous")
        self.assertEqual(result["settings"], policy["settings"])
        self.assertEqual(dict(argument[2:].split("=", 1) for argument in policy["arguments"]), dict.fromkeys(capture_render_settings(), "false"))
        settings.set.assert_not_called()
        for key in capture_render_settings():
            for value in (None, True, 0, "false"):
                observed = capture_render_settings()
                observed[key] = value
                settings = Mock()
                settings.get.side_effect = observed.get
                with self.subTest(key=key, value=value), self.assertRaisesRegex(RuntimeError, "synchronous startup"):
                    require_capture_render_policy(settings)
                settings.set.assert_not_called()

    def test_application_default_is_explicit_diagnostic_policy_not_capture_acceptance(self):
        with patch.dict(os.environ, {"OBS_CAPTURE_RENDER_POLICY": "application_default"}):
            policy = render_launch_policy()
        self.assertFalse(policy["capture_compatible"])
        self.assertEqual(policy["arguments"], [])
        self.assertEqual(policy["settings"], {})
        with patch.dict(os.environ, {"OBS_CAPTURE_RENDER_POLICY": "unsupported"}), self.assertRaisesRegex(ValueError, "OBS_CAPTURE_RENDER_POLICY"):
            render_launch_policy()
        # a film session overlaps main-thread frame work with the GPU frame; it is not a capture-compatible launch and says so
        with patch.dict(os.environ, {"OBS_CAPTURE_RENDER_POLICY": "asynchronous"}):
            policy = render_launch_policy()
        self.assertFalse(policy["capture_compatible"])
        self.assertEqual(policy["settings"], {"/app/asyncRendering": True, "/app/asyncRenderingLowLatency": True})
        self.assertEqual(policy["arguments"], ["--/app/asyncRendering=true", "--/app/asyncRenderingLowLatency=true"])

    def test_render_policy_matches_retained_pinned_isaac_configuration(self):
        root = os.environ.get("OBS_TEST_ISAAC_ROOT")
        if not root:
            self.skipTest("retained installed source not selected")
        root = Path(root)
        base = tomllib.loads((root / "apps/isaacsim.exp.base.kit").read_text())["settings"]
        full = tomllib.loads((root / "apps/isaacsim.exp.full.kit").read_text())["settings"]
        self.assertTrue((root / "VERSION").read_text().startswith("6.1.0"))
        self.assertIs(base["app"]["asyncRendering"], False)
        self.assertIs(base["app"]["asyncRenderingLowLatency"], False)
        self.assertIs(base["omni"]["replicator"]["asyncRendering"], False)
        self.assertIs(full["exts"]["isaacsim.core.throttling"]["enable_async"], True)
        self.assertIs(capture_render_settings()["/exts/isaacsim.core.throttling/enable_async"], False)

    def scene_fixture(self, directory):
        root = Path(directory).resolve()
        out = root / "outputs"
        candidate = out / "validation/scene/scene.usdc"
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(b"candidate scene fixture")
        (out / "solar_system_observatory.usdc").write_bytes(b"existing scene fixture")
        atomic_json(out / "config.json", {"fixture": "same configuration"})
        configuration = candidate.with_name("config.json")
        configuration.write_bytes((out / "config.json").read_bytes())
        asset = candidate.with_name("target.usdc")
        asset.write_bytes(b"composed asset fixture")
        asset_manifest = candidate.with_name("assets.json")
        atomic_json(asset_manifest, {"path": str(asset), "sha256": sha256(asset)})
        asset_record = {"path": str(asset_manifest), "sha256": sha256(asset_manifest)}
        manifest = candidate.with_name("scene_manifest.json")
        atomic_json(
            manifest,
            {
                "stage": str(candidate),
                "sha256": sha256(candidate),
                "source_outputs": str(out),
                "configuration": str(configuration),
                "configuration_sha256": sha256(configuration),
                "asset_manifest": asset_record,
                "status": "built; runtime/visual acceptance pending",
            },
        )
        native = {
            "session": "native-session",
            "pid": 123,
            "stage": str(out / "solar_system_observatory.usdc"),
            "configuration": str(out / "config.json"),
            "live_asset_overrides": {"manifest": asset_record},
        }
        evidence = candidate.with_name("native.json")
        atomic_json(evidence, {"identity": native, "status": "composed"})
        dependencies = {str(path): sha256(path) for path in (candidate, configuration, out / "config.json", asset, asset_manifest, manifest)}
        payload = {
            "schema": "observatory-scene-validation-v1",
            "status": "passed",
            "gate": "native_target_composition",
            "stage": str(candidate),
            "stage_sha256": sha256(candidate),
            "scene_manifest": {"path": str(manifest), "sha256": sha256(manifest)},
            "configuration_sha256": sha256(configuration),
            "dependencies": dependencies,
            "image_bound_mdl_modules": [],
            "dependencies_sha256": digest({"files": dependencies, "runtime_modules": []}),
            "native_identity": native,
            "evidence": [{"path": str(evidence), "sha256": sha256(evidence)}],
        }
        validation = candidate.with_name("validation.json")
        atomic_json(validation, payload)
        closure = {"files": [str(candidate), str(asset)], "runtime_modules": []}
        return root, candidate, validation, payload, closure

    def live_fixture(self, root, stage):
        session = "native-session"
        directory = root / "logs" / session
        record = {"session": session, "stage": str(stage), "stage_sha256": sha256(stage)}
        atomic_json(directory / "launch.json", record)
        connection = {
            "session": session,
            "host": "127.0.0.1",
            "port": 12345,
            "stage": str(stage),
            "stage_sha256": sha256(stage),
            "log_directory": str(directory),
        }
        live = {"session": session, "stage": str(stage), "endpoint": {"host": connection["host"], "port": connection["port"]}}
        return record, connection, live

    def test_no_selection_preserves_default_and_explicit_successor_requires_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            self.assertEqual(resolve_scene(root)["stage"], str(root / "outputs/solar_system_observatory.usdc"))
            with self.assertRaisesRegex(ValueError, "requires --scene-validation"):
                resolve_scene(root, stage)
            self.assertFalse((root / "outputs/scene_current.json").exists())

    def test_atomic_selection_affects_future_launch_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            original = sha256(root / "outputs/solar_system_observatory.usdc")
            with patch("observatory.launching.scene_dependencies", return_value=(closure, "")):
                explicit = resolve_scene(root, stage, validation)
                self.assertFalse((root / "outputs/scene_current.json").exists())
                selected = publish_scene_selection(root, validation)
                self.assertEqual(resolve_scene(root), explicit)
            self.assertEqual(selected["acceptance_scope"], "native_target_composition")
            self.assertEqual(sha256(root / "outputs/solar_system_observatory.usdc"), original)
            self.assertFalse((root / "connection.json").exists())
            self.assertFalse(list((root / "outputs").glob("*.tmp")))

    def test_stale_validation_pointer_never_falls_back_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            with patch("observatory.launching.scene_dependencies", return_value=(closure, "")):
                publish_scene_selection(root, validation)
                payload["status"] = "pending"
                atomic_json(validation, payload)
                with self.assertRaisesRegex(ValueError, "stale file"):
                    resolve_scene(root)
            self.assertEqual(resolve_scene(root, root / "outputs/solar_system_observatory.usdc")["stage"], str(root / "outputs/solar_system_observatory.usdc"))

    def test_changed_dependency_invalidates_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            with patch("observatory.launching.scene_dependencies", return_value=(closure, "")):
                publish_scene_selection(root, validation)
                stage.with_name("target.usdc").write_bytes(b"changed asset")
                with self.assertRaisesRegex(ValueError, "stale file"):
                    resolve_scene(root)

    def test_relocated_dependency_resolves_through_the_map_only_with_identical_bytes(self):
        from observatory.launching import relocation_substitutions

        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            repository = root / "repo"
            legacy = repository / "digital_twin/retired/config/targets.json"
            moved = repository / "digital_twin/config/observatory/targets.json"
            moved.parent.mkdir(parents=True)
            moved.write_bytes(b"targets")
            legacy_digest = sha256(moved)
            payload["dependencies"][str(legacy)] = legacy_digest
            payload["dependencies_sha256"] = digest({"files": payload["dependencies"], "runtime_modules": []})
            atomic_json(validation, payload)
            map_path = repository / "digital_twin/docs/handoffs/solar_system_observatory/relocation_map.csv"
            map_path.parent.mkdir(parents=True)
            map_path.write_text("legacy_path,package_path\ndigital_twin/retired/config/targets.json,digital_twin/config/observatory/targets.json\n")
            with patch("observatory.launching.package_root", return_value=repository / "digital_twin"):
                substitutions = relocation_substitutions()
                self.assertEqual(substitutions[str(legacy)], str(moved))
                with patch("observatory.launching.scene_dependencies", return_value=(closure, "")):
                    publish_scene_selection(root, validation)
                    self.assertEqual(resolve_scene(root)["stage"], str(stage))
                    moved.write_bytes(b"edited targets")
                    with self.assertRaisesRegex(ValueError, "stale file"):
                        resolve_scene(root)
            self.assertEqual(relocation_substitutions(root / "absent.csv"), {})

    def reference_scene_fixture(self, directory):
        import numpy as np

        from observatory.paths import select_reference_paths

        root, stage, validation, payload, closure = self.scene_fixture(directory)
        out = root / "outputs"
        config = {"year": 2026, "bodies": [{"name": "Earth", "spice_id": 399}, {"name": "Moon", "spice_id": 301}]}
        atomic_json(out / "config.json", config)
        stage.with_name("config.json").write_bytes((out / "config.json").read_bytes())
        manifest_path = Path(payload["scene_manifest"]["path"])
        manifest = json.loads(manifest_path.read_text())
        manifest["configuration_sha256"] = sha256(out / "config.json")
        atomic_json(manifest_path, manifest)
        payload["configuration_sha256"] = manifest["configuration_sha256"]
        payload["scene_manifest"]["sha256"] = sha256(manifest_path)
        archive = out / "reference_paths.npz"
        archive.write_bytes(b"preserved old trajectory fixture")
        payload["dependencies"][str(archive)] = sha256(archive)
        payload["dependencies"] = {path: sha256(path) for path in payload["dependencies"]}
        payload["dependencies_sha256"] = digest({"files": payload["dependencies"], "runtime_modules": []})
        atomic_json(validation, payload)
        with patch("observatory.launching.scene_dependencies", return_value=(closure, "")):
            publish_scene_selection(root, validation)
        data = {"et": np.array([0.0, 1.0]), "year": np.array(2026)}
        for name in ("Earth", "Moon"):
            data[name] = np.zeros((2, 3))
            data[name + "_cycle_et"] = np.array([-1.0, 0.0, 1.0])
            for suffix in ("", "__heliocentric", "__earth", "__moon", "__sun_earth_rotating"):
                data[name + "_cycle" + suffix] = np.zeros((3, 3))
        data["Moon_solar_et"] = data["Earth_cycle_et"]
        for suffix in ("", "__heliocentric", "__earth", "__moon", "__sun_earth_rotating"):
            data["Moon_solar" + suffix] = np.zeros((3, 3))
        source = out / "reference_paths/fixture/paths.npz"
        source.parent.mkdir(parents=True)
        np.savez(source, **data)
        provenance = {"config": config}
        paths = {
            "schema": "observatory-reference-paths-v2",
            "source": provenance,
            "key": hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest(),
            "path": str(source),
            "sha256": sha256(source),
            "year": 2026,
            "start_et": 0.0,
            "end_et": 1.0,
            "curves": {body["name"]: {} for body in config["bodies"]},
        }
        selected = select_reference_paths(root, paths, 2026, config)
        return root, stage, validation, payload, closure, Path(selected["receipt"])

    def test_reference_revalidation_preserves_history_and_inherits_only_native_target_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure, selection = self.reference_scene_fixture(directory)
            retained = {path: Path(path).read_bytes() for path in (validation, selection, *[item["path"] for item in payload["evidence"]])}
            with patch("observatory.launching.scene_dependencies", return_value=(closure, "")):
                with self.assertRaisesRegex(ValueError, "stale file"):
                    resolve_scene(root)
                result = revalidate_scene_reference_paths(root, selection)
                resolved = resolve_scene(root)
                self.assertEqual(resolved, {key: result[key] for key in resolved})
            receipt = json.loads(Path(result["validation"]["path"]).read_text())
            proof = receipt["reference_revalidation"]
            self.assertEqual(receipt["native_identity"], payload["native_identity"])
            self.assertEqual(receipt["evidence"], payload["evidence"])
            self.assertEqual(result["stage"], str(stage))
            self.assertEqual(result["acceptance_scope"], "native_target_composition")
            self.assertIn("inherited", proof["native_evidence"])
            self.assertIn("pending", receipt["limitations"])
            self.assertEqual(
                proof["changed_dependencies"],
                [
                    {
                        "path": str(root / "outputs/reference_paths.npz"),
                        "before_sha256": payload["dependencies"][str(root / "outputs/reference_paths.npz")],
                        "after_sha256": sha256(root / "outputs/reference_paths.npz"),
                    }
                ],
            )
            for item in ("predecessor", "selection_receipt", "selected_manifest", "source_archive", "preserved_archive"):
                self.assertEqual(receipt["dependencies"][proof[item]["path"]], proof[item]["sha256"])
            for path, original in retained.items():
                self.assertEqual(Path(path).read_bytes(), original)

    def test_reference_revalidation_rejects_unproven_changes_without_publishing(self):
        for defect in (
            "asset",
            "stage",
            "configuration",
            "evidence",
            "predecessor",
            "backup",
            "selection_status",
            "selection_manifest",
            "archive",
            "metadata",
            "source_archive",
            "closure",
        ):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                root, stage, validation, payload, closure, selection = self.reference_scene_fixture(directory)
                pointer = root / "outputs/scene_current.json"
                before = pointer.read_bytes()
                data = json.loads(selection.read_text())
                targets = {
                    "asset": stage.with_name("target.usdc"),
                    "stage": stage,
                    "configuration": root / "outputs/config.json",
                    "evidence": Path(payload["evidence"][0]["path"]),
                    "predecessor": validation,
                    "backup": Path(data["previous"][0]["backup"]),
                    "archive": root / "outputs/reference_paths.npz",
                    "metadata": root / "outputs/reference_paths.json",
                    "source_archive": Path(data["manifest"]["path"]),
                }
                if defect in targets:
                    targets[defect].write_bytes(b"unrelated changed bytes")
                elif defect == "selection_status":
                    data["status"] = "preparing"
                    atomic_json(selection, data)
                elif defect == "selection_manifest":
                    data["manifest"]["curves"]["Earth"]["unrelated"] = "changed"
                    atomic_json(selection, data)
                else:
                    path = stage.with_name("new_asset.usdc")
                    path.write_bytes(b"new dependency")
                    closure["files"].append(str(path))
                with (
                    patch("observatory.launching.scene_dependencies", return_value=(closure, "")),
                    self.assertRaises((ValueError, KeyError, json.JSONDecodeError)),
                ):
                    revalidate_scene_reference_paths(root, selection)
                self.assertEqual(pointer.read_bytes(), before)

    def test_reference_revalidation_holds_pair_lock_and_keeps_pointer_on_publication_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure, selection = self.reference_scene_fixture(directory)
            pointer = root / "outputs/scene_current.json"
            before = pointer.read_bytes()

            def publication(*args):
                with (root / "outputs/reference_paths.selection.lock").open("a") as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                raise OSError("injected publication failure")

            with (
                patch("observatory.launching.scene_dependencies", return_value=(closure, "")),
                patch("observatory.launching.publish_scene_selection", side_effect=publication),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                revalidate_scene_reference_paths(root, selection)
            self.assertEqual(pointer.read_bytes(), before)

    def test_selection_rejects_omitted_composed_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            unseen = stage.with_name("unlisted.usdc")
            unseen.write_bytes(b"unlisted source")
            closure["files"].append(str(unseen))
            with patch("observatory.launching.scene_dependencies", return_value=(closure, "")), self.assertRaisesRegex(ValueError, "incomplete or changed"):
                publish_scene_selection(root, validation)
            self.assertFalse((root / "outputs/scene_current.json").exists())

    def test_selection_rejects_changed_runtime_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            atomic_json(root / "outputs/config.json", {"fixture": "changed configuration"})
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                publish_scene_selection(root, validation)

    def test_selection_requires_matching_native_target_evidence(self):
        for defect in ("pending", "wrong gate", "wrong assets", "no evidence", "unrelated evidence"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                root, stage, validation, payload, closure = self.scene_fixture(directory)
                if defect == "pending":
                    payload["status"] = "pending"
                elif defect == "wrong gate":
                    payload["gate"] = "builder_finished"
                elif defect == "wrong assets":
                    payload["native_identity"]["live_asset_overrides"]["manifest"] = {}
                elif defect == "no evidence":
                    payload["evidence"] = []
                else:
                    evidence = Path(payload["evidence"][0]["path"])
                    atomic_json(evidence, {"identity": {"session": "another-session"}})
                    payload["evidence"][0]["sha256"] = sha256(evidence)
                atomic_json(validation, payload)
                with patch("observatory.launching.scene_dependencies", return_value=(closure, "")), self.assertRaises(ValueError):
                    publish_scene_selection(root, validation)
                self.assertFalse((root / "outputs/scene_current.json").exists())

    def test_explicit_selection_must_match_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            with patch("observatory.launching.scene_dependencies", return_value=(closure, "")), self.assertRaisesRegex(ValueError, "matching explicit"):
                resolve_scene(root, root / "outputs/solar_system_observatory.usdc", validation)

    def test_reuse_validates_original_live_identity_independently_of_new_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            original = root / "outputs/solar_system_observatory.usdc"
            record, connection, live = self.live_fixture(root, original)
            atomic_json(root / "outputs/scene_current.json", {"stage": str(stage), "status": "not evaluated during reuse"})
            self.assertEqual(live_scene_record(root, connection, live), record)
            with self.assertRaisesRegex(ValueError, "requested scene differs"):
                live_scene_record(root, connection, live, stage)
            record, connection, live = self.live_fixture(root, stage)
            self.assertEqual(live_scene_record(root, connection, live)["stage"], str(stage))

    def test_reuse_rejects_stale_session_stage_hash_and_endpoint(self):
        for field in ("session", "stage", "stage_sha256", "endpoint"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root, stage, validation, payload, closure = self.scene_fixture(directory)
                record, connection, live = self.live_fixture(root, stage)
                if field == "stage_sha256":
                    connection[field] = "changed"
                elif field == "endpoint":
                    live[field] = {"host": "127.0.0.1", "port": 9999}
                else:
                    live[field] = "different"
                with self.assertRaises(ValueError):
                    live_scene_record(root, connection, live)

    def test_startup_uses_frozen_launch_scene_not_new_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root, stage, validation, payload, closure = self.scene_fixture(directory)
            record, connection, live = self.live_fixture(root, stage)
            environment = {
                "OBS_STAGE": str(stage),
                "OBS_STAGE_SHA256": sha256(stage),
                "OBS_CONFIGURATION_SHA256": sha256(root / "outputs/config.json"),
                "OBS_SESSION_ID": connection["session"],
            }
            atomic_json(root / "outputs/scene_current.json", {"stage": "different next-launch selection"})
            self.assertEqual(startup_scene(root, environment), stage)
            self.assertEqual(startup_scene(root, {}), root / "outputs/solar_system_observatory.usdc")
            stage.write_bytes(b"changed after launch")
            with self.assertRaisesRegex(ValueError, "stale file"):
                startup_scene(root, environment)

    def test_startup_rejects_launch_record_and_configuration_mismatch(self):
        for field in ("record", "config"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root, stage, validation, payload, closure = self.scene_fixture(directory)
                record, connection, live = self.live_fixture(root, stage)
                environment = {
                    "OBS_STAGE": str(stage),
                    "OBS_STAGE_SHA256": sha256(stage),
                    "OBS_CONFIGURATION_SHA256": sha256(root / "outputs/config.json"),
                    "OBS_SESSION_ID": connection["session"],
                }
                if field == "config":
                    atomic_json(root / "outputs/config.json", {"changed": True})
                else:
                    record["stage"] = "another stage"
                    atomic_json(Path(connection["log_directory"]) / "launch.json", record)
                with self.assertRaises(ValueError):
                    startup_scene(root, environment)

    def allocation_fixture(self, directory, membership="0::/system.slice/slurmstepd.scope/job_123/step_0/user/task_0", cpus="9-14,73-78"):
        root = Path(directory)
        process = root / "proc/456"
        process.mkdir(parents=True)
        (process / "cgroup").write_text(membership + "\n")
        group = root / "cgroup/system.slice/slurmstepd.scope/job_123/step_0/user/task_0"
        group.mkdir(parents=True)
        (group / "cpuset.cpus.effective").write_text(cpus + "\n")
        return {"proc_root": root / "proc", "cgroup_root": root / "cgroup"}

    def test_allocation_identity_survives_selected_cpu_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = self.allocation_fixture(directory)
            with patch("observatory.launching.os.sched_getaffinity", return_value={9, 10, 11}):
                self.assertEqual(allocation_cpu_ids(456, "123", **roots), list(range(9, 15)) + list(range(73, 79)))

    def test_allocation_identity_rejects_another_scheduler_job(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = self.allocation_fixture(directory)
            with self.assertRaisesRegex(RuntimeError, "identified scheduler job"):
                allocation_cpu_ids(456, "999", **roots)

    def test_allocation_identity_rejects_affinity_outside_cgroup(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = self.allocation_fixture(directory)
            with patch("observatory.launching.os.sched_getaffinity", return_value={0, 9}), self.assertRaisesRegex(RuntimeError, "exceeds"):
                allocation_cpu_ids(456, "123", **roots)

    def test_allocation_identity_rejects_empty_or_invalid_effective_boundary(self):
        for cpus in ("", "5-2", "0-1-2", "one", "0,"):
            with self.subTest(cpus=cpus), tempfile.TemporaryDirectory() as directory:
                roots = self.allocation_fixture(directory, cpus=cpus)
                with self.assertRaises(RuntimeError):
                    allocation_cpu_ids(456, "123", **roots)

    def test_allocation_identity_requires_unified_scheduler_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = self.allocation_fixture(directory, membership="4:cpuset:/legacy/job_123")
            with self.assertRaisesRegex(RuntimeError, "unique unified"):
                allocation_cpu_ids(456, "123", **roots)

    def test_recovery_receipt_survives_original_launcher_update(self):
        with tempfile.TemporaryDirectory() as directory:
            original = LaunchJournal(directory, "test")
            recovery = LaunchJournal(directory, "test")
            recovery.update(performance_acceptance="GO", performance_report="measured.json")
            original.update(status="completed")
            receipt = json.loads((Path(directory) / "status.json").read_text())
            self.assertEqual(receipt["performance_acceptance"], "GO")
            self.assertEqual(receipt["performance_report"], "measured.json")

    def test_native_mcp_identity_uses_result_envelope(self):
        reply = {"status": "success", "result": {"status": "success", "session": "observed-session", "pid": 123}}
        self.assertEqual(mcp_result(reply)["session"], "observed-session")

    def test_nested_native_error_is_not_success(self):
        with self.assertRaisesRegex(RuntimeError, "operation failed"):
            mcp_result({"status": "success", "result": {"status": "error", "message": "failed"}})

    def test_first_launch_enters_bounded_preparation(self):
        with patch.dict(os.environ, {}, clear=True):
            mode, wall = launch_mode("auto", False, "08:00:00")
        self.assertEqual(mode, "auto")
        self.assertEqual(duration_seconds(wall), 1800)

    def test_probe_cannot_inherit_long_runtime(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "bypass"):
                launch_mode("auto", True, "08:00:00")

    def test_requested_short_session_keeps_its_duration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(launch_mode("auto", False, "00:10:00")[1], "00:10:00")
            self.assertEqual(launch_mode("validated", False, "08:00:00")[1], "00:30:00")

    def test_probe_allocation_cannot_be_extended_by_override(self):
        with patch.dict(os.environ, {"OBS_PROBE_JOB_TIME": "08:00:00"}, clear=True):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                launch_mode("auto", False, "08:00:00")

    def test_failed_preapplication_attempt_has_terminal_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = LaunchJournal(directory, "test")
            journal.fail(ValueError("invalid selected GPU"))
            receipt = json.loads((Path(directory) / "failure.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertFalse(receipt["application_started"])
            self.assertEqual(receipt["error"]["type"], "ValueError")

    def test_modified_dependency_invalidates_cached_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.usda"
            path.write_text("original")
            cache = {}
            before = file_identity(path, cache)
            path.write_text("modified")
            self.assertNotEqual(file_identity(path, cache), before)

    def test_interrupted_input_hashing_resumes_from_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"input_{index}.bin" for index in range(3)]
            for index, path in enumerate(paths):
                path.write_bytes(bytes([index]) * (index + 1))
            cache_path = root / "runtime/input_hash_cache.json"
            hashed = []

            def interrupted(path):
                if Path(path).name == "input_2.bin":
                    raise KeyboardInterrupt
                hashed.append(Path(path).name)
                return sha256(path)

            with (
                patch.dict(os.environ, {"OBS_HASH_CACHE_CHECKPOINT_S": "0"}),
                patch("observatory.launching.sha256", side_effect=interrupted),
                self.assertRaises(KeyboardInterrupt),
            ):
                hash_launch_inputs(paths, {}, cache_path)
            cache = json.loads(cache_path.read_text())
            self.assertEqual(sorted(Path(name).name for name in cache), ["input_0.bin", "input_1.bin"])
            hashed.clear()
            with patch("observatory.launching.sha256", side_effect=lambda path: hashed.append(Path(path).name) or sha256(path)):
                digests = hash_launch_inputs(paths, cache, cache_path)
                self.assertEqual(hashed, ["input_2.bin"])
                hashed.clear()
                self.assertEqual(hash_launch_inputs(paths, json.loads(cache_path.read_text()), cache_path), digests)
                self.assertEqual(hashed, [])
            self.assertEqual(digests, {str(path): sha256(path) for path in paths})

    def test_invalid_duration_is_rejected(self):
        for value in ("0", "unlimited", "-1", "one", "1:2:3:4"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                duration_seconds(value)


class SessionLeaseTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.proc = self.root / "proc"
        self.proc.mkdir()
        self.lease = SessionLease(self.root / "session.lock", "owned-session", self.proc)
        self.addCleanup(lambda: self.lease.stream.close() if self.lease.stream is not None and not self.lease.stream.closed else None)

    def assert_available(self):
        with self.lease.path.open("a") as contender:
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def assert_held(self):
        with self.lease.path.open("a") as contender, self.assertRaises(BlockingIOError):
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def process(self, pid, session, state="S"):
        directory = self.proc / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} (camera (worker)) {state} 1 0 0\n")
        (directory / "environ").write_bytes(f"OBS_SESSION_ID={session}\0".encode())
        return directory

    def launcher(self):
        path = Path(__file__).resolve().parents[2] / "tools/observatory/launch.py"
        spec = importlib.util.spec_from_file_location("observatory_launch_lifecycle_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.SESSION_LEASE = self.lease
        module.JOURNAL = LaunchJournal(self.root / "logs", "owned-session")
        return module

    def test_alive_child_refuses_release_even_without_session_receipt(self):
        self.lease.acquire()
        self.lease.launched = True
        self.lease.child = Mock(pid=101)
        self.lease.child.poll.return_value = None
        self.assertFalse(self.lease.release())
        self.assert_held()
        self.lease.child.poll.return_value = 0
        self.assertTrue(self.lease.release())
        self.assert_available()

    def test_exited_srun_does_not_release_live_native_or_worker(self):
        self.lease.acquire()
        self.lease.launched = True
        self.lease.child = Mock(pid=101)
        self.lease.child.poll.return_value = 1
        native = self.process(102, "owned-session")
        worker = self.process(103, "owned-session")
        self.process(104, "another-session")
        self.assertFalse(self.lease.release())
        self.assertEqual({row["pid"] for row in self.lease.last_probe["blockers"]}, {102, 103})
        (native / "stat").write_text("102 (native) Z 1\n")
        self.assertFalse(self.lease.release())
        self.assert_held()
        (worker / "environ").write_bytes(b"OBS_SESSION_ID=owned-session-reused-pid\0")
        self.assertTrue(self.lease.release())
        self.assert_available()

    def test_unverified_process_state_retains_lock(self):
        self.lease.acquire()
        self.lease.launched = True
        native = self.process(102, "owned-session")
        (native / "stat").write_text("unreadable process identity")
        self.assertFalse(self.lease.release())
        self.assert_held()
        self.assertEqual(self.lease.last_probe["blockers"][0]["reason"], "process ownership is unverified")
        (native / "stat").write_text("102 (native) Z 1\n")
        self.assertTrue(self.lease.release())

    def test_protected_process_older_than_session_does_not_retain_lock(self):
        self.lease.acquire()
        self.lease.launched = True
        self.lease.started_ticks = 200
        protected = self.process(102, "unrelated")
        fields = ["S"] + ["0"] * 18 + ["100"]
        (protected / "stat").write_text("102 (protected service) " + " ".join(fields))
        original = Path.read_bytes

        def read(path):
            if path == protected / "environ":
                raise PermissionError("protected environment")
            return original(path)

        with patch.object(Path, "read_bytes", read):
            self.assertTrue(self.lease.release())
        self.assert_available()
        self.assertEqual(self.lease.last_probe["excluded_unrelated_processes"][0]["reason"], "process predates this unique session")

    def test_protected_allocation_membership_is_checked_before_release(self):
        runtime = self.root / "runtime"
        runtime.mkdir()
        self.lease.path = runtime / "session.lock"
        self.lease.acquire()
        self.lease.launched = True
        self.lease.started_ticks = 200
        protected = self.process(102, "unreadable")
        (protected / "stat").write_text("102 (protected worker) " + " ".join(["S"] + ["0"] * 18 + ["300"]))
        receipt = self.root / "session.json"
        receipt.write_text(json.dumps({"session": "owned-session", "scheduler_job_id": "5418"}))
        original = Path.read_bytes

        def read(path):
            if path == protected / "environ":
                raise PermissionError("protected environment")
            return original(path)

        with patch.object(Path, "read_bytes", read):
            self.assertFalse(self.lease.release())
            (protected / "cgroup").write_text("0::/slurm/uid_1000/job_5418/step_0\n")
            self.assertFalse(self.lease.release())
            self.assert_held()
            (protected / "cgroup").write_text("0::/system.slice/unrelated.service\n")
            receipt.write_text(json.dumps({"session": "another-session", "scheduler_job_id": "5418"}))
            self.assertFalse(self.lease.release())
            receipt.write_text(json.dumps({"session": "owned-session", "scheduler_job_id": "5418"}))
            self.assertTrue(self.lease.release())
        self.assert_available()
        self.assertEqual(self.lease.last_probe["excluded_unrelated_processes"][0]["scheduler_job_id"], "5418")

    def test_failed_lock_acquisition_closes_unowned_descriptor(self):
        self.lease.acquire()
        contender = SessionLease(self.lease.path, "other-session", self.proc)
        descriptor = self.lease.path.open("a")
        with patch.object(Path, "open", return_value=descriptor), self.assertRaises(BlockingIOError):
            contender.acquire()
        self.assertTrue(descriptor.closed)
        self.assertIsNone(contender.stream)
        self.assert_held()

    def test_preflight_exception_releases_before_prompt_while_traceback_lives(self):
        module = self.launcher()

        def preflight():
            self.lease.acquire()
            raise RuntimeError("preflight failed before Popen")

        with (
            patch.object(module, "main", side_effect=preflight),
            patch.object(module.sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: self.assert_available()) as prompt,
        ):
            with self.assertRaisesRegex(RuntimeError, "before Popen"):
                module.cli()
        self.assertEqual(prompt.call_count, 1)
        self.assertTrue(self.lease.stream.closed)
        self.assertTrue(json.loads((module.JOURNAL.directory / "session_lock.json").read_text())["release_allowed"])

    def test_clean_exit_releases_before_retained_terminal(self):
        module = self.launcher()

        def complete():
            self.lease.acquire()
            self.lease.launched = True
            self.lease.child = Mock(pid=101)
            self.lease.child.poll.return_value = 0
            module.RETAIN_TERMINAL = True

        with (
            patch.object(module, "main", side_effect=complete),
            patch.object(module.sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: self.assert_available()) as prompt,
        ):
            module.cli()
        self.assertEqual(prompt.call_count, 1)
        self.assertTrue(self.lease.stream.closed)

    def test_accounting_failure_after_child_exit_releases_before_prompt(self):
        module = self.launcher()
        failure = subprocess.CalledProcessError(1, ["sacct"])

        def accounting():
            self.lease.acquire()
            self.lease.launched = True
            self.lease.child = Mock(pid=101)
            self.lease.child.poll.return_value = 0
            raise failure

        with (
            patch.object(module, "main", side_effect=accounting),
            patch.object(module.sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: self.assert_available()),
            patch("observatory.launching.subprocess.check_output", side_effect=AssertionError("cleanup must not depend on accounting")),
        ):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                module.cli()
        self.assertIs(raised.exception, failure)
        self.assertTrue(self.lease.stream.closed)

    def test_error_does_not_offer_close_prompt_while_owned_child_is_alive(self):
        module = self.launcher()
        self.lease.child = Mock(pid=101, stdout=None)
        self.lease.child.poll.return_value = None

        def failure():
            self.lease.acquire()
            self.lease.launched = True
            raise RuntimeError("live stream failure")

        def progress(_):
            self.assert_held()
            self.assertEqual(prompt.call_count, 0)
            self.lease.child.poll.return_value = 0

        with (
            patch.object(module, "main", side_effect=failure),
            patch.object(module.sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: self.assert_available()) as prompt,
            patch.object(module.time, "sleep", side_effect=progress),
        ):
            with self.assertRaisesRegex(RuntimeError, "live stream failure"):
                module.cli()
        self.assertEqual(prompt.call_count, 1)
        self.assertTrue(self.lease.stream.closed)

    def test_failed_completion_system_exit_also_releases_before_prompt(self):
        module = self.launcher()

        def failure():
            self.lease.acquire()
            module.RETAIN_TERMINAL = True
            raise SystemExit(1)

        with (
            patch.object(module, "main", side_effect=failure),
            patch.object(module.sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=lambda _: self.assert_available()),
        ):
            with self.assertRaises(SystemExit) as raised:
                module.cli()
        self.assertEqual(raised.exception.code, 1)
        self.assertTrue(self.lease.stream.closed)


if __name__ == "__main__":
    unittest.main()
