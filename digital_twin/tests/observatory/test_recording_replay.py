"""Verify exact-state rerender custody, source transitions and complete segmented surveys."""

import asyncio
import copy
import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from observatory.common import atomic_json, sha256
from observatory.recording_replay import RecordedComposite, apply_recorded_pair, start_replay, transitioned_checkpoint, validate_composed_sequence


def identity(source, branch):
    return {"branch": branch, "environment_branch": "world", "source": {"implementation_sha256": source}, "solver_owner": "encounter"}


def sequence(directory, name, epochs, owner, *, count, completed=False):
    path = directory / name / "manifest.json"
    record = {
        "schema": "observatory-scientific-sequence-v1",
        "id": name,
        "manifest": str(path),
        "status": "completed" if completed else "stopped",
        "sampling": "encounter",
        "branch": "world",
        "initial_et": epochs[0],
        "step_tdb_seconds": 30.0,
        "camera_path": "/Inspector/Camera",
        "count": count,
        "frames": [],
        "encounter_identity": owner,
        "capture_configuration": {},
        "exposure_model": "retained instantaneous sample",
        "source_sha256": "capture-source",
    }
    for index, epoch in enumerate(epochs):
        packet = {**copy.deepcopy(owner), "et": epoch, "tdb_et_s": epoch, "phase": "survey", "status": "running"}
        world = {"epoch": {"tdb_et_s": epoch}, "branch": "world", "bodies": [{"state": [epoch]}], "provider": {"id": "original"}, "provenance": {}}
        camera = {
            "path": record["camera_path"],
            "inspector_packet": packet,
            **dict.fromkeys(
                ("eye_eclipj2000_m", "camera_to_eclipj2000", "velocity_eclipj2000_m_s", "intrinsics_pixels", "resolution", "mount", "reference_instrument"), []
            ),
        }
        state = {
            "physical_packet": world,
            "truth": {"world_packet": world, "inspector_packet": packet},
            "snapshot": {"et": epoch, "branch": "world"},
            "camera": camera,
            "sequence": {"id": name, "index": index},
            "capture_configuration": {},
            "state": {"encounter": {"selection_record": {"target": "target", "manifest": {"path": "asset"}, "resolved_configuration": {}}}},
        }
        state_path = path.parent / str(index) / "state.json"
        atomic_json(state_path, state)
        capture = state_path.parent / "manifest.json"
        atomic_json(capture, {"files": [{"path": str(state_path), "sha256": sha256(state_path), "bytes": state_path.stat().st_size}]})
        record["frames"].append({"index": index, "et": epoch, "manifest": str(capture), "manifest_sha256": sha256(capture), "state": str(state_path)})
    if completed:
        record["completion"] = {
            "reason": "encounter_complete",
            "frames": len(epochs),
            "packet": {**owner, "et": epochs[-1] + 5.0, "phase": "retreat", "status": "complete", "reason": ""},
        }
    atomic_json(path, record)
    return record


def checkpoint(directory, name, core, packet):
    receipt = directory / (name + ".json")
    from observatory.encounter_service import digest

    atomic_json(receipt, {"checkpoint_core_sha256": digest(core), "source": core["identity"], "state": packet, "initialization": True, "physics_steps": []})
    path = directory / (name + ".checkpoint.json")
    atomic_json(path, {"schema": "observatory-encounter-checkpoint-v1", "core": core, "receipt": str(receipt), "receipt_sha256": sha256(receipt)})
    return path


def equivalence(directory, parent, old_sha, new_sha):
    old = json.loads(parent.read_text())["core"]
    retained = directory / "retained_interval.json"
    atomic_json(retained, {"state": {"et": old["et"] + 5.0}, "physics_steps": [{"row": 1}], "source": {"implementation_sha256": old_sha}})
    row = {"et": old["et"] + 5.0, "physics_steps": 1, "retained_receipt": str(retained), "retained_sha256": sha256(retained), "exact_match": True}
    comparison = directory / "comparison.json"
    atomic_json(
        comparison,
        {
            "identity": {"baseline_sha256": old_sha, "candidate_sha256": new_sha, "checkpoint_path": str(parent), "checkpoint_sha256": sha256(parent)},
            "records": [{"kind": kind, "intervals": [row]} for kind in ("baseline", "candidate")],
        },
    )
    proof = directory / "equivalence.json"
    value = {
        "schema": "observatory-encounter-source-equivalence-v1",
        "status": "passed",
        "old_implementation_sha256": old_sha,
        "new_implementation_sha256": new_sha,
        "checkpoint": {"path": str(parent), "sha256": sha256(parent)},
        "comparison": {"path": str(comparison), "sha256": sha256(comparison)},
    }
    atomic_json(proof, value)
    return proof, value


class RecordedCompositeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.record = sequence(self.root, "source", [0.0, 30.0], identity("old", "old-branch"), count=4)

    def test_exact_packets_are_copied_without_interpolation_or_source_rewriting(self):
        archive = RecordedComposite(self.record["manifest"])
        original = archive.frames[1]["metadata"]
        self.assertEqual(archive.packet(30.0, None, "world"), original["truth"]["inspector_packet"])
        self.assertIsNone(archive.handover_target(30.0))
        with self.assertRaisesRegex(ValueError, "no exact"):
            archive.packet(15.0, None, "world")
        world = archive.replay_packet(1, {"id": "replay"}, 7)
        self.assertEqual(world["bodies"], original["physical_packet"]["bodies"])
        self.assertEqual(world["sequence"], 7)
        self.assertEqual(world["state_kind"], "recorded")
        self.assertEqual(original["physical_packet"]["provider"], {"id": "original"})

    def test_digest_epoch_camera_and_identity_disagreements_are_rejected(self):
        archive = RecordedComposite(self.record["manifest"])
        metadata = archive.frames[0]["metadata"]
        for mutate in (
            lambda value: value["camera"].update(path="other"),
            lambda value: value["truth"]["inspector_packet"].update(et=1),
            lambda value: value["truth"]["inspector_packet"]["source"].update(implementation_sha256="other"),
            lambda value: value["sequence"].update(index=1),
        ):
            candidate = copy.deepcopy(metadata)
            mutate(candidate)
            with self.assertRaises(ValueError):
                RecordedComposite.validate_pair(self.record, self.record["frames"][0], candidate)
        Path(self.record["frames"][0]["state"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            RecordedComposite(self.record["manifest"])

    def test_world_rejection_preserves_inspector_and_success_commits_pair_before_render(self):
        archive = RecordedComposite(self.record["manifest"])
        owner = types.SimpleNamespace(
            sequence=0, lease=types.SimpleNamespace(identity=lambda: {"id": "replay"}), publish_external=Mock(side_effect=ValueError("rejected"))
        )
        encounter = types.SimpleNamespace(packet={"old": True}, previous_packet=None, staged_packet=None)
        runtime = types.SimpleNamespace(
            physics=types.SimpleNamespace(provider=owner), encounter=encounter, validate_native_packet=Mock(), apply_owner_snapshot=Mock()
        )
        with self.assertRaisesRegex(ValueError, "rejected"):
            apply_recorded_pair(runtime, archive, 1)
        self.assertEqual(encounter.packet, {"old": True})
        runtime.apply_owner_snapshot.assert_not_called()
        owner.publish_external.side_effect = None
        runtime.apply_owner_snapshot.side_effect = lambda: self.assertEqual(encounter.packet["et"], 30.0)
        apply_recorded_pair(runtime, archive, 1)

    def composed(self):
        first = self.record
        tail = sequence(self.root, "tail", [60.0, 90.0], identity("new", "new-branch"), count=2, completed=True)
        old = {
            "identity": first["encounter_identity"]["source"],
            "branch": "old-branch",
            "config": {"parameters": {}},
            "et": 50.0,
            "step_id": 5,
            "pending": [[51.0, [0.2]]],
            "rotation": [[1.0]],
            "resources": {"value": 7},
        }
        parent = checkpoint(self.root, "parent", old, {**first["encounter_identity"], "et": 50.0})
        proof, value = equivalence(self.root, parent, "old", "new")
        parent_record = json.loads(parent.read_text())
        lineage = {
            "parent_checkpoint_sha256": sha256(parent),
            "parent_receipt_sha256": parent_record["receipt_sha256"],
            "parent_identity": old["identity"],
            "parent_branch": old["branch"],
            "epoch_tdb_s": 50.0,
            "step_id": 5,
            "equivalence_receipt_sha256": sha256(proof),
            "equivalence": value,
        }
        new = {
            **copy.deepcopy(old),
            "identity": tail["encounter_identity"]["source"],
            "branch": "new-branch",
            "config": {**old["config"], "source_transition": lineage},
        }
        fork = checkpoint(self.root, "fork", new, {**tail["encounter_identity"], "et": 50.0})
        record = {key: copy.deepcopy(first[key]) for key in ("branch", "initial_et", "count", "step_tdb_seconds", "camera_path", "capture_configuration")}
        record.update(
            composition="observatory-sequence-source-transition-v1", status="completed", segments=[], frames=[], completion={**tail["completion"], "frames": 4}
        )
        for source in (first, tail):
            offset = len(record["frames"])
            record["segments"].append(
                {
                    "manifest": source["manifest"],
                    "manifest_sha256": sha256(source["manifest"]),
                    "first_index": offset,
                    "frames": len(source["frames"]),
                    "encounter_identity": source["encounter_identity"],
                }
            )
            record["frames"].extend(
                {**frame, "index": offset + frame["index"], "source_sequence": source["id"], "source_index": frame["index"]} for frame in source["frames"]
            )
        record["source_transition"] = {
            key: {"path": str(path), "sha256": sha256(path)} for key, path in (("parent_checkpoint", parent), ("checkpoint", fork), ("equivalence", proof))
        }
        return record

    def composed_with_continuations(self):
        """Prefix, a stopped first continuation, and a completed second continuation that re-sampled the seam epoch."""
        record = self.composed()
        owner = identity("new", "new-branch")
        middle = sequence(self.root, "middle", [60.0, 90.0], owner, count=2)
        final = sequence(self.root, "final", [90.0, 120.0], owner, count=2, completed=True)
        record["frames"] = [frame for frame in record["frames"] if frame["source_sequence"] != "tail"]
        record["segments"] = record["segments"][:1]
        for source, skipped in ((middle, 0), (final, 1)):
            offset = len(record["frames"])
            segment = {
                "manifest": source["manifest"],
                "manifest_sha256": sha256(source["manifest"]),
                "first_index": offset,
                "frames": len(source["frames"]) - skipped,
                "encounter_identity": source["encounter_identity"],
            }
            if skipped:
                segment["skipped_seam_frames"] = skipped
            record["segments"].append(segment)
            record["frames"].extend(
                {**frame, "index": offset + frame["index"] - skipped, "source_sequence": source["id"], "source_index": frame["index"]}
                for frame in source["frames"][skipped:]
            )
        record["completion"] = {**final["completion"], "frames": len(record["frames"])}
        return record, middle, final

    def test_continuations_on_the_new_source_compose_with_one_named_seam_duplicate(self):
        record, middle, final = self.composed_with_continuations()
        result = validate_composed_sequence(record)
        self.assertEqual([frame["et"] for frame in record["frames"]], [0.0, 30.0, 60.0, 90.0, 120.0])
        self.assertEqual(result["terminal_identity"], final["encounter_identity"])
        broken = copy.deepcopy(record)
        broken["segments"][2].pop("skipped_seam_frames")
        broken["segments"][2]["frames"] = 2
        with self.assertRaisesRegex(ValueError, "inventory or identity differs|original capture custody"):
            validate_composed_sequence(broken)
        foreign = copy.deepcopy(record)
        foreign["segments"][2]["encounter_identity"] = identity("other", "other-branch")
        with self.assertRaisesRegex(ValueError, "inventory or identity differs|share the transitioned"):
            validate_composed_sequence(foreign)

    def test_composition_preserves_both_identities_and_exact_grid_across_unsampled_boundary(self):
        record = self.composed()
        result = validate_composed_sequence(record)
        self.assertEqual(result["terminal_identity"]["source"]["implementation_sha256"], "new")
        self.assertNotIn("encounter_identity", record)
        self.assertEqual([frame["et"] for frame in record["frames"]], [0.0, 30.0, 60.0, 90.0])
        for mutate in (
            lambda value: value["frames"][2].update(et=50.0),
            lambda value: value["frames"][2].update(source_index=1),
            lambda value: value["completion"]["packet"].update(status="aborted"),
            lambda value: value.update(encounter_identity=value["segments"][0]["encounter_identity"]),
            lambda value: value["frames"].pop(),
        ):
            candidate = copy.deepcopy(record)
            mutate(candidate)
            with self.assertRaises((ValueError, IndexError)):
                validate_composed_sequence(candidate)

    def test_equivalence_wrapper_cannot_relabel_a_different_measured_source_or_interval(self):
        from observatory.recording_replay import validate_equivalence_comparison

        record = self.composed()
        proof = json.loads(Path(record["source_transition"]["equivalence"]["path"]).read_text())
        comparison = json.loads(Path(proof["comparison"]["path"]).read_text())
        for mutate in (
            lambda value: value["identity"].update(candidate_sha256="unmeasured-source"),
            lambda value: value["records"][1]["intervals"][0].update(et=51.0),
            lambda value: value["records"][1]["intervals"][0].update(retained_sha256="other"),
        ):
            changed = copy.deepcopy(comparison)
            mutate(changed)
            with self.assertRaises(ValueError):
                validate_equivalence_comparison(changed, proof)
        result = validate_composed_sequence(record)
        self.assertIn(self.root / "retained_interval.json", result["files"])

    def test_composition_validates_immutable_evidence_after_relocation(self):
        record = self.composed()
        with tempfile.TemporaryDirectory() as destination:
            relocated = Path(destination) / "evidence"
            shutil.copytree(self.root, relocated)

            def resolve(path):
                value = Path(path)
                if not value.is_relative_to(self.root):
                    raise ValueError("evidence path was resolved twice or escaped its original attempt")
                return relocated / value.relative_to(self.root)

            result = validate_composed_sequence(record, resolve=resolve)
            self.assertTrue(all(path.is_relative_to(relocated) for path in result["files"]))

    def test_composition_rejects_rehashed_transition_with_changed_controller_state(self):
        record = self.composed()
        path = Path(record["source_transition"]["checkpoint"]["path"])
        changed = json.loads(path.read_text())
        changed["core"]["pending"][0][1][0] += 0.1
        receipt = json.loads(Path(changed["receipt"]).read_text())
        new = checkpoint(self.root, "tampered", changed["core"], receipt["state"])
        record["source_transition"]["checkpoint"] = {"path": str(new), "sha256": sha256(new)}
        with self.assertRaisesRegex(ValueError, "accepted checkpoint state"):
            validate_composed_sequence(record)


class SourceTransitionTests(unittest.TestCase):
    def test_checkpoint_environment_retains_input_origin_across_provider_lease_change(self):
        from test_encounter import ENGINEERING, STUDY, environment

        from observatory.encounter import Encounter
        from observatory.recording_replay import validate_checkpoint_world

        engineering = json.loads(ENGINEERING.read_text())
        config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        left = environment()
        left["provenance"]["environment_provider"] = {"session": "original"}
        core = Encounter(engineering, config, left)
        snapshot = {
            "et": core.et,
            "branch": left["branch"],
            "states": [left["target"]["state"], left["gravitating_bodies"][0]["state"]],
            "active": [True, True],
            "orientations": {"JWST": left["target"]["body_to_inertial"]},
        }
        restored = validate_checkpoint_world({"et": core.et, "environment": left}, snapshot, {"JWST": 0, "Sun": 1}, "JWST", copy.deepcopy(left))
        right = environment(core.p["integration_step_s"])
        right["provenance"]["environment_provider"] = {"session": "new-live-provider"}
        with self.assertRaises(ValueError):
            core.advance(right)
        right["provenance"] = restored
        state = core.advance(right)
        self.assertEqual(state["et"], right["et"])
        self.assertEqual(core.environment["provenance"]["environment_provider"]["session"], "original")
        changed = copy.deepcopy(snapshot)
        changed["states"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "world state differs"):
            validate_checkpoint_world({"et": left["et"], "environment": left}, changed, {"JWST": 0, "Sun": 1}, "JWST", copy.deepcopy(left))

    def test_restoration_compares_rebuilt_gravity_centers_instead_of_visible_body_centers(self):
        from observatory.recording_replay import validate_checkpoint_world

        environment = {
            "branch": "retained",
            "target": {"name": "target", "state": [1.0] * 6, "body_to_inertial": [[1.0]]},
            "gravitating_bodies": [{"name": "source", "state": [2.0] * 6}],
            "provenance": {"origin": "retained"},
        }
        core = {"et": 30.0, "environment": environment}
        snapshot = {"et": 30.0, "branch": "retained", "active": [True, True], "states": [[1.0] * 6, [3.0] * 6], "orientations": {"target": [[1.0]]}}
        self.assertEqual(validate_checkpoint_world(core, snapshot, {"target": 0, "source": 1}, "target", copy.deepcopy(environment)), environment["provenance"])
        changed = copy.deepcopy(environment)
        changed["gravitating_bodies"][0]["state"][0] += 1
        with self.assertRaisesRegex(ValueError, "rebuilt physical environment differs"):
            validate_checkpoint_world(core, snapshot, {"target": 0, "source": 1}, "target", changed)

    def test_actual_checkpoint_transition_preserves_complete_core_and_strict_restore(self):
        from test_encounter import ENGINEERING, STUDY, environment

        from observatory.encounter import Encounter
        from observatory.encounter_service import plain

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engineering = json.loads(ENGINEERING.read_text())
            config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
            current = Encounter(engineering, config, environment())
            actual_sha = current.identity["implementation_sha256"]
            current.identity["implementation_sha256"] = "retained-test-oracle"
            current.branch = "retained-test-branch"
            old = plain({key: value for key, value in current.__dict__.items() if key not in ("earth_model", "interval_records")})
            parent = checkpoint(root, "parent", old, current.state())
            original_bytes = parent.read_bytes()
            proof, _ = equivalence(root, parent, "retained-test-oracle", actual_sha)
            result = transitioned_checkpoint(parent, proof, engineering, config)
            self.assertEqual(parent.read_bytes(), original_bytes)
            self.assertNotEqual(old["identity"], result["identity"])
            self.assertNotEqual(old["branch"], result["branch"])
            for key in old.keys() - {"identity", "branch", "config"}:
                self.assertEqual(result[key], old[key], key)
            restored = Encounter.restore(result)
            self.assertEqual(restored.state()["et"], current.state()["et"])
            with self.assertRaisesRegex(ValueError, "identity changed"):
                Encounter.restore(old)
            rejected = json.loads(proof.read_text())
            rejected["new_implementation_sha256"] = "different"
            atomic_json(proof, rejected)
            with self.assertRaisesRegex(ValueError, "both implementations"):
                transitioned_checkpoint(parent, proof, engineering, config)


class ReplayResumeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = sequence(self.root, "source", [0.0, 30.0], identity("old", "branch"), count=4)
        archive = RecordedComposite(self.source["manifest"])
        self.coverage_calls = 0
        self.capture_calls = 0
        self.metadata = archive.frames[-1]["metadata"]
        outer = self

        class Sequence:
            def __init__(self, runtime):
                self.runtime = runtime
                self.stop_requested = False
                self.future = None

            def state(self):
                return self.record

            def checkpoint(self, status, **extra):
                self.record.update(status=status, **extra)
                atomic_json(self.record["manifest"], self.record)

            async def coverage(self, record):
                outer.coverage_calls += 1
                return {"target": "target", "retried": True}

        self.sequence_module = types.SimpleNamespace(RecordingSequence=Sequence, verify_frames=lambda record: None)
        self.capture_module = types.SimpleNamespace(
            configuration=lambda *args: {}, require_same=lambda *args: None, camera_sample=lambda *args: self.metadata["camera"]
        )

        class Provider:
            mode = "builtin"
            sequence = 0
            lease = types.SimpleNamespace(provider_id="original", identity=lambda: {"id": "replay"})

            def offer_external(self, identity):
                return {"provider": {"id": "replay"}}

            async def handoff(self, offer, packet, kind):
                self.mode = "external"
                self.lease = types.SimpleNamespace(provider_id="observatory.recorded_composite", identity=lambda: {"id": "replay"})
                self.publish_external(packet)

            def publish_external(self, packet):
                self.world = packet
                self.sequence = packet["sequence"]

            def export_packet(self):
                return self.world

            def snapshot(self):
                return {"et": self.world["epoch"]["tdb_et_s"]}

        async def release():
            return None

        encounter = types.SimpleNamespace(
            solver_owned=False,
            busy=False,
            packet={"old": True},
            previous_packet=None,
            staged_packet=None,
            _validated_selection=Mock(),
            _verified_asset=Mock(return_value={}),
            _compose=Mock(return_value={}),
            _composition_backup=Mock(return_value="backup"),
            _restore_composition=Mock(),
        )
        self.runtime = types.SimpleNamespace(
            root=self.root,
            session="fresh",
            check_provider_transition=Mock(),
            encounter=encounter,
            recording=types.SimpleNamespace(active=False),
            recorder=types.SimpleNamespace(busy=False, pool=None, release=release, restore_camera=Mock()),
            physics=types.SimpleNamespace(provider=Provider()),
            identity=lambda: {"source_sha256": "current"},
            acquire_transport_hold=Mock(return_value="token"),
            release_transport_hold=Mock(),
            telescope_geometry=lambda target: {},
            mission={"old": True},
            validate_native_packet=Mock(),
            apply_owner_snapshot=Mock(),
            track_task=lambda coroutine, name: asyncio.create_task(coroutine),
        )
        resume = copy.deepcopy(self.source)
        self.resume = "a" * 32
        resume.update(
            id=self.resume,
            manifest=str(self.root / "outputs/sequences" / self.resume / "manifest.json"),
            source_sha256="current",
            recorded_source={"id": "source", "manifest_sha256": archive.manifest_sha256, "frames": 2},
            coverage={"error": "prior coverage failure"},
        )
        for frame, item in zip(resume["frames"], archive.frames, strict=True):
            frame["source_state_sha256"] = item["state_sha256"]
        atomic_json(resume["manifest"], resume)

    async def test_completed_prefix_resume_restores_last_pair_and_retries_coverage(self):
        with patch.dict("sys.modules", {"observatory.recording_sequence": self.sequence_module, "observatory.capture_contract": self.capture_module}):
            start_replay(self.runtime, self.source["manifest"], self.resume)
            result = await self.runtime.recording.future
        self.assertTrue(result["cache_hit"])
        self.assertEqual(self.runtime.encounter.packet["et"], 30.0)
        self.assertEqual(self.runtime.physics.provider.snapshot()["et"], 30.0)
        self.assertEqual(self.coverage_calls, 1)
        self.assertEqual(self.runtime.recording.record["status"], "stopped")
        self.assertFalse(self.runtime.recorder.busy)

    async def test_invalid_resume_or_external_owner_cannot_mutate_composition_or_selection(self):
        for resume, external in (("bad", False), (self.resume, True)):
            if external:
                self.runtime.physics.provider.mode = "external"
            with patch.dict("sys.modules", {"observatory.recording_sequence": self.sequence_module, "observatory.capture_contract": self.capture_module}):
                with self.assertRaises((ValueError, RuntimeError)):
                    start_replay(self.runtime, self.source["manifest"], resume)
            self.runtime.encounter._compose.assert_not_called()
            self.assertEqual(self.runtime.encounter.packet, {"old": True})
            self.assertEqual(self.runtime.mission, {"old": True})

    async def test_pre_handoff_composition_failure_restores_inspector_selection(self):
        self.runtime.encounter._compose.side_effect = ValueError("compose rejected")
        with patch.dict("sys.modules", {"observatory.recording_sequence": self.sequence_module, "observatory.capture_contract": self.capture_module}):
            start_replay(self.runtime, self.source["manifest"], self.resume)
            with self.assertRaisesRegex(ValueError, "compose rejected"):
                await self.runtime.recording.future
        self.runtime.encounter._restore_composition.assert_called_once_with("backup")
        self.assertEqual(self.runtime.encounter.packet, {"old": True})
        self.assertEqual(self.runtime.mission, {"old": True})
        self.assertEqual(self.runtime.physics.provider.mode, "builtin")
