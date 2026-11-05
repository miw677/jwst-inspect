"""Rerender verified recorded composite states without advancing either physical solver."""

import asyncio
import copy
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np

from .common import atomic_json, sha256, utc
from .sequence_grid import frame_indices


def checked_json(path, expected=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"recorded artifact changed: {path}")
    return json.loads(raw), digest


class RecordedComposite:
    def __init__(self, manifest, resolve=None):
        resolve = resolve or (lambda path: Path(path).resolve())
        self.manifest_path = resolve(manifest)
        self.record, self.manifest_sha256 = checked_json(self.manifest_path)
        record = self.record
        if record.get("schema") != "observatory-scientific-sequence-v1" or record.get("sampling") != "encounter":
            raise ValueError("recorded composite requires an encounter scientific sequence")
        if record.get("status") not in ("stopped", "completed", "failed", "cancelled") or not record.get("frames"):
            raise ValueError("settle the source sequence before replaying its retained frames")
        try:
            frame_indices(record)
        except ValueError as exc:
            raise ValueError(f"recorded frame indices are missing or duplicated: {exc}") from exc
        self.frames = []
        for frame in record["frames"]:
            capture, _ = checked_json(resolve(frame["manifest"]), frame["manifest_sha256"])
            state_path = resolve(frame["state"])
            entries = [entry for entry in capture["files"] if resolve(entry["path"]) == state_path]
            if len(entries) != 1:
                raise ValueError("recorded frame must hash exactly one state document")
            state, state_digest = checked_json(state_path, entries[0]["sha256"])
            self.validate_pair(record, frame, state)
            self.frames.append({"frame": copy.deepcopy(frame), "metadata": state, "state_sha256": state_digest})
        self.by_epoch = {item["frame"]["et"]: item for item in self.frames}
        if len(self.by_epoch) != len(self.frames):
            raise ValueError("recorded epochs must be unique")
        self.selection = copy.deepcopy(self.frames[0]["metadata"]["state"]["encounter"]["selection_record"])
        self.target = self.selection["target"]

    @staticmethod
    def validate_pair(record, frame, metadata):
        world = metadata["physical_packet"]
        inspector = metadata["truth"]["inspector_packet"]
        epoch = frame["et"]
        if not np.isfinite(epoch) or epoch != record["initial_et"] + frame["index"] * record["step_tdb_seconds"]:
            raise ValueError("recorded frame epoch differs from its declared physical cadence")
        if not epoch == metadata["snapshot"]["et"] == world["epoch"]["tdb_et_s"] == inspector["et"] == inspector["tdb_et_s"]:
            raise ValueError("recorded world and inspector epochs differ")
        if metadata["truth"]["world_packet"] != world or metadata["camera"]["inspector_packet"] != inspector:
            raise ValueError("recorded truth and camera packets disagree")
        if not record["branch"] == world["branch"] == metadata["snapshot"]["branch"] == inspector["environment_branch"]:
            raise ValueError("recorded world and inspector branches differ")
        if any(inspector.get(key) != value for key, value in record["encounter_identity"].items()):
            raise ValueError("recorded inspector identity changed within the source sequence")
        if metadata["sequence"]["id"] != record["id"] or metadata["sequence"]["index"] != frame["index"]:
            raise ValueError("recorded capture belongs to another frame")
        if metadata["camera"]["path"] != record["camera_path"]:
            raise ValueError("recorded mounted camera changed")

    def covers(self, epoch):
        return epoch in self.by_epoch

    def handover_target(self, epoch):
        return None

    def handover(self, epoch, target_state, target=None):
        raise RuntimeError("recorded capture replay has no transfer handover; restore the retained physical checkpoint explicitly")

    def packet(self, epoch, sun, branch):
        if not self.covers(epoch) or branch != self.record["branch"]:
            raise ValueError("recorded composite has no exact packet at this epoch and branch")
        return copy.deepcopy(self.by_epoch[epoch]["metadata"]["truth"]["inspector_packet"])

    def replay_packet(self, index, provider, sequence):
        item = self.frames[index]
        packet = copy.deepcopy(item["metadata"]["physical_packet"])
        original_provider = copy.deepcopy(packet["provider"])
        packet.update(provider=copy.deepcopy(provider), sequence=sequence, state_kind="recorded")
        packet["provenance"] = {
            **packet["provenance"],
            "recorded_composite": {
                "sequence_id": self.record["id"],
                "sequence_manifest_sha256": self.manifest_sha256,
                "frame_index": index,
                "capture_manifest_sha256": item["frame"]["manifest_sha256"],
                "state_sha256": item["state_sha256"],
                "original_provider": original_provider,
                "integration": "none; exact retained physical packets",
            },
        }
        return packet


def apply_recorded_pair(runtime, archive, index, *, world_already_published=False):
    """Commit paired inspector and world truth synchronously before rendering the accepted state."""
    provider = runtime.physics.provider
    world = archive.replay_packet(index, provider.lease.identity(), provider.sequence + 1)
    inspector = archive.packet(world["epoch"]["tdb_et_s"], None, world["branch"])
    runtime.validate_native_packet(world)
    if not world_already_published:
        provider.publish_external(world)
    elif provider.export_packet()["bodies"] != world["bodies"] or provider.snapshot()["et"] != inspector["et"]:
        raise ValueError("initial replay provider differs from the paired inspector")
    encounter = runtime.encounter
    encounter.previous_packet = encounter.packet
    encounter.packet = inspector
    encounter.staged_packet = None
    return runtime.apply_owner_snapshot()


def transitioned_checkpoint(checkpoint_path, equivalence_receipt, engineering, config):
    """Create new source lineage while preserving every accepted physical and controller value."""
    from .encounter import Encounter
    from .encounter_service import digest, plain

    record, checkpoint_digest = checked_json(checkpoint_path)
    if record.get("schema") != "observatory-encounter-checkpoint-v1":
        raise ValueError("source transition requires an encounter checkpoint")
    retained, _ = checked_json(record["receipt"], record["receipt_sha256"])
    old = record["core"]
    if digest(old) != retained["checkpoint_core_sha256"] or old["identity"] != retained["source"]:
        raise ValueError("source transition checkpoint differs from its retained receipt")
    proof, proof_digest = checked_json(equivalence_receipt)
    if proof.get("schema") != "observatory-encounter-source-equivalence-v1" or proof.get("status") != "passed":
        raise ValueError("source transition requires a passed source equivalence receipt")
    current = Encounter(engineering, config, old["environment"])
    if (
        proof.get("old_implementation_sha256") != old["identity"]["implementation_sha256"]
        or proof.get("new_implementation_sha256") != current.identity["implementation_sha256"]
    ):
        raise ValueError("source equivalence receipt does not bind both implementations")
    comparison, _ = checked_json(proof["comparison"]["path"], proof["comparison"]["sha256"])
    validate_equivalence_comparison(comparison, proof)
    if old["engineering"] != engineering or current.config != old["config"]:
        raise ValueError("source transition cannot change engineering or controller configuration")
    for key in ("mass_model_sha256", "engineering_sha256", "harmonics_implementation_sha256"):
        if old["identity"].get(key) != current.identity.get(key):
            raise ValueError(f"source transition changes an unvalidated physical dependency: {key}")
    lineage = {
        "schema": "observatory-encounter-source-transition-v1",
        "parent_checkpoint_sha256": checkpoint_digest,
        "parent_receipt_sha256": record["receipt_sha256"],
        "parent_identity": copy.deepcopy(old["identity"]),
        "parent_branch": old["branch"],
        "equivalence_receipt_sha256": proof_digest,
        "equivalence": proof,
        "epoch_tdb_s": old["et"],
        "step_id": old["step_id"],
        "policy": "zero integration steps; physical and controller state preserved; new source and branch",
    }
    next_config = {**copy.deepcopy(config), "source_transition": lineage}
    current = Encounter(engineering, next_config, old["environment"])
    from .encounter import OPTIONAL_STATE

    expected = set(current.__dict__) - {"earth_model", "interval_records"}
    # a parent written before a later optional field keeps that field's constructed value
    if set(old) - expected or expected - set(old) - set(OPTIONAL_STATE):
        raise ValueError("source transition checkpoint fields differ from the maintained schema")
    arrays = {key for key, value in current.__dict__.items() if isinstance(value, np.ndarray)}
    for key, value in old.items():
        if key not in ("identity", "branch", "config"):
            setattr(current, key, np.asarray(value, float) if key in arrays else copy.deepcopy(value))
    current.pending = [(float(epoch), np.asarray(duty, float)) for epoch, duty in current.pending]
    physical = lambda state: {key: value for key, value in state.items() if key not in ("source", "branch")}
    if physical(current.state()) != physical(retained["state"]):
        raise ValueError("source transition would change the accepted physical packet")
    return plain({key: value for key, value in current.__dict__.items() if key not in ("interval_records", "earth_model")})


def validate_checkpoint_world(core, snapshot, indices, target, rebuilt_environment):
    """Require the exact retained world at the checkpoint boundary before continuing dynamics."""
    environment = core["environment"]
    if core["et"] != snapshot["et"] or environment["branch"] != snapshot["branch"] or environment["target"]["name"] != target:
        raise ValueError("checkpoint world epoch, branch or target differs")
    index = indices[target]
    if not snapshot["active"][index] or not np.array_equal(environment["target"]["state"], snapshot["states"][index]):
        raise ValueError(f"checkpoint world state differs: {target}")
    # Gravity-source centers can differ from the visible body centers in the same snapshot.
    if rebuilt_environment != environment:
        raise ValueError("checkpoint rebuilt physical environment differs")
    if not np.array_equal(environment["target"]["body_to_inertial"], snapshot["orientations"][target]):
        raise ValueError("checkpoint target attitude differs")
    if environment.get("earth_harmonics") and not np.array_equal(environment["earth_harmonics"]["body_to_inertial"], snapshot["orientations"]["Earth"]):
        raise ValueError("checkpoint Earth gravity orientation differs")
    return copy.deepcopy(environment["provenance"])


def checkpoint_record(path, expected=None, resolve=None):
    resolve = resolve or (lambda value: Path(value).resolve())
    record, digest = checked_json(resolve(path), expected)
    receipt, _ = checked_json(resolve(record["receipt"]), record["receipt_sha256"])
    core_digest = hashlib.sha256(json.dumps(record["core"], sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (
        record.get("schema") != "observatory-encounter-checkpoint-v1"
        or core_digest != receipt["checkpoint_core_sha256"]
        or record["core"]["identity"] != receipt["source"]
    ):
        raise ValueError("checkpoint core differs from its retained receipt")
    return record, receipt, digest


def validate_composed_sequence(record, resolve=None):
    """Validate a rerendered prefix, the exact zero-step source transition after it, and one or more contiguous continuation segments on the new source."""
    resolve = resolve or (lambda value: Path(value).resolve())
    segments = record.get("segments", [])
    if record.get("composition") != "observatory-sequence-source-transition-v1" or len(segments) < 2 or record.get("encounter_identity") is not None:
        raise ValueError("composed survey requires a prefix, a transitioned continuation and no fictitious common identity")
    archives = []
    files = set()
    offset = 0
    for position, segment in enumerate(segments):
        path = resolve(segment["manifest"])
        checked_json(path, segment["manifest_sha256"])
        archive = RecordedComposite(segment["manifest"], resolve=resolve)
        skipped = segment.get("skipped_seam_frames", 0)
        if (
            archive.record.get("segments")
            or segment["first_index"] != offset
            or segment["frames"] != len(archive.frames) - skipped
            or segment["encounter_identity"] != archive.record["encounter_identity"]
        ):
            raise ValueError("composed segment inventory or identity differs")
        if skipped:
            # a continuation that started on the previous segment's last epoch re-sampled the same held physical state; the earlier capture is kept and the repeat is named
            if position < 2 or skipped != 1:
                raise ValueError("a seam duplicate is admitted only for one frame between two continuations on the same source")
            previous = archives[-1]
            duplicate = archive.frames[0]["metadata"]
            kept = previous.frames[-1]["metadata"]
            if (
                archive.frames[0]["frame"]["et"] != previous.frames[-1]["frame"]["et"]
                or duplicate["truth"]["inspector_packet"] != kept["truth"]["inspector_packet"]
                or duplicate["physical_packet"]["bodies"] != kept["physical_packet"]["bodies"]
            ):
                raise ValueError("seam duplicate is not the same retained physical state as the frame it repeats")
        if position >= 2 and archive.record["encounter_identity"] != archives[1].record["encounter_identity"]:
            raise ValueError("continuation segments must share the transitioned encounter identity")
        for item in archive.frames[skipped:]:
            local = item["frame"]
            frame = record["frames"][offset + local["index"] - skipped]
            expected = {**local, "index": offset + local["index"] - skipped, "source_sequence": archive.record["id"], "source_index": local["index"]}
            if frame != expected:
                raise ValueError("composed frame differs from its original capture custody")
        for key in ("branch", "step_tdb_seconds", "camera_path", "capture_configuration"):
            if archive.record[key] != record[key]:
                raise ValueError(f"composed segment changed {key}")
        files.add(path)
        archives.append(archive)
        offset += len(archive.frames) - skipped
    # count is the prefix's original request; a survey that needed more samples than requested runs to encounter completion, which is validated below
    if offset != len(record["frames"]) or record["initial_et"] != archives[0].record["initial_et"] or record["count"] != archives[0].record["count"]:
        raise ValueError("composed survey frame inventory differs")
    for index, frame in enumerate(record["frames"]):
        if frame["index"] != index or frame["et"] != record["initial_et"] + index * record["step_tdb_seconds"]:
            raise ValueError("composed survey skipped or duplicated a cadence epoch")
    transition = record["source_transition"]
    old, old_receipt, old_digest = checkpoint_record(transition["parent_checkpoint"]["path"], transition["parent_checkpoint"]["sha256"], resolve)
    new, new_receipt, _ = checkpoint_record(transition["checkpoint"]["path"], transition["checkpoint"]["sha256"], resolve)
    if new_receipt.get("initialization") is not True or new_receipt.get("physics_steps") != []:
        raise ValueError("source transition checkpoint is not a zero-step initialization")
    physical = lambda value: {key: item for key, item in value.items() if key not in ("source", "branch")}
    if physical(old_receipt["state"]) != physical(new_receipt["state"]):
        raise ValueError("source transition changed its accepted physical packet")
    lineage = new["core"]["config"].get("source_transition", {})
    if (
        lineage.get("parent_checkpoint_sha256") != old_digest
        or lineage.get("parent_receipt_sha256") != old["receipt_sha256"]
        or lineage.get("parent_identity") != old["core"]["identity"]
        or lineage.get("parent_branch") != old["core"]["branch"]
    ):
        raise ValueError("composed source transition does not identify its exact parent")
    for key in set(old["core"]) | set(new["core"]):
        if key not in ("identity", "branch", "config") and old["core"].get(key) != new["core"].get(key):
            raise ValueError(f"source transition changed accepted checkpoint state: {key}")
    stripped = {key: value for key, value in new["core"]["config"].items() if key != "source_transition"}
    if stripped != old["core"]["config"] or lineage.get("epoch_tdb_s") != old["core"]["et"] or lineage.get("step_id") != old["core"]["step_id"]:
        raise ValueError("source transition changed configuration or its recorded boundary")
    for archive, receipt in zip(archives[:2], (old_receipt, new_receipt), strict=True):
        if any(receipt["state"].get(key) != value for key, value in archive.record["encounter_identity"].items()):
            raise ValueError("composed segment identity differs from its transition checkpoint")
    boundary = old["core"]["et"]
    if not archives[0].frames[-1]["frame"]["et"] <= boundary < archives[1].frames[0]["frame"]["et"]:
        raise ValueError("source transition boundary is outside the adjacent capture epochs")
    proof, proof_digest = checked_json(resolve(transition["equivalence"]["path"]), transition["equivalence"]["sha256"])
    if (
        proof_digest != lineage.get("equivalence_receipt_sha256")
        or proof != lineage.get("equivalence")
        or proof.get("status") != "passed"
        or proof.get("schema") != "observatory-encounter-source-equivalence-v1"
    ):
        raise ValueError("composed source transition equivalence custody differs")
    if (
        proof.get("old_implementation_sha256") != old["core"]["identity"]["implementation_sha256"]
        or proof.get("new_implementation_sha256") != new["core"]["identity"]["implementation_sha256"]
    ):
        raise ValueError("composed source equivalence names another implementation")
    comparison, _ = checked_json(resolve(proof["comparison"]["path"]), proof["comparison"]["sha256"])
    files.update(validate_equivalence_comparison(comparison, proof, resolve=resolve))
    files.update(resolve(item["path"]) for item in transition.values())
    files.update((resolve(old["receipt"]), resolve(new["receipt"]), resolve(proof["comparison"]["path"])))
    tail = archives[-1].record
    completion = copy.deepcopy(tail.get("completion", {}))
    terminal = completion.get("packet", {})
    if (
        tail["status"] != "completed"
        or completion.get("reason") != "encounter_complete"
        or completion.get("frames") != len(tail["frames"])
        or terminal.get("status") != "complete"
        or terminal.get("phase") != "retreat"
        or terminal.get("reason")
        or terminal.get("et", float("-inf")) < tail["frames"][-1]["et"]
    ):
        raise ValueError("composed survey lacks terminal encounter completion")
    if any(terminal.get(key) != value for key, value in tail["encounter_identity"].items()):
        raise ValueError("composed completion belongs to another encounter")
    completion["frames"] = len(record["frames"])
    if record.get("completion") != completion or record.get("status") != "completed":
        raise ValueError("composed terminal completion differs from its actual source")
    return {"files": files, "terminal_identity": tail["encounter_identity"]}


def validate_equivalence_comparison(comparison, proof, resolve=None):
    resolve = resolve or (lambda value: Path(value).resolve())
    identity = comparison.get("identity", {})
    if identity.get("baseline_sha256") != proof.get("old_implementation_sha256") or identity.get("candidate_sha256") != proof.get("new_implementation_sha256"):
        raise ValueError("source equivalence comparison identifies different implementations")
    if identity.get("checkpoint_sha256") != proof["checkpoint"]["sha256"] or identity.get("checkpoint_path") != proof["checkpoint"]["path"]:
        raise ValueError("source equivalence comparison identifies another initial checkpoint")
    groups = comparison.get("records", [])
    if (
        len(groups) != 2
        or {row.get("kind") for row in groups} != {"baseline", "candidate"}
        or any(not row.get("intervals") or not all(item.get("exact_match") is True for item in row["intervals"]) for row in groups)
    ):
        raise ValueError("source equivalence comparison lacks exact retained interval matches")
    by_kind = {row["kind"]: row["intervals"] for row in groups}
    keys = ("et", "physics_steps", "retained_receipt", "retained_sha256")
    signatures = {kind: [[row.get(key) for key in keys] for row in rows] for kind, rows in by_kind.items()}
    if signatures["baseline"] != signatures["candidate"]:
        raise ValueError("source equivalence baseline and candidate intervals differ")
    initial, _, _ = checkpoint_record(proof["checkpoint"]["path"], proof["checkpoint"]["sha256"], resolve)
    if initial["core"]["identity"]["implementation_sha256"] != proof["old_implementation_sha256"]:
        raise ValueError("source equivalence initial checkpoint belongs to another implementation")
    files = {resolve(proof["checkpoint"]["path"]), resolve(initial["receipt"])}
    previous = initial["core"]["et"]
    for row in by_kind["baseline"]:
        path = resolve(row["retained_receipt"])
        retained, _ = checked_json(path, row["retained_sha256"])
        if (
            row["et"] <= previous
            or retained["state"]["et"] != row["et"]
            or row["physics_steps"] <= 0
            or len(retained["physics_steps"]) != row["physics_steps"]
            or retained["source"]["implementation_sha256"] != proof["old_implementation_sha256"]
        ):
            raise ValueError("source equivalence interval differs from its physical evidence")
        files.add(path)
        previous = row["et"]
    if identity.get("baseline_path"):
        path = resolve(identity["baseline_path"])
        if sha256(path) != proof["old_implementation_sha256"]:
            raise ValueError("source equivalence baseline implementation changed")
        files.add(path)
    return files


def compose_sequences(prefix, tail, parent_checkpoint, checkpoint, equivalence, output, *, backend="cuda"):
    """Combine verified rerender and continuation custody and recompute full-survey coverage; tail is one manifest or the ordered continuations."""
    from .coverage import sequence_coverage

    tails = [tail] if isinstance(tail, str | Path) else list(tail)
    first = RecordedComposite(prefix)
    continuations = [RecordedComposite(item) for item in tails]
    last = continuations[-1]
    directory = Path(output).resolve()
    if directory.exists():
        raise FileExistsError(f"composed survey output already exists: {directory}")
    identifier = uuid.uuid4().hex
    record = {
        key: copy.deepcopy(first.record[key])
        for key in ("schema", "branch", "initial_et", "count", "step_tdb_seconds", "sampling", "camera_path", "capture_configuration", "exposure_model")
    }
    record.update(
        id=identifier,
        manifest=str(directory / "manifest.json"),
        status="completed",
        created_utc=utc(),
        composition="observatory-sequence-source-transition-v1",
        segments=[],
        frames=[],
        source_sha256=last.record["source_sha256"],
    )
    ordered = [first, *continuations]
    for position, archive in enumerate(ordered):
        offset = len(record["frames"])
        skipped = 0
        if position >= 2 and archive.frames[0]["frame"]["et"] == ordered[position - 1].frames[-1]["frame"]["et"]:
            skipped = 1
        segment = {
            "manifest": str(archive.manifest_path),
            "manifest_sha256": archive.manifest_sha256,
            "first_index": offset,
            "frames": len(archive.frames) - skipped,
            "encounter_identity": copy.deepcopy(archive.record["encounter_identity"]),
        }
        if skipped:
            segment["skipped_seam_frames"] = skipped
        record["segments"].append(segment)
        record["frames"].extend(
            {
                **copy.deepcopy(item["frame"]),
                "index": offset + item["frame"]["index"] - skipped,
                "source_sequence": archive.record["id"],
                "source_index": item["frame"]["index"],
            }
            for item in archive.frames[skipped:]
        )
    record["source_transition"] = {
        key: {"path": str(Path(path).resolve()), "sha256": sha256(path)}
        for key, path in (("parent_checkpoint", parent_checkpoint), ("checkpoint", checkpoint), ("equivalence", equivalence))
    }
    record["completion"] = {**copy.deepcopy(last.record.get("completion", {})), "frames": len(record["frames"])}
    validate_composed_sequence(record)
    coverage_inputs = [checked_json(archive.manifest_path.parent / "coverage_manifest.json")[0] for archive in ordered]
    for key in ("target", "components", "minimum_pixels"):
        if any(inputs[key] != coverage_inputs[0][key] for inputs in coverage_inputs[1:]):
            raise ValueError(f"composed survey coverage inventories differ: {key}")
    directory.mkdir(parents=True, exist_ok=False)
    first_state = first.frames[0]["metadata"]
    body_labels = [*first_state["physical_packet"]["bodies"], first_state["truth"]["inspector_packet"]["name"]]
    coverage = sequence_coverage(
        record, coverage_inputs[0]["target"], body_labels, coverage_inputs[0]["components"], coverage_inputs[0]["minimum_pixels"], backend=backend
    )
    record["coverage"] = {"target": coverage_inputs[0]["target"], "manifest": coverage["manifest"]}
    atomic_json(record["manifest"], record)
    print(
        f"Composed survey complete manifest={record['manifest']} frames={len(record['frames'])} segments={len(record['segments'])} integration_steps=0",
        flush=True,
    )
    return record


def exterior_substitution(runtime, selection, asset):
    """Admit a different verified adapter for rerendering when its physical engineering equals the recorded one."""
    from .encounter_runtime import physical_engineering

    recorded_asset = Path(selection["manifest"]["path"])
    asset = Path(asset).resolve()
    document = runtime.encounter._verified_asset(asset)
    recorded = json.loads(recorded_asset.parent.joinpath(json.loads(recorded_asset.read_text())["engineering"]).read_text())
    substitute = json.loads(asset.parent.joinpath(document["engineering"]).read_text())
    if physical_engineering(recorded) != physical_engineering(substitute):
        raise ValueError("exterior substitution requires an engineering record physically identical to the recorded one")
    return document, {
        "schema": "observatory-exterior-substitution-v1",
        "recorded_manifest": {"path": str(recorded_asset), "sha256": selection["manifest"]["sha256"]},
        "manifest": {"path": str(asset), "sha256": sha256(asset)},
        "engineering_sha256": {
            "recorded": sha256(recorded_asset.parent / json.loads(recorded_asset.read_text())["engineering"]),
            "substitute": sha256(asset.parent / document["engineering"]),
        },
        "non_physical_keys": sorted(key for key in set(substitute) | set(recorded) if substitute.get(key) != recorded.get(key)),
        "geometry_provenance": copy.deepcopy(substitute.get("geometry_provenance")),
        "policy": "retained physical packets and camera contract unchanged; only the rendered exterior differs",
    }


def start_replay(runtime, manifest, resume=None, asset=None):
    """Start a resumable native rerender with a recorded world owner and the persistent recorder."""
    from .capture_contract import camera_sample, configuration, require_same
    from .recording_sequence import RecordingSequence, verify_frames

    r = runtime
    r.check_provider_transition()
    if r.encounter.solver_owned or r.encounter.busy or r.recording.active or r.recorder.busy:
        raise RuntimeError("stop and retain the local encounter before recorded composite replay")
    archive = RecordedComposite(manifest)
    provider = r.physics.provider
    if provider.mode != "builtin" and not (provider.mode == "external" and provider.lease.provider_id == "observatory.recorded_composite"):
        raise RuntimeError("replay cannot replace an unrelated external provider")
    selection = archive.selection
    r.encounter._validated_selection(selection)
    substitution = None
    if asset is not None and Path(asset).resolve() != Path(selection["manifest"]["path"]).resolve():
        document, substitution = exterior_substitution(r, selection, asset)
        asset = Path(asset).resolve()
        selection = copy.deepcopy(selection)
        selection["manifest"] = copy.deepcopy(substitution["manifest"])
        selection["engineering"] = {"path": str(asset.parent / document["engineering"]), "sha256": substitution["engineering_sha256"]["substitute"]}
        selection["exterior_substitution"] = substitution
    else:
        asset = Path(selection["manifest"]["path"])
        document = r.encounter._verified_asset(asset)

    class ReplaySequence(RecordingSequence):
        async def replay(self):
            record = self.record
            token = r.acquire_transport_hold("recorded_composite_replay", "render exact retained paired physical packets without integration")
            r.recorder.busy = True
            saved_composition = None
            saved_encounter = dict(r.encounter.__dict__)
            saved_mission = r.mission
            paired = False
            previous_owner = (provider.mode, provider.lease.identity(), provider.sequence)
            try:
                if resume is not None:
                    await asyncio.get_running_loop().run_in_executor(r.recorder.pool, verify_frames, record)
                begin = len(record["frames"])
                index = min(begin, len(archive.frames) - 1)
                saved_composition = r.encounter._composition_backup()
                r.encounter.receipt = r.encounter._compose(asset, document)
                r.encounter.config = copy.deepcopy(selection["resolved_configuration"])
                r.encounter.target = archive.target
                r.encounter.geometry = copy.deepcopy(r.telescope_geometry(archive.target))
                r.encounter.archive = archive
                r.encounter.selection_record = copy.deepcopy(selection)
                r.encounter.mission = {"owner": "recorded_composite", "source_sequence": archive.record["id"], "integration": "none"}
                r.mission = None
                if r.physics.provider.mode == "builtin":
                    offer = r.physics.provider.offer_external(("observatory.recorded_composite", sha256(__file__), r.session))
                    world = archive.replay_packet(index, offer["provider"], 0)
                    r.validate_native_packet(world)
                    await r.physics.provider.handoff(offer, world, kind="packet_only")
                    apply_recorded_pair(r, archive, index, world_already_published=True)
                elif r.physics.provider.mode == "external" and r.physics.provider.lease.provider_id == "observatory.recorded_composite":
                    apply_recorded_pair(r, archive, index)
                else:
                    raise RuntimeError("replay cannot replace an unrelated external provider")
                paired = True
                mounted = record["camera_path"]
                if substitution is not None:
                    # the rerender is captured through the substitute adapter's mounts, so its own configuration is the record's; the recorded one is retained beside it
                    actual = configuration(r, mounted)
                    if actual["mounted_camera"]["engineering"] != selection["engineering"]:
                        raise RuntimeError("substitute exterior did not compose the declared engineering provenance on the mounted camera")
                    if record["frames"]:
                        require_same(record["capture_configuration"], actual)
                    else:
                        record["recorded_capture_configuration"] = copy.deepcopy(archive.record["capture_configuration"])
                        record["capture_configuration"] = actual
                self.checkpoint("recording")
                for index in range(begin, len(archive.frames)):
                    if self.stop_requested:
                        break
                    if index != begin:
                        apply_recorded_pair(r, archive, index)
                    item = archive.frames[index]
                    expected = item["metadata"]["capture_configuration"]
                    if substitution is not None:
                        expected = copy.deepcopy(expected)
                        expected["mounted_camera"]["engineering"] = copy.deepcopy(selection["engineering"])
                    require_same(expected, configuration(r, mounted))
                    if not await self.settle():
                        break
                    sample = camera_sample(r, mounted)
                    for key in (
                        "eye_eclipj2000_m",
                        "camera_to_eclipj2000",
                        "velocity_eclipj2000_m_s",
                        "intrinsics_pixels",
                        "resolution",
                        "mount",
                        "reference_instrument",
                    ):
                        if sample[key] != item["metadata"]["camera"][key]:
                            raise ValueError(f"recorded camera replay differs: {key}")
                    source = {
                        "sequence_id": archive.record["id"],
                        "sequence_manifest_sha256": archive.manifest_sha256,
                        "frame_index": index,
                        "capture_manifest_sha256": item["frame"]["manifest_sha256"],
                        "state_sha256": item["state_sha256"],
                        "world_packet": item["metadata"]["physical_packet"],
                        "inspector_packet": item["metadata"]["truth"]["inspector_packet"],
                    }
                    capture = await r.recorder.capture(
                        keep_attached=True,
                        camera_path=mounted,
                        sequence={"id": record["id"], "index": index, "requested_et": item["frame"]["et"], "sampling": "encounter", "recorded_source": source},
                    )
                    state_path = Path(capture["directory"]) / "state.json"
                    metadata = json.loads(state_path.read_text())
                    if (
                        metadata["truth"]["inspector_packet"] != source["inspector_packet"]
                        or metadata["physical_packet"]["bodies"] != source["world_packet"]["bodies"]
                    ):
                        raise RuntimeError("rerender changed retained physical truth")
                    record["frames"].append(
                        {
                            "index": index,
                            "et": item["frame"]["et"],
                            "manifest": capture["manifest"],
                            "manifest_sha256": sha256(capture["manifest"]),
                            "state": str(state_path),
                            "source_state_sha256": item["state_sha256"],
                            "writer_identity": id(r.recorder.writer),
                            "render_product": r.recorder.product,
                        }
                    )
                    self.checkpoint("recording")
                    r.activity.progress(
                        self.future,
                        phase="rerendering recorded composite",
                        completed_frames=len(record["frames"]),
                        requested_frames=record["count"],
                        source_frames=len(archive.frames),
                        integration_steps=0,
                    )
                if record["frames"]:
                    record["coverage"] = await self.coverage(record)
                complete = len(record["frames"]) == len(archive.frames) and archive.record["status"] == "completed"
                if complete and archive.record.get("completion"):
                    record["completion"] = copy.deepcopy(archive.record["completion"])
                self.checkpoint("completed" if complete else "stopped")
                return {"sequence": self.state(), "integration_steps": 0, "cache_hit": begin == len(archive.frames)}
            except BaseException as exc:
                if not paired and (provider.mode, provider.lease.identity(), provider.sequence) == previous_owner:
                    if saved_composition is not None:
                        r.encounter._restore_composition(saved_composition)
                    r.encounter.__dict__.clear()
                    r.encounter.__dict__.update(saved_encounter)
                    r.mission = saved_mission
                self.checkpoint("failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                try:
                    await r.recorder.release()
                finally:
                    r.recorder.restore_camera()
                    r.recorder.busy = False
                    r.capture_hold = None
                    r.release_transport_hold(token)

    replay = ReplaySequence(r)
    source_identity = {"id": archive.record["id"], "manifest_sha256": archive.manifest_sha256, "frames": len(archive.frames)}
    if substitution is not None:
        r.activity.emit("replay.exterior_substitution", **{k: v for k, v in substitution.items() if k != "geometry_provenance"})
    if resume is not None:
        if len(resume) != 32 or any(letter not in "0123456789abcdef" for letter in resume):
            raise ValueError("replay resume requires a retained sequence identifier")
        record, _ = checked_json(r.root / "outputs/sequences" / resume / "manifest.json")
        if record.get("recorded_source") != source_identity or record["source_sha256"] != r.identity()["source_sha256"]:
            raise ValueError("replay resume source or capture implementation changed")
        if (record.get("exterior_substitution") or {}).get("manifest") != (substitution or {}).get("manifest"):
            raise ValueError("replay resume exterior differs from the retained replay")
        if len(record["frames"]) > len(archive.frames) or [frame["index"] for frame in record["frames"]] != list(range(len(record["frames"]))):
            raise ValueError("replay resume frame inventory is invalid")
        for frame in record["frames"]:
            source = archive.frames[frame["index"]]
            if frame.get("source_state_sha256") != source["state_sha256"] or frame["et"] != source["frame"]["et"]:
                raise ValueError("replay resume frame differs from retained source")
    else:
        identifier = uuid.uuid4().hex
        record = {
            key: copy.deepcopy(archive.record[key])
            for key in (
                "schema",
                "branch",
                "initial_et",
                "count",
                "step_tdb_seconds",
                "sampling",
                "camera_path",
                "encounter_identity",
                "capture_configuration",
                "exposure_model",
            )
        }
        record.update(
            id=identifier,
            manifest=str(r.root / "outputs/sequences" / identifier / "manifest.json"),
            session=r.session,
            source_sha256=r.identity()["source_sha256"],
            created_utc=utc(),
            mode="external",
            frames=[],
            status="preparing",
            recorded_source=source_identity,
            exterior_substitution=substitution,
            state_delivery="exact recorded composite replay",
            resume_scope="verified source frame hashes and capture source; no physical integration or interpolation",
        )
    replay.record = record
    coroutine = replay.replay()
    previous = r.recording
    r.recording = replay
    try:
        replay.future = r.track_task(coroutine, "recorded_composite_replay")
    except BaseException:
        coroutine.close()
        r.recording = previous
        raise
    return {
        "sequence": record["id"],
        "manifest": record["manifest"],
        "retained_frames": len(archive.frames),
        "requested_frames": record["count"],
        "integration_steps": 0,
    }
