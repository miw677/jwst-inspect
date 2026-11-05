"""Compose one accepted inspector packet with the authoritative native world."""

import asyncio
import copy
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .common import PendingAction, atomic_json, knob, sha256
from .provider_runtime import serializable


def adapter_file_digest(directory, name):
    """The digest of one adapter file named relative to its manifest; the name may not climb out of the adapter folder, while a link a current-publication hydration placed there into the read-only publication is followed, so the bytes decide."""
    directory = Path(os.path.normpath(directory))
    path = Path(os.path.normpath(directory / name))
    if not path.is_relative_to(directory):
        return None
    return sha256(path)


# exterior provenance written by the inspector rebuild documents where the geometry came from; it is not a physical input of the solver
NON_PHYSICAL_ENGINEERING_KEYS = ("geometry_provenance",)
# except its power model: the floodlights' electrical input is a battery load the solver integrates
PHYSICAL_PROVENANCE_KEYS = ("power",)


def physical_engineering(engineering):
    """Return the engineering record without documentation keys so identical physics yields one identity."""
    physical = {key: value for key, value in engineering.items() if key not in NON_PHYSICAL_ENGINEERING_KEYS}
    provenance = engineering.get("geometry_provenance") or {}
    kept = {key: provenance[key] for key in PHYSICAL_PROVENANCE_KEYS if key in provenance}
    if kept:
        physical["geometry_provenance"] = kept
    return physical


def mission_archive_pointer(root, archive=None):
    """The latest pointer a mission reads and the explicit archive path, if any: a film script names no attempt path, so a bare name selects outputs/mission/veritas_mission_v1/<name>/latest.json of this attempt."""
    base = Path(root) / "outputs/mission/veritas_mission_v1"
    if archive is None:
        return base / "archive/latest.json", None
    if "/" not in str(archive):
        return base / str(archive) / "latest.json", None
    return None, archive


def environment(reference, snapshot, target, geometry, provenance):
    import spiceypy as spice

    from .ephemeris import SPICE_LOCK

    index = reference.indices[target]
    if not snapshot["active"][index]:
        raise ValueError("inspection target is inactive at the selected epoch")
    budget = snapshot.get("force_budget", {}).get("bodies", {}).get(target)
    if budget is None:
        raise ValueError("encounter requires source-resolved target force telemetry")
    sources = budget["gravity_sources"]
    bodies = []
    with SPICE_LOCK:
        for body in reference.bodies:
            name = body["name"]
            source = sources.get("gravity:" + name)
            if source is None:
                continue
            i = reference.indices[name]
            state = np.array(snapshot["states"][i], dtype=float, copy=True)
            state[:3] = source["source_center_m"]
            if snapshot["primary_model"] == "ephemeris" and body.get("gravity_id", body["spice_id"]) != body["spice_id"]:
                offset = spice.spkezr(str(body["gravity_id"]), snapshot["et"], "ECLIPJ2000", "NONE", str(body["spice_id"]))[0]
                state[3:] += np.asarray(offset[3:]) * 1e3
            bodies.append({"name": name, "state": state.tolist(), "gm_m3_s2": source["mu_m3_s2"], "radius_m": float(max(reference.radii[i]))})
    non_gravity = np.zeros(3)
    for name, component in budget["components"].items():
        if not name.startswith("gravity:"):
            non_gravity += component["acceleration_m_s2"]
    result = {
        "schema": "observatory-encounter-environment-v1",
        "et": snapshot["et"],
        "frame": "ECLIPJ2000",
        "origin": "SSB",
        "branch": snapshot["branch"],
        "target": {
            "name": target,
            "state": snapshot["states"][index],
            "body_to_inertial": snapshot["orientations"][target],
            "bounds_body_m": [geometry["minimum_m"], geometry["maximum_m"]],
            "non_gravity_acceleration_m_s2": non_gravity,
        },
        "gravitating_bodies": bodies,
        "constants": {key: reference.config["physical_constants"][key] for key in ("au_m", "solar_irradiance_w_m2", "speed_of_light_m_s")},
        "provenance": provenance,
    }
    if "earth_nonspherical_gravity" in budget["components"]:
        if "earth_harmonics" not in provenance:
            raise ValueError("target harmonics require the identical pinned inspector force model")
        result["earth_harmonics"] = {
            **provenance["earth_harmonics"],
            "earth_state": snapshot["states"][reference.indices["Earth"]],
            "body_to_inertial": snapshot["orientations"]["Earth"],
        }
    return serializable(result)


class EncounterRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.service = None
        self.packet = None
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=knob("OBS_ENCOUNTER_ENVIRONMENT_WORKERS", 1), thread_name_prefix="encounter-environment")
        self.target = None
        self.geometry = None
        self.provenance = None
        self.receipt = None
        self.directory = None
        self.previous_packet = None
        self.initialize_missing_fields()

    def initialize_missing_fields(self):
        if not hasattr(self, "actuators"):
            from .veritas_actuators import VeritasActuators

            self.actuators = VeritasActuators(self.runtime)
        for name, value in (
            ("staged_packet", None),
            ("lifecycle", None),
            ("operation_task", None),
            ("hold_token", None),
            ("closed", False),
            ("archive", None),
            ("mission", None),
            ("seed_epoch", None),
        ):
            if not hasattr(self, name):
                setattr(self, name, value)
        if not hasattr(self, "selection_error"):
            self.selection_error = ""
        if not hasattr(self, "selection_record"):
            self.selection_record = None
        if not hasattr(self, "selection"):
            self.selection = {}
            if not self.active and not self.busy:
                self._restore_selection()

    def _restore_selection(self):
        path = self.runtime.root / "outputs/encounter_selection.json"
        if not path.exists():
            self._select_current_adapter(reason="no saved selection")
            return
        try:
            record = json.loads(path.read_text())
            selection = self._validated_selection(record, require_receipt=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # a saved selection pins the bytes of one adapter and one scenario; a newer published source or a newer verified adapter supersedes it, and the
            # attempt's current adapter with the configured scenario is then the reviewed choice, so the Director's VERITAS controls stay usable
            message = f"Saved VERITAS selection superseded: {type(exc).__name__}: {exc}"
            self.runtime.activity.emit("encounter.selection_rejected", path=str(path), message=message)
            self._select_current_adapter(reason=message, superseded=str(path))
            return
        current = self._current_adapter()
        if current is not None and current != Path(selection["manifest"]).resolve():
            # a newer verified adapter prepared after the saved initialization is the vehicle the attempt now carries; the saved scenario still verifies and is kept
            message = f"Saved VERITAS selection superseded: the attempt's current adapter is {current}, the saved record names {selection['manifest']}"
            self.runtime.activity.emit("encounter.selection_rejected", path=str(path), message=message)
            self._select_current_adapter(reason=message, superseded=str(path), config=selection["config"])
            return
        self.selection = selection
        self.selection_record = record
        self.runtime.activity.emit("encounter.selection_restored", path=str(path), selection=selection, physical_state_created=False)

    def _current_adapter(self):
        """The manifest the attempt's adapter pointer names when it verifies, else None."""
        pointer = self.runtime.root / "outputs/assets/veritas/current.json"
        try:
            manifest = Path(json.loads(pointer.read_text())["manifest"]).resolve()
            self._verified_asset(manifest)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return manifest

    def _select_current_adapter(self, *, reason, superseded=None, config=None):
        """Select the attempt's current verified adapter (the pointer the data recipe writes) with the given or the configured mission scenario; without a pointer the controls stay unavailable and say why."""
        from .layout import scenario_path

        r = self.runtime
        pointer = r.root / "outputs/assets/veritas/current.json"
        if not pointer.is_file():
            self.selection_error = f"{reason}. No VERITAS adapter pointer at {pointer}; prepare the adapter (python -m observatory.data prepare veritas_adapter) or Initialize explicitly with reviewed manifest and config paths."
            r.activity.emit("encounter.selection_unavailable", message=self.selection_error)
            return
        try:
            manifest = Path(json.loads(pointer.read_text())["manifest"]).resolve()
            self._verified_asset(manifest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.selection_error = f"{reason}. The adapter pointer {pointer} does not verify: {type(exc).__name__}: {exc}. Initialize explicitly with reviewed manifest and config paths."
            r.activity.emit("encounter.selection_unavailable", message=self.selection_error)
            return
        config = config or scenario_path(knob("OBS_MISSION_ENCOUNTER_CONFIG", "encounter_jwst.json"))
        self.selection = {"manifest": str(manifest), "config": config, "source": "adapter_pointer", "superseded_record": superseded}
        self.selection_record = None
        self.selection_error = ""
        r.activity.emit(
            "encounter.selection_from_pointer", manifest=str(manifest), manifest_sha256=sha256(manifest), config=config, reason=reason, superseded=superseded
        )

    @classmethod
    def _validated_selection(cls, record, require_receipt=False):
        from .encounter import resolved_config

        if not isinstance(record, dict) or record.get("schema") != "observatory-encounter-selection-v1":
            raise ValueError("unsupported encounter selection schema")
        paths = {}
        for name in ("manifest", "configuration", "engineering"):
            item = record[name]
            path = Path(item["path"])
            if not path.is_absolute() or sha256(path) != item["sha256"]:
                raise ValueError(f"saved {name} bytes changed or path is not absolute")
            paths[name] = path.resolve()
        document = cls._verified_asset(paths["manifest"])
        if paths["engineering"] != (paths["manifest"].parent / document["engineering"]).resolve():
            raise ValueError("saved engineering is not the selected adapter engineering")
        from .veritas_asset import DERIVED_SCHEMA, ENGINEERING_SCHEMA

        engineering = json.loads(paths["engineering"].read_text())
        if not isinstance(engineering, dict) or engineering.get("schema") != DERIVED_SCHEMA:
            raise ValueError("unsupported VERITAS engineering schema")
        specification = json.loads((paths["manifest"].parent / "specification.json").read_text())
        if not isinstance(specification, dict) or specification.get("schema") != ENGINEERING_SCHEMA:
            raise ValueError("unsupported VERITAS source specification schema")
        config = json.loads(paths["configuration"].read_text())
        if not isinstance(config, dict):
            raise ValueError("unsupported encounter configuration document")
        config = resolved_config(config)
        if config != record["resolved_configuration"] or config["target"] != record["target"]:
            raise ValueError("saved resolved scenario differs from current configuration or environment overrides")
        if require_receipt:
            item = record["composition"]
            path = Path(item["path"])
            if not path.is_absolute() or sha256(path) != item["sha256"]:
                raise ValueError("saved initialization evidence changed or is unavailable")
            composition = json.loads(path.read_text())
            if (
                composition["session"] != record["session"]
                or composition["asset"]["path"] != str(paths["manifest"])
                or composition["asset"]["sha256"] != record["manifest"]["sha256"]
                or composition["state"]["et"] != record["seed_epoch_tdb_s"]
                or composition["state"]["environment_branch"] != record["environment_branch"]
            ):
                raise ValueError("saved initialization evidence does not match the selected scenario")
        return {"manifest": str(paths["manifest"]), "config": str(paths["configuration"])}

    def _save_selection(self, record, composition_path, packet):
        from .common import utc

        selection = self._validated_selection(record)
        record = {
            **record,
            "selected_at_utc": utc(),
            "session": self.runtime.session,
            "composition": {"path": str(composition_path), "sha256": sha256(composition_path)},
            "seed_epoch_tdb_s": packet["et"],
            "environment_branch": packet["environment_branch"],
        }
        atomic_json(self.runtime.root / "outputs/encounter_selection.json", record)
        self.selection = selection
        self.selection_record = record
        self.selection_error = ""
        self.seed_epoch = packet["et"]

    @property
    def active(self):
        return self.service is not None or self.lifecycle == "initializing" or self.archive is not None

    @property
    def solver_owned(self):
        """A proximity solver owns VERITAS: forward-only bounded steps, no seek, no reverse."""
        return self.service is not None or self.lifecycle == "initializing"

    @property
    def recorded(self):
        """VERITAS follows the recorded mission archive; no proximity solver owns it."""
        return self.archive is not None and self.service is None and self.lifecycle != "initializing"

    def photographed_target(self, et):
        """The body a mounted photograph at this epoch shows: the station the recorded mission holds, else the proximity encounter's target."""
        # a proximity encounter's target outlives it, so a recorded dwell elsewhere would otherwise be captioned with the last encounter's body
        return self.archive.handover_target(et) if self.recorded else self.target

    @property
    def busy(self):
        return self.future is not None or self.lifecycle is not None or self.staged_packet is not None

    @property
    def maximum_step_s(self):
        return self.config["parameters"]["maximum_environment_interval_s"]

    async def _drain(self, future):
        waiter = asyncio.wrap_future(future)
        while True:
            try:
                return await asyncio.shield(waiter)
            except asyncio.CancelledError:
                if waiter.cancelled():
                    raise

    def _release_operation(self):
        self.lifecycle = None
        if self.hold_token is not None:
            token = self.hold_token
            self.hold_token = None
            self.runtime.release_transport_hold(token)

    def _schedule(self, operation, action, details):
        coroutine = operation()
        try:
            task = self.runtime.track_task(coroutine, action)
        except BaseException:
            coroutine.close()
            self._release_operation()
            raise
        self.operation_task = task

        def completed(value):
            if value.cancelled() and self.lifecycle is not None:
                self._release_operation()

        task.add_done_callback(completed)
        return PendingAction(task, details)

    @staticmethod
    def _verified_asset(manifest):
        document = json.loads(manifest.read_text())
        if document["schema"] != "observatory-veritas-adapter-v1":
            raise ValueError("unsupported VERITAS adapter manifest")
        records = [
            (document["stage"], document["stage_sha256"]),
            (document["engineering"], document["engineering_sha256"]),
            (document["source"]["retained_path"], document["source"]["sha256"]),
            ("specification.json", document["specification_sha256"]),
        ]
        records.extend((row["path"], row["sha256"]) for row in document["textures"])
        for name, digest in records:
            if adapter_file_digest(manifest.parent, name) != digest:
                raise ValueError(f"VERITAS adapter bytes changed: {name}")
        return document

    def _compose(self, manifest, document):
        from pxr import Usd, UsdGeom

        # a new composition may carry different wings and lamps; the render rediscovers them
        self.actuators.forget()

        from .build import apply_inspector_asset

        stage = self.runtime.stage
        prim = stage.GetPrimAtPath("/World/Inspector")
        if not prim:
            from usd.schema.render_settings.rtx import apply_rtx_schemas

            return apply_inspector_asset(stage, manifest, apply_camera_schemas=apply_rtx_schemas)
        engineering_path = manifest.parent / document["engineering"]
        engineering = json.loads(engineering_path.read_text())
        if prim.GetAttribute("observatory:assetManifest").Get() != str(manifest) or prim.GetAttribute("observatory:assetManifestSha256").Get() != sha256(
            manifest
        ):
            # a different verified adapter replaces the whole composition only while no solver or archive owns the old one; initialization composes after its own
            # solver has been created and holds the accepted packet, so the initializing lifecycle itself is not an owner of the previous composition
            owned = (
                self.archive is not None
                or self.staged_packet is not None
                or (self.lifecycle not in (None, "initializing"))
                or (self.service is not None and self.lifecycle is None)
            )
            if owned:
                raise ValueError("existing inspector composition has a different source manifest; stop the encounter before selecting another adapter")
            previous = {"manifest": prim.GetAttribute("observatory:assetManifest").Get(), "sha256": prim.GetAttribute("observatory:assetManifestSha256").Get()}
            stage.RemovePrim(prim.GetPath())
            if stage.GetPrimAtPath("/World/Inspector"):
                raise ValueError("previous inspector composition could not be removed from the live stage")
            from usd.schema.render_settings.rtx import apply_rtx_schemas

            from .veritas_asset import require_geometry_integrity

            replaced = apply_inspector_asset(stage, manifest, apply_camera_schemas=apply_rtx_schemas)
            replaced["geometry_integrity"] = require_geometry_integrity(stage, replaced["prim"], manifest)
            replaced["status"] = "replaced previous inspector composition"
            replaced["replaced"] = previous
            self.runtime.activity.emit("encounter.inspector_replaced", previous=previous, manifest=str(manifest), sha256=sha256(manifest))
            return replaced
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if (
            len(ops) != 2
            or [op.GetOpType() for op in ops] != [UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeOrient]
            or any(op.GetPrecision() != UsdGeom.XformOp.PrecisionDouble for op in ops)
        ):
            raise ValueError("existing inspector pose must use double translation and orientation")
        from .veritas_asset import payload_camera_names

        # a reused composition names the same sensors its first composition mounted, the v3 telephotos included
        names = [mount["name"] for mount in engineering["camera"]["mounts"]] + payload_camera_names(engineering)
        cameras = ["/World/Inspector/Sensors/" + name for name in names]
        if any(not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera) for path in cameras):
            raise ValueError("existing inspector camera contract is incomplete")
        from .veritas_asset import thermal_sensor_names

        thermal_sensors = ["/World/Inspector/Sensors/" + name for name in thermal_sensor_names(engineering)]
        if any(stage.GetPrimAtPath(path).GetAttribute("observatory:sensorBand").Get() != "lwir" for path in thermal_sensors):
            raise ValueError("existing inspector thermal sensor contract is incomplete")
        asset = stage.GetPrimAtPath("/World/Inspector/MetersToStage")
        references = asset.GetMetadata("references")
        items = references.GetAddedOrExplicitItems() if references is not None else []
        if asset.GetAttribute("observatory:compositionRepresentation").Get() == "flattened-face-varying-v1":
            provenance = asset.GetAttribute("observatory:sourceAdapter").Get()
            if not provenance or provenance.path != str(manifest.parent / document["stage"]):
                raise ValueError("flattened inspector provenance differs from the verified adapter")
            for child in Usd.PrimRange(asset):
                if child.HasAuthoredReferences() or child.HasAuthoredPayloads():
                    raise ValueError("flattened inspector must not retain composition arcs")
                if child.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(child)
                    if mesh.GetNormalsInterpolation() != "faceVarying" or len(mesh.GetNormalsAttr().Get()) != len(mesh.GetFaceVertexIndicesAttr().Get()):
                        raise ValueError("flattened inspector normal representation changed")
        elif len(items) != 1 or items[0].assetPath != str(manifest.parent / document["stage"]) or str(items[0].primPath) != document["default_prim"]:
            raise ValueError("existing inspector reference differs from the verified adapter")
        scale = UsdGeom.Xformable(asset).GetOrderedXformOps()
        units = UsdGeom.GetStageMetersPerUnit(stage)
        if len(scale) != 1 or scale[0].GetOpType() != UsdGeom.XformOp.TypeScale or not np.array_equal(np.asarray(scale[0].Get()), np.full(3, 1 / units)):
            raise ValueError("existing inspector geometry scale differs from the metre adapter")
        from .veritas_asset import require_geometry_integrity

        integrity = require_geometry_integrity(stage, str(prim.GetPath()), manifest)
        return {
            "path": str(manifest),
            "sha256": sha256(manifest),
            "engineering": {"path": str(engineering_path), "sha256": sha256(engineering_path)},
            "prim": str(prim.GetPath()),
            "cameras": cameras,
            "thermal_sensors": thermal_sensors,
            "status": "reused verified source composition",
            "stage_units_m": units,
            "geometry_integrity": integrity,
        }

    def mounted_engineering(self):
        """The physical engineering of the composed inspector: the solver's copy while it runs, the verified adapter record during archive playback."""
        if self.service is not None:
            return self.service.engineering
        if not self.receipt or not self.receipt.get("engineering"):
            raise RuntimeError("no inspector is composed; select an adapter before framing its cameras")
        item = self.receipt["engineering"]
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("composed inspector engineering changed on disk")
        return physical_engineering(json.loads(Path(item["path"]).read_text()))

    def verify_geometry(self):
        if not self.active or self.packet is None:
            return None
        from .veritas_asset import require_geometry_integrity

        return require_geometry_integrity(self.runtime.stage, self.receipt["prim"], self.receipt["path"])

    def restore_geometry(self):
        from pxr import Sdf, Usd

        from .veritas_asset import geometry_integrity, require_geometry_integrity

        r = self.runtime
        if not self.receipt:
            raise RuntimeError("initialize the source-bound inspector before restoring its geometry")
        if r.playing or r.physics.future or self.busy or r.capture_hold or r.recorder.busy:
            raise RuntimeError("pause and settle the world, inspector and recorder before restoring geometry")
        report = geometry_integrity(r.stage, self.receipt["prim"], self.receipt["path"])
        if report["passed"]:
            return {"status": "unchanged", "geometry_integrity": report}
        if any(item["field"] not in ("local_transform", "resetXformStack") and not item["field"].startswith("xformOp:") for item in report["differences"]):
            raise ValueError("geometry differences extend beyond transform overrides; retain the edited scene and rebuild a separately validated asset")
        manifest = json.loads(Path(self.receipt["path"]).read_text())
        root = self.receipt["prim"] + "/MetersToStage" + manifest["vehicle_path"].removeprefix(manifest["default_prim"])
        out = r.root / "outputs/geometry_recovery" / r.session / uuid.uuid4().hex
        out.mkdir(parents=True)
        paths = [prim.GetPath() for prim in Usd.PrimRange(r.stage.GetPrimAtPath(root))]
        asset = r.stage.GetPrimAtPath(self.receipt["prim"] + "/MetersToStage")
        representation = asset.GetAttribute("observatory:compositionRepresentation")
        restored = []
        if representation and representation.Get() == "flattened-face-varying-v1":
            source = Usd.Stage.Open(str(Path(self.receipt["path"]).parent / manifest["stage"]))
            baseline = representation.GetPropertyStack()[0].layer
            for prim in Usd.PrimRange(source.GetPrimAtPath(manifest["vehicle_path"])):
                for attr in prim.GetAttributes():
                    if attr.HasAuthoredValueOpinion() and (attr.GetName() == "xformOpOrder" or attr.GetName().startswith("xformOp:")):
                        target_path = attr.GetPath().ReplacePrefix(Sdf.Path(manifest["vehicle_path"]), Sdf.Path(root))
                        restored.append((baseline, target_path, source.GetRootLayer(), attr.GetPath()))
        saved = []
        for layer in r.stage.GetLayerStack():
            backup = Sdf.Layer.CreateAnonymous()
            properties = []
            for path in paths:
                spec = layer.GetPrimAtPath(path)
                if not spec:
                    continue
                for prop in spec.properties.values():
                    if prop.name == "xformOpOrder" or prop.name.startswith("xformOp:"):
                        Sdf.CreatePrimInLayer(backup, path)
                        Sdf.CopySpec(layer, prop.path, backup, prop.path)
                        properties.append(prop.path)
            if properties:
                destination = out / (str(len(saved)) + ".usda")
                temporary = destination.with_suffix(".partial.usda")
                if not backup.Export(str(temporary)):
                    raise RuntimeError("could not preserve inspector transform overrides")
                temporary.replace(destination)
                saved.append((layer, backup, properties, destination))
        evidence = {
            "before": report,
            "layers": [
                {"identifier": layer.identifier, "backup": str(path), "sha256": sha256(path), "properties": [str(prop) for prop in properties]}
                for layer, _, properties, path in saved
            ],
            "physical_packet_preserved": True,
            "session": r.session,
            "source_module_sha256": sha256(__file__),
        }
        atomic_json(out / "result.json", {**evidence, "status": "prepared"})
        try:
            with Sdf.ChangeBlock():
                for layer, _, properties, _ in saved:
                    for path in properties:
                        prop = layer.GetPropertyAtPath(path)
                        prop.owner.RemoveProperty(prop)
                for layer, path, source_layer, source_path in restored:
                    Sdf.CopySpec(source_layer, source_path, layer, path)
            after = require_geometry_integrity(r.stage, self.receipt["prim"], self.receipt["path"])
            evidence.update(status="restored", after=after)
        except BaseException:
            with Sdf.ChangeBlock():
                for layer, path, _, _ in restored:
                    prop = layer.GetPropertyAtPath(path)
                    if prop:
                        prop.owner.RemoveProperty(prop)
                for layer, backup, properties, _ in saved:
                    for path in properties:
                        Sdf.CopySpec(backup, path, layer, path)
            atomic_json(out / "result.json", {**evidence, "status": "rolled_back"})
            raise
        atomic_json(out / "result.json", evidence)
        # the restored ops are the rest pose, so the commanded aims and wing modes return to rest with them, and a solver flying wing commands is told they are gone
        commanded = any(row["mode"] != "track" for row in self.actuators.wings.values())
        self.actuators.reset_pose()
        if commanded:
            self.command_arrays()
        r.activity.emit(
            "encounter.geometry_restored",
            receipt=str(out / "result.json"),
            changed_properties=sum(len(row[2]) for row in saved),
            physical_packet_preserved=True,
        )
        return {"status": "restored", "receipt": str(out / "result.json"), "sha256": sha256(out / "result.json"), "geometry_integrity": after}

    def _composition_backup(self):
        from pxr import Sdf

        layer = self.runtime.stage.GetEditTarget().GetLayer()
        backup = Sdf.Layer.CreateAnonymous()
        path = "/World/Inspector"
        exists = bool(layer.GetPrimAtPath(path))
        if exists:
            Sdf.CreatePrimInLayer(backup, "/World")
            Sdf.CopySpec(layer, path, backup, path)
        return layer, backup, exists

    @staticmethod
    def _restore_composition(saved):
        from pxr import Sdf

        layer, backup, exists = saved
        path = "/World/Inspector"
        with Sdf.ChangeBlock():
            if layer.GetPrimAtPath(path):
                edit = Sdf.BatchNamespaceEdit()
                edit.Add(path, Sdf.Path.emptyPath)
                if not layer.Apply(edit):
                    raise RuntimeError("failed to roll back inspector composition")
            if exists:
                Sdf.CopySpec(backup, path, layer, path)

    def initialize(self, manifest, config, checkpoint=None, equivalence_receipt=None):
        from .encounter import resolved_config
        from .encounter_service import EncounterService

        r = self.runtime
        if equivalence_receipt is not None and checkpoint is None:
            raise ValueError("a source equivalence receipt requires an explicit checkpoint")
        if checkpoint is not None and self.active:
            raise RuntimeError("stop the current inspector before explicit checkpoint initialization")
        if self.closed:
            raise RuntimeError("encounter adapter is closed")
        if (self.active and not self.recorded) or self.busy:
            raise RuntimeError("stop the existing encounter before creating a separate development branch")
        if r.playing or r.physics.future or r.transition or r.capture_hold:
            raise RuntimeError("pause and settle the physical world, camera and scientific capture before initializing VERITAS")
        manifest = Path(manifest).resolve()
        document = self._verified_asset(manifest)
        config_path = Path(config).resolve()
        config = resolved_config(json.loads(config_path.read_text()))
        target = config["target"]
        arrival = None
        if self.recorded:
            # the recorded leg ends at this target's station: the proximity controller starts from the arriving state and stores instead of the nominal seed
            states, active_bodies = r.snapshot["states"], r.snapshot["active"]
            index = r.ref.indices[target]
            if not active_bodies[index]:
                raise RuntimeError(f"{target} has no state at this epoch; the recorded leg cannot hand over here")
            relative, stores = self.archive.handover(float(r.snapshot["et"]), states[index], target=target)
            arrival = {
                "initial_state": relative.tolist(),
                "resources": stores,
                "archive": {"path": str(self.archive.manifest_path), "sha256": self.archive.manifest_sha256, "identity": self.archive.identity},
                "leg": self.archive.manifest["segments"][-1]["name"],
            }
            r.activity.emit("mission.handover", target=target, epoch_tdb_s=float(r.snapshot["et"]), relative_state=arrival["initial_state"], stores=stores)
        geometry = copy.deepcopy(r.telescope_geometry(target))
        engineering_path = manifest.parent / document["engineering"]
        engineering = physical_engineering(json.loads(engineering_path.read_text()))
        provenance = {
            "asset_manifest": str(manifest),
            "asset_manifest_sha256": sha256(manifest),
            "engineering_sha256": sha256(engineering_path),
            "configuration_sha256": sha256(config_path),
            "environment_provider": r.physics.provider.status()["provider"],
            "target_geometry": geometry,
        }
        if "earth_nonspherical_gravity" in r.snapshot.get("force_budget", {}).get("bodies", {}).get(target, {}).get("components", {}):
            branch_identity = r.root / "checkpoints" / r.snapshot["branch"] / "identity.json"
            branch = json.loads(branch_identity.read_text())
            provenance["earth_harmonics"] = {
                "attempt_root": str(r.root),
                "degree": branch["earth_gravity_degree"],
                "metadata_sha256": sha256(r.root / "inputs/gravity/egm96.json"),
                "coefficients_sha256": sha256(r.root / "inputs/gravity/egm96_coefficients.npy"),
            }
            provenance["branch_identity_sha256"] = sha256(branch_identity)
        self.config = config
        self.target = target
        self.geometry = geometry
        self.provenance = provenance
        selection_record = {
            "schema": "observatory-encounter-selection-v1",
            "manifest": {"path": str(manifest), "sha256": provenance["asset_manifest_sha256"]},
            "configuration": {"path": str(config_path), "sha256": provenance["configuration_sha256"]},
            "engineering": {"path": str(engineering_path), "sha256": provenance["engineering_sha256"]},
            "resolved_configuration": copy.deepcopy(config),
            "target": target,
            "provenance": copy.deepcopy(provenance),
            "qualification": "selected inputs only; no automatic physical initialization, branch restoration or playback",
        }
        self._validated_selection(selection_record)
        self.directory = r.root / "outputs/encounters" / r.session / uuid.uuid4().hex
        snapshot = serializable(r.snapshot)
        saved = None
        old_receipt = self.receipt
        self.hold_token = r.acquire_transport_hold("encounter_initialization", "initialize a source-qualified local inspector seed at the displayed epoch")
        self.lifecycle = "initializing"

        async def finish():
            nonlocal saved
            try:
                self.service = EncounterService(engineering, config, self.directory, receipt_lag=int(knob("OBS_ENCOUNTER_RECEIPT_LAG", 1)))
                service = self.service
                if checkpoint is not None:
                    from .recording_replay import checked_json, validate_checkpoint_world

                    retained, _ = checked_json(checkpoint)
                    rebuilt = environment(r.ref, snapshot, target, geometry, retained["core"]["environment"]["provenance"])
                    self.provenance = validate_checkpoint_world(retained["core"], snapshot, r.ref.indices, target, rebuilt)
                    selection_record["checkpoint_restoration"] = {
                        "path": str(Path(checkpoint).resolve()),
                        "sha256": sha256(checkpoint),
                        "active_environment_provider": copy.deepcopy(provenance["environment_provider"]),
                        "input_origin": "verified retained environment provenance; active provider recorded separately",
                    }
                    self.future = self.pool.submit(
                        lambda: service.fork_checkpoint(checkpoint, equivalence_receipt).result()
                        if equivalence_receipt is not None
                        else service.resume(checkpoint).result()
                    )
                else:
                    self.future = self.pool.submit(
                        lambda: service.initialize(environment(r.ref, snapshot, target, geometry, provenance), target, arrival=arrival).result()
                    )
                packet = await asyncio.shield(asyncio.wrap_future(self.future))
                if packet["et"] != r.snapshot["et"] or packet["environment_branch"] != r.snapshot["branch"]:
                    raise RuntimeError("physical world changed during encounter initialization")
                if sha256(manifest) != provenance["asset_manifest_sha256"]:
                    raise ValueError("inspector manifest changed during initialization")
                self._validated_selection(selection_record)
                saved = self._composition_backup()
                self.receipt = self._compose(manifest, document)
                self.packet = packet
                self.future = None
                self.previous_packet = None
                self.staged_packet = None
                if arrival is not None:
                    # the proximity controller now owns VERITAS; the archive stays on record for the mission telemetry
                    self.mission = {
                        **(self.mission or {}),
                        "handover": {"target": target, "epoch_tdb_s": packet["et"], "arrival": arrival},
                        "owner": "proximity_encounter",
                    }
                    self.archive = None
                self.render(None)
                # wing commands and lamps already on carry into the new solver's power model from its first interval
                if any(row["mode"] != "track" for row in self.actuators.wings.values()):
                    self.command_arrays()
                if any(row["on"] for row in self.actuators.lamps.values()):
                    self.command_lamps()
                atomic_json(self.directory / "native_composition.json", {"session": r.session, "stage": r.stage_path, "asset": self.receipt, "state": packet})
                result = self.state()
                result.update(busy=False, lifecycle=None)
                r.scene_generation = getattr(r, "scene_generation", 0) + 1
                r.activity.emit("encounter.initialized", state=result, evidence=str(self.directory))
                self._save_selection(selection_record, self.directory / "native_composition.json", packet)
                result.update(
                    selection=copy.deepcopy(self.selection), selection_record=copy.deepcopy(self.selection_record), selection_error=self.selection_error
                )
                return result
            except BaseException:
                if self.future is not None:
                    try:
                        await self._drain(self.future)
                    except BaseException as exc:
                        r.activity.emit("encounter.cleanup_error", phase="initialization worker", message=f"{type(exc).__name__}: {exc}")
                if self.service is not None:
                    try:
                        await self._drain(self.service.close())
                    except BaseException as exc:
                        r.activity.emit("encounter.cleanup_error", phase="initialization close", message=f"{type(exc).__name__}: {exc}")
                try:
                    if saved is not None:
                        self._restore_composition(saved)
                finally:
                    self.service = None
                    self.future = None
                    self.packet = None
                    self.staged_packet = None
                    self.receipt = old_receipt
                raise
            finally:
                self._release_operation()

        return self._schedule(
            finish,
            "encounter_initialization",
            {"phase": "preparing VERITAS local development seed", "target": target, "qualification": config["qualification"]},
        )

    def initialize_mission(self, manifest, config, archive=None):
        """Compose VERITAS and follow the recorded mission archive from liftoff: the vehicle is served at any covered epoch, in either time direction, with no solver step clip; the proximity encounter takes over through initialize at the station."""
        from .encounter import resolved_config
        from .mission_archive import MissionArchive, MissionEvents

        r = self.runtime
        if self.closed:
            raise RuntimeError("encounter adapter is closed")
        if (self.active and not self.recorded) or self.busy:
            raise RuntimeError("stop the existing encounter before following the recorded mission")
        if r.playing or r.physics.future or r.transition or r.capture_hold:
            raise RuntimeError("pause and settle the physical world, camera and scientific capture before starting the mission")
        manifest = Path(manifest).resolve()
        document = self._verified_asset(manifest)
        config_path = Path(config).resolve()
        config = resolved_config(json.loads(config_path.read_text()))
        pointer, archive = mission_archive_pointer(r.root, archive)
        if archive is None:
            if not pointer.is_file():
                raise FileNotFoundError(f"no mission archive is prepared; run python -m observatory.data prepare mission_archive ({pointer})")
            latest = json.loads(pointer.read_text())
            archive_path = Path(latest["manifest"])
            if sha256(archive_path) != latest["sha256"]:
                raise ValueError("mission archive manifest differs from its latest pointer")
        else:
            archive_path = Path(archive).resolve()
        engineering_path = manifest.parent / document["engineering"]
        engineering = physical_engineering(json.loads(engineering_path.read_text()))
        loaded = MissionArchive(archive_path, engineering)
        self.config = config
        self.target = config["target"]
        self.geometry = copy.deepcopy(r.telescope_geometry(self.target))
        saved = self._composition_backup()
        self.receipt = self._compose(manifest, document)
        self.directory = r.root / "outputs/encounters" / r.session / uuid.uuid4().hex
        self.directory.mkdir(parents=True, exist_ok=True)
        self.archive = loaded
        r.mission = MissionEvents(loaded, lambda: float(r.snapshot["et"]))
        self.mission = {
            "archive": {"path": str(loaded.manifest_path), "sha256": loaded.manifest_sha256, "identity": loaded.identity},
            "coverage": loaded.manifest["coverage"],
            "segments": [{k: segment[k] for k in ("name", "owner", "start_et", "end_et")} for segment in loaded.manifest["segments"]],
            "summary": copy.deepcopy(loaded.manifest["summary"]),
            "owner": "recorded_archive",
            "manifest": {"path": str(manifest), "sha256": sha256(manifest)},
            "configuration": {"path": str(config_path), "sha256": sha256(config_path)},
            "engineering": {"path": str(engineering_path), "sha256": sha256(engineering_path)},
        }
        self.previous_packet = None
        self.staged_packet = None
        self.packet = self._archive_packet(r.snapshot)
        from pxr import UsdGeom

        if self.packet is None:
            UsdGeom.Imageable(r.stage.GetPrimAtPath("/World/Inspector")).MakeInvisible()
        else:
            self.render(None)
        atomic_json(
            self.directory / "mission_selection.json",
            {"session": r.session, "stage": r.stage_path, "asset": self.receipt, "mission": self.mission, "composition_backup": saved is not None},
        )
        r.activity.emit("mission.started", mission=self.mission, covered_now=self.packet is not None, evidence=str(self.directory))
        return {"mission": copy.deepcopy(self.mission), "covered_now": self.packet is not None, "asset": self.receipt}

    def _archive_packet(self, snapshot):
        """The recorded VERITAS packet at a world snapshot, or None outside the archive coverage."""
        et = float(snapshot["et"])
        if not self.archive.covers(et):
            return None
        indices = self.runtime.ref.indices
        sun = snapshot["states"][indices["Sun"]]
        return self.archive.packet(et, sun, snapshot["branch"], targets=lambda name: snapshot["states"][indices[name]])

    def prepare_snapshot(self, snapshot):
        if not self.active:
            return True
        if self.recorded:
            if self.lifecycle is not None:
                return False
            self.staged_packet = self._archive_packet(snapshot)
            return True
        if self.lifecycle is not None or self.packet is None:
            return False
        if self.staged_packet is not None:
            if self.staged_packet["et"] != snapshot["et"] or self.staged_packet["environment_branch"] != snapshot["branch"]:
                raise RuntimeError("staged inspector packet differs from the pending world")
            return True
        if snapshot["et"] == self.packet["et"]:
            if snapshot["branch"] != self.packet["environment_branch"]:
                raise RuntimeError("encounter environment branch changed without an explicit reset")
            return True
        if self.future is None:
            # a chained world snapshot carries the intermediate worlds it passed through; the solver advances through each in order, the same calls it would receive one at a time
            chain = [*snapshot.get("intermediate_snapshots", []), snapshot]
            epochs = [self.packet["et"], *(float(row["et"]) for row in chain)]
            for earlier, later in zip(epochs, epochs[1:], strict=False):
                interval = later - earlier
                if not 0 < interval <= self.maximum_step_s:
                    raise ValueError(f"encounter interval {interval} exceeds its supported forward step {self.maximum_step_s}")
            if any(row["branch"] != snapshot["branch"] for row in chain):
                raise RuntimeError("chained world snapshots span more than one environment branch")
            frozen = [serializable({key: value for key, value in row.items() if key != "intermediate_snapshots"}) for row in chain]

            def advance():
                result = None
                for world in frozen:
                    result = self.service.request_advance(environment(self.runtime.ref, world, self.target, self.geometry, self.provenance)).result()
                return result

            self.future = self.pool.submit(advance)
            return False
        if not self.future.done():
            return False
        result = self.future.result()
        if result["et"] != snapshot["et"] or result["environment_branch"] != snapshot["branch"]:
            raise RuntimeError("encounter packet differs from the pending world epoch or branch")
        self.future = None
        self.staged_packet = result
        return True

    def commit_snapshot(self, snapshot):
        previous = (self.packet, self.previous_packet, self.staged_packet)
        if not self.active:
            return previous
        if self.recorded:
            # the archive answers every epoch; a None packet means VERITAS has no recorded state there (before liftoff or after the station)
            self.previous_packet = self.packet
            self.packet = self.staged_packet
            self.staged_packet = None
            return previous
        candidate = self.staged_packet if self.staged_packet is not None else self.packet
        if candidate is None or candidate["et"] != snapshot["et"] or candidate["environment_branch"] != snapshot["branch"]:
            raise RuntimeError("no inspector packet is ready for this accepted world epoch")
        self.previous_packet = self.packet
        self.packet = candidate
        self.staged_packet = None
        return previous

    def restore_committed(self, token):
        self.packet, self.previous_packet, self.staged_packet = token

    def discard_pending(self):
        if self.future is not None:
            raise RuntimeError("drain the inspector worker before discarding its pending world packet")
        self.staged_packet = None

    def target_state(self):
        if self.packet is None:
            raise RuntimeError("VERITAS has no initialized physical state")
        return copy.deepcopy(self.packet)

    def state(self):
        return {
            "active": self.active,
            "recorded": self.recorded,
            "handover_target": self.archive.handover_target(float(self.runtime.snapshot["et"])) if self.recorded and self.archive is not None else None,
            "mission": copy.deepcopy(self.mission),
            "busy": self.busy,
            "lifecycle": self.lifecycle,
            "pending_epoch": None if self.staged_packet is None else self.staged_packet["et"],
            "target": self.target,
            "directory": str(self.directory) if self.directory else None,
            "asset": self.receipt,
            "packet": copy.deepcopy(self.packet),
            "selection": copy.deepcopy(self.selection),
            "selection_record": copy.deepcopy(self.selection_record),
            "selection_error": self.selection_error,
            "actuators": self.actuators.state(),
            "policy_access": "truth telemetry; sensor observations are a separate contract",
        }

    def render(self, display):
        from pxr import Gf, Sdf, UsdGeom
        from scipy.spatial.transform import Rotation

        r = self.runtime
        snapshot, packet = (r.snapshot, self.packet) if display is None else display
        if packet is None:
            if self.recorded:
                prim = r.stage.GetPrimAtPath("/World/Inspector")
                if prim and prim.IsValid():
                    UsdGeom.Imageable(prim).MakeInvisible()
            return
        if packet["et"] != snapshot["et"]:
            raise RuntimeError("cannot render inspector at a different physical epoch")
        prim = r.stage.GetPrimAtPath("/World/Inspector")
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*((np.array(packet["body_state"][:3]) - r.origin) @ r.frame_r / r.units)))
        x, y, z, w = Rotation.from_matrix(r.frame_r.T @ np.array(packet["body_to_inertial"])).as_quat()
        ops[1].Set(Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z))))
        prim.CreateAttribute("observatory:physicalOwner", Sdf.ValueTypeNames.String).Set(self.packet["solver_owner"])
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
        self.pose_actuators(prim, snapshot=snapshot, packet=packet)

    def pose_actuators(self, prim, snapshot=None, packet=None):
        """Pose the lamps and wings from the operator's commands at this epoch; a tracking wing follows the Sun with the law the solver's power model uses."""
        from .array_drive import sun_direction_body

        r = self.runtime
        snapshot = r.snapshot if snapshot is None else snapshot
        packet = self.packet if packet is None else packet
        sun = snapshot["states"][r.ref.indices["Sun"], :3]
        sun_body = sun_direction_body(np.array(packet["body_to_inertial"]), sun, np.array(packet["body_state"][:3]))
        limit = float((self.config or {}).get("parameters", {}).get("solar_array_drive_limit_rad", 0.0))
        return self.actuators.pose(prim, sun_body, limit)

    def pose_now(self):
        """Apply the commanded lamps and wings to the composed vehicle at the displayed epoch, without waiting for the next physical snapshot (a paused world renders no new packet)."""
        if self.packet is None:
            raise RuntimeError("VERITAS H has no state at this epoch; fly the mission to an epoch between liftoff and arrival or initialize an encounter")
        if self.packet["et"] != self.runtime.snapshot["et"]:
            raise RuntimeError("wait for the pending VERITAS H state to be applied")
        return self.pose_actuators(self.runtime.stage.GetPrimAtPath("/World/Inspector"))

    def actuator_owner(self):
        """Who carries the wing commands into the power telemetry at this moment."""
        if self.solver_owned:
            return "proximity solver power model, from the next interval"
        if self.recorded:
            return "recorded mission archive keeps its own array law; wing commands are presentation only"
        return "none"

    def command_arrays(self):
        """Send the operator's wing commands to the solver that owns VERITAS H, so the power model follows the rendered wings."""
        if not self.solver_owned or self.service is None:
            return None
        return self.service.command({"kind": "arrays", "wings": self.actuators.solver_commands()})

    def command_lamps(self):
        """Send which lamps are on to the solver that owns VERITAS H, so the battery carries the rendered lamps' electrical load."""
        if not self.solver_owned or self.service is None:
            return None
        angles = self.actuators.lamp_solver_angles()
        self.recorded_lamp_angles = angles
        return self.service.command({"kind": "lamps", "lamps": self.actuators.lamp_solver_commands(), "angles": angles})

    def record_lamp_angles(self):
        """Send the floodlight aim to the solver once any gimbal has turned past OBS_LAMP_ANGLE_RECORD_DEG since the last record, so receipts follow the beam without a solver command every frame."""
        from .common import knob

        if not self.solver_owned or self.service is None:
            return None
        angles = self.actuators.lamp_solver_angles()
        last = getattr(self, "recorded_lamp_angles", None) or {}
        step = float(knob("OBS_LAMP_ANGLE_RECORD_DEG", 2.0))
        if last and all(abs(angles[name][key] - last.get(name, {}).get(key, float("inf"))) < step for name in angles for key in angles[name]):
            return None
        return self.command_lamps()

    def fly(self, command):
        """Queue one operator flight command for the proximity controller; VERITAS H flies it on its own thrusters from the next interval."""
        if not self.solver_owned or self.service is None:
            raise RuntimeError("VERITAS H flies operator commands only under its proximity controller; Initialize Encounter inside a station dwell first")
        if self.lifecycle is not None:
            raise RuntimeError(f"wait for the encounter to settle ({self.lifecycle})")
        return self.service.command(command)

    def abort(self, reason):
        if self.service is None or self.lifecycle is not None:
            raise RuntimeError("initialize and settle an encounter before requesting physical retreat")
        return self.service.abort(reason)

    def stop(self):
        r = self.runtime
        if self.lifecycle == "stopping":
            return PendingAction(self.operation_task, {"phase": "draining inspector solver"})
        landing = getattr(self, "stop_landing", None)
        if landing is not None and not landing.done():
            return PendingAction(landing, {"phase": "landing the in-flight physical state before stopping"})
        if r.playing or r.physics.future or self.busy:
            if self.lifecycle is not None:
                raise RuntimeError(f"wait for the encounter to settle ({self.lifecycle}) before stopping it")
            return self._land_then_stop()
        return self._stop_settled()

    def _land_then_stop(self):
        """Hold the transport, let the in-flight world state and its solver interval land and commit as they would have, then stop; the lifecycle stays clear meanwhile, since a set lifecycle refuses to stage the landing state."""
        r = self.runtime
        token = r.acquire_transport_hold("encounter_stop_landing", "land the in-flight physical state and inspector interval before stopping the encounter")

        async def land():
            import omni.kit.app

            app = omni.kit.app.get_app()
            try:
                while r.physics.future is not None or self.busy:
                    if getattr(r, "sub", True) is None:
                        raise RuntimeError("runtime halted while landing the in-flight state before stopping the encounter")
                    await app.next_update_async()
                stopped = self._stop_settled()
            finally:
                r.release_transport_hold(token)
            return await stopped.future if isinstance(stopped, PendingAction) else stopped

        coroutine = land()
        try:
            self.stop_landing = r.track_task(coroutine, "encounter_stop")
        except BaseException:
            coroutine.close()
            r.release_transport_hold(token)
            raise
        return PendingAction(self.stop_landing, {"phase": "landing the in-flight physical state before stopping"})

    def _stop_settled(self):
        r = self.runtime
        if not self.active:
            return {"status": "inactive"}
        if self.recorded:
            from pxr import UsdGeom

            UsdGeom.Imageable(r.stage.GetPrimAtPath("/World/Inspector")).MakeInvisible()
            r.mission = None
            if r.focus == "VERITAS":
                r.focus = self.target
                r.preset = "body_inspection"
                r.camera_owned = False
                r.follow_enabled = False
            self.archive = None
            self.packet = None
            self.previous_packet = None
            self.staged_packet = None
            r.activity.emit("mission.stopped", mission=self.mission, directory=str(self.directory))
            return {"status": "mission stopped", "mission": copy.deepcopy(self.mission)}
        self.hold_token = r.acquire_transport_hold("encounter_stop", "drain the inspector solver before releasing its physical ownership")
        self.lifecycle = "stopping"

        async def finish():
            from pxr import UsdGeom

            cancelled = None
            try:
                future = self.service.close()
                try:
                    result = await asyncio.shield(asyncio.wrap_future(future))
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    result = await self._drain(future)
                UsdGeom.Imageable(r.stage.GetPrimAtPath("/World/Inspector")).MakeInvisible()
                if r.focus == "VERITAS":
                    r.focus = self.target
                    r.preset = "body_inspection"
                    r.camera_owned = False
                    r.follow_enabled = False
                self.service = None
                self.packet = None
                self.previous_packet = None
                self.staged_packet = None
                r.activity.emit("encounter.stopped", directory=str(self.directory), physical_state_retained=True)
                if cancelled is not None:
                    raise cancelled
                return result
            finally:
                self._release_operation()

        return self._schedule(finish, "encounter_stop", {"phase": "draining inspector solver; retained evidence is preserved"})

    async def recover_failed_interval(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("encounter recovery requires an explicit reason")
        if self.lifecycle is not None:
            raise RuntimeError("finish the encounter lifecycle operation before recovering an interval")
        r = self.runtime
        accepted = copy.deepcopy(self.packet)
        staged = copy.deepcopy(self.staged_packet)
        errors = []
        self.hold_token = r.acquire_transport_hold("encounter_recovery", "drain rejected inspector work before releasing its independent solver")
        self.lifecycle = "recovering"
        path = self.directory / ("recovery_" + uuid.uuid4().hex + ".json") if self.directory else None
        receipt = {
            "schema": "observatory-encounter-recovery-v1",
            "reason": reason,
            "session": r.session,
            "accepted_world_epoch": r.snapshot["et"],
            "accepted_inspector": accepted,
            "staged_inspector": staged,
            "asset": copy.deepcopy(self.receipt),
            "status": "draining",
            "errors": errors,
        }
        try:
            if path is not None:
                atomic_json(path, receipt)
            if self.future is not None:
                try:
                    receipt["worker_candidate"] = await self._drain(self.future)
                except BaseException as exc:
                    errors.append({"phase": "interval", "type": type(exc).__name__, "message": str(exc)})
            close_error = None
            if self.service is not None:
                try:
                    receipt["close"] = await self._drain(self.service.close())
                except BaseException as exc:
                    close_error = exc
                    errors.append({"phase": "close", "type": type(exc).__name__, "message": str(exc)})
            from pxr import UsdGeom

            prim = r.stage.GetPrimAtPath("/World/Inspector")
            if prim:
                UsdGeom.Imageable(prim).MakeInvisible()
            if r.focus == "VERITAS":
                r.focus = self.target
                r.preset = "body_inspection"
                r.camera_owned = False
                r.follow_enabled = False
            self.future = None
            self.service = None
            self.packet = None
            self.previous_packet = None
            self.staged_packet = None
            receipt.update(status="closed_with_error" if close_error is not None else "recovered", physical_world_changed=False, automatic_retry=False)
            if path is not None:
                atomic_json(path, receipt)
            r.activity.emit("encounter.interval.recovered", receipt=receipt, evidence=str(path) if path else None)
            if close_error is not None:
                raise RuntimeError("inspector close reported an error; retained recovery receipt requires review") from close_error
            return receipt
        finally:
            self._release_operation()

    async def close(self):
        errors = []
        try:
            if self.operation_task is not None and self.operation_task is not asyncio.current_task() and not self.operation_task.done():
                try:
                    await self._drain(self.operation_task)
                except BaseException as exc:
                    errors.append(exc)
            if self.future is not None:
                try:
                    await self._drain(self.future)
                except BaseException as exc:
                    errors.append(exc)
            if self.service is not None:
                try:
                    await self._drain(self.service.close())
                except BaseException as exc:
                    errors.append(exc)
        finally:
            self.closed = True
            self.pool.shutdown(wait=False)
            self.service = None
            self.future = None
            self.staged_packet = None
            self._release_operation()
        if errors:
            raise errors[0]
