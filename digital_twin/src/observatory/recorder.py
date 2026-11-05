"""Hold one physical state while Replicator collects a synchronized scientific frame."""

import asyncio
import copy
import csv
import os
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, wait

import carb
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
from PIL import Image

from .capture_contract import camera_sample, configuration, require_same, validate_payload_camera, validate_payload_labels
from .common import PendingAction, atomic_json, knob, sha256, utc
from .label_geometry import validate_payload_label_geometry
from .launching import require_capture_render_policy
from .semantic_lifecycle import refresh_labels


class SnapshotWriter(rep.Writer):
    def __init__(self):
        self.version = "1.0.0"
        self.data_structure = "annotator"
        self.annotators = [
            rep.AnnotatorRegistry.get_annotator(name)
            for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation", "CameraParams")
        ]
        self.pending = False
        self.payload = None
        self.received = 0

    def write_metadata(self):
        self._is_metadata_written = True

    def write(self, data):
        if self.pending:
            self.payload = copy.deepcopy(data)
            self.received += 1
            self.pending = False


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported scientific metadata type: {type(value).__name__}")


def physical_metadata(snapshot):
    result = serializable(snapshot)
    for index, active in enumerate(result["active"]):
        if not active:
            result["states"][index] = [None] * len(result["states"][index])
    return result


def sensor_pixels_per_radian(sample):
    """Vertical pixels per radian of a sampled camera from its aperture, focal length and declared resolution, the scale the body write gate uses while the sensor owns the frame."""
    fov = 2 * np.arctan(float(sample["vertical_aperture_usd"]) / float(sample["focal_length_usd"]) / 2)
    return float(sample["resolution"][1]) / (2 * np.tan(fov / 2))


def persist(directory, payload, metadata, output_pool=None, output_workers=None):
    pending = []
    try:
        return _persist(directory, payload, metadata, output_pool, pending, output_workers)
    finally:
        wait([future for _, future in pending])


def _persist(directory, payload, metadata, output_pool, pending, output_workers):
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    files = []
    paths = set()
    worker_tasks = []

    def item(path, **extra):
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path), **extra}

    def record(path, **extra):
        files.append(item(path, **extra))

    def submit(path, write):
        if path in paths:
            raise ValueError(f"duplicate scientific output path: {path}")
        paths.add(path)

        def measured_write():
            began = time.perf_counter() - started
            result = write()
            return result, {"path": str(path), "thread_id": threading.get_native_id(), "thread_name": threading.current_thread().name,
                            "started_s": began, "finished_s": time.perf_counter() - started, "bytes": result["bytes"]}

        if output_pool is None:
            result, task = measured_write()
            files.append(result)
            worker_tasks.append(task)
        else:
            index = len(files)
            files.append(None)
            pending.append((index, output_pool.submit(measured_write)))

    def retain(value, parts):
        if isinstance(value, np.ndarray):
            name = "_".join(parts).replace("/", "_") + ".npy"
            path = directory / name
            temporary = path.with_suffix(".tmp")
            if value.dtype.hasobject:
                raise TypeError(f"object array is not a portable scientific output: {parts}")
            def write_array():
                with temporary.open("wb") as stream:
                    np.save(stream, value, allow_pickle=False)
                temporary.replace(path)
                return item(path, shape=list(value.shape), dtype=str(value.dtype))
            submit(path, write_array)
            return {"array_file": name, "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, dict):
            return {str(k): retain(v, parts + [str(k)]) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [retain(v, parts + [str(i)]) for i, v in enumerate(value)]
        return serializable(value)

    raw = retain(payload, ["replicator"])
    atomic_json(directory / "replicator.json", raw)
    record(directory / "replicator.json")
    rgb_entries = payload["annotators"]["rgb"]
    if len(rgb_entries) != 1:
        raise ValueError("scientific capture requires exactly one render product")
    rgb = next(iter(rgb_entries.values()))["data"]
    image = directory / "rgb.png"
    temporary = image.with_suffix(".tmp")
    def write_image():
        image_temporary = image.with_suffix(".tmp")
        Image.fromarray(rgb).save(image_temporary, format="PNG")
        image_temporary.replace(image)
        return item(image)
    submit(image, write_image)
    physical = directory / "physical_state.csv"
    temporary = physical.with_suffix(".tmp")
    snap = metadata["snapshot"]
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "body",
                "et_tdb_s",
                "active",
                "x_m",
                "y_m",
                "z_m",
                "vx_m_s",
                "vy_m_s",
                "vz_m_s",
                "gravity_source_mu_m3_s2",
                "body_mu_m3_s2",
                "radius_x_m",
                "radius_y_m",
                "radius_z_m",
                *[f"body_to_eclipj2000_{i}{j}" for i in range(3) for j in range(3)],
            ]
        )
        for i, name in enumerate(metadata["body_names"]):
            writer.writerow(
                [
                    name,
                    snap["et"],
                    snap["active"][i],
                    *snap["states"][i],
                    metadata["gravity_source_mu_m3_s2"][i],
                    metadata["body_mu_m3_s2"][i],
                    *metadata["radii_m"][i],
                    *(np.asarray(snap["orientations"][name]).ravel().tolist() if snap["active"][i] else [None] * np.eye(3).size),
                ]
            )
    temporary.replace(physical)
    record(physical)
    inspector = metadata.get("truth", {}).get("inspector_packet")
    if inspector is not None:
        path = directory / "inspector_state.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "et_tdb_s",
                    "world_branch",
                    "inspector_branch",
                    "step_id",
                    "body_x_m",
                    "body_y_m",
                    "body_z_m",
                    "body_vx_m_s",
                    "body_vy_m_s",
                    "body_vz_m_s",
                    "com_x_m",
                    "com_y_m",
                    "com_z_m",
                    "com_vx_m_s",
                    "com_vy_m_s",
                    "com_vz_m_s",
                    *[f"body_to_eclipj2000_{i}{j}" for i in range(3) for j in range(3)],
                ]
            )
            writer.writerow(
                [
                    inspector["et"],
                    inspector["environment_branch"],
                    inspector["branch"],
                    inspector["step_id"],
                    *inspector["body_state"],
                    *inspector["com_state"],
                    *np.asarray(inspector["body_to_inertial"]).ravel().tolist(),
                ]
            )
        temporary.replace(path)
        record(path, access="privileged evaluation truth, excluded from policy observations")
    atomic_json(directory / "state.json", metadata)
    record(directory / "state.json")
    for index, future in pending:
        files[index], task = future.result()
        worker_tasks.append(task)
    persistence = {"process_id": os.getpid(), "output_workers_requested": output_workers if output_workers is not None else (1 if output_pool is None else None),
                   "output_workers_effective": len({task["thread_id"] for task in worker_tasks}), "scene_owners": 1, "frames_in_flight": 1,
                   "disjoint_output_paths": len(paths) == len(worker_tasks), "worker_tasks": worker_tasks}
    manifest = {
        "status": "captured; scientific acceptance requires validation",
        "utc": utc(),
        "files": files,
        "elapsed_write_s": time.perf_counter() - started,
        "annotations_in_scientific_outputs": False,
        "persistence": persistence,
    }
    atomic_json(directory / "manifest.json", manifest)
    return {"directory": str(directory), "manifest": str(directory / "manifest.json"), "rgb": str(image), "files": len(files), "persistence": persistence}


class ScientificRecorder:
    def __init__(self, runtime):
        self.runtime = runtime
        self.writer = None
        self.product = None
        self.busy = False
        self.last = None
        self.attached = False
        self.camera_calibration_preparation = None
        self.semantic_refresh = None
        self.output_workers = int(knob("OBS_CAPTURE_OUTPUT_WORKERS", 4))
        if self.output_workers < 1:
            raise ValueError("OBS_CAPTURE_OUTPUT_WORKERS must be positive")
        self.output_pool = ThreadPoolExecutor(max_workers=self.output_workers, thread_name_prefix="observatory-output") if self.output_workers > 1 else None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-recorder")
        print(f"Scientific recorder ready: scene_owners=1 frames_in_flight=1 requested_independent_output_writers={self.output_workers}; effective writer identities are retained per capture", flush=True)

    def start(self, camera_path=None):
        r = self.runtime
        if self.busy:
            raise RuntimeError("a scientific capture is already in progress")
        if r.transition or r.tour or r.flyover or (camera_path is None and (r.physics.future or r.calendar_task and not r.calendar_task.done())):
            raise RuntimeError("settle camera, tour, calendar and orbital propagation before scientific capture")
        require_capture_render_policy(carb.settings.get_settings())
        r.materialize_authoritative_display()
        hold = {"matrix": copy.deepcopy(r.camera_op.Get()), "started": time.perf_counter()}
        self.busy = True
        r.capture_hold = hold if camera_path is None else None
        coroutine = self.capture(camera_path=camera_path)
        try:
            future = r.track_task(coroutine, "scientific_capture")
        except Exception:
            coroutine.close()
            self.busy = False
            r.capture_hold = None
            raise
        return PendingAction(
            future,
            {"phase": "synchronizing RGB, depth, labels and physical state", "camera_path": camera_path, "sample_model": "instantaneous held composite state"},
        )

    def progress(self, owner, phase, started, *, boundary=None, best_effort=False):
        values = {"phase": phase, "elapsed_s": time.perf_counter() - started}
        if boundary is not None:
            values["boundary"] = boundary
        try:
            info = self.runtime.view.frame_info
            values.update(frame_number=info.get("frame_number"), render_samples=info.get("progression"), replicator_status=str(rep.orchestrator.get_status()))
            self.last_progress = values
            if getattr(owner, "observatory_operation", None):
                self.runtime.activity.progress(owner, **values)
            else:
                self.runtime.activity.emit("capture.progress", **values)
        except Exception as exc:
            if not best_effort:
                raise
            self.last_progress = {**values, "reporting_error": f"{type(exc).__name__}: {exc}"}
            try:
                carb.log_error(f"Scientific capture cleanup progress failed: {exc}")
            except Exception:
                pass

    async def wait_operation(self, start, phase, cancel_child=True):
        owner = asyncio.current_task()
        started = time.perf_counter()
        interval = knob("OBS_CAPTURE_PROGRESS_S", 2.0)
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("OBS_CAPTURE_PROGRESS_S must be finite and positive")
        task = asyncio.ensure_future(start())
        try:
            self.progress(owner, phase, started)
            while not task.done():
                await asyncio.wait([task], timeout=interval)
                self.progress(owner, phase, started)
            return await task
        finally:
            draining = not task.done()
            if draining:
                if cancel_child:
                    task.cancel()
                while not task.done():
                    try:
                        await asyncio.wait([task], timeout=interval)
                    except asyncio.CancelledError:
                        continue
                    self.progress(owner, f"{phase}; waiting for cleanup", started, best_effort=True)
            if task.done() and not task.cancelled():
                failure = task.exception()
                if draining and failure is not None:
                    self.runtime.activity.emit("capture.cleanup.failed", phase=phase, message=f"{type(failure).__name__}: {failure}")

    async def render_step(self, phase):
        require_capture_render_policy(carb.settings.get_settings())
        self.runtime.timeline.begin_recorder()
        try:
            return await self.wait_operation(
                lambda: rep.orchestrator.step_async(rt_subframes=knob("OBS_CAPTURE_SUBFRAMES", 16), pause_timeline=True, delta_time=0.0, wait_for_render=True),
                phase,
            )
        finally:
            self.runtime.timeline.end_recorder()

    async def settle_physics(self):
        r = self.runtime
        app = omni.kit.app.get_app()
        started = time.perf_counter()
        reported = started
        while r.physics.future is not None or r.calendar_task is not None and not r.calendar_task.done() or getattr(r, "encounter", None) and r.encounter.busy:
            if r.sub is None:
                raise RuntimeError("runtime halted while waiting for an accepted composed snapshot")
            await app.next_update_async()
            if time.perf_counter() - reported >= knob("OBS_CAPTURE_PROGRESS_S", 2.0):
                reported = time.perf_counter()
                self.progress(asyncio.current_task(), "waiting for accepted world and inspector state", started)

    def bind_camera(self, sample):
        from pxr import Sdf, Usd

        from .capture_contract import camera_sample, pin_mounted_calibration, require_same

        r = self.runtime
        view = r.view
        bound = getattr(self, "viewport_restore", None)
        if bound is not None:
            if str(view.camera_path) == sample["path"]:
                # a sequence keeps the viewport bound between frames: the sensor is already selected, so only a drifted resolution is written and nothing else is reallocated
                if tuple(view.resolution) != tuple(sample["resolution"]):
                    view.resolution = tuple(sample["resolution"])
                    if tuple(view.resolution) != tuple(sample["resolution"]):
                        raise RuntimeError("viewport refused the exact mounted camera or native sensor resolution")
                    r.activity.emit("capture.resolution_rebound", camera=sample["path"], resolution=sample["resolution"])
                require_same(sample, camera_sample(r, sample["path"]))
                r.sky.update(force=True, camera_sample=sample)
                return
            self.restore_camera()
        prim = r.stage.GetPrimAtPath(sample["path"])
        layer = r.stage.GetSessionLayer()
        attribute = "omni:kit:cameraLock"
        property_path = str(prim.GetPath()) + "." + attribute
        self.camera_calibration_preparation = pin_mounted_calibration(r, sample)
        spec = layer.GetAttributeAtPath(property_path)
        self.viewport_restore = {
            "camera_path": view.camera_path,
            "full_resolution": tuple(view.full_resolution),
            "resolution_scale": view.resolution_scale,
            "fill_frame": view.fill_frame,
            "prim": prim,
            "lock_authored": spec is not None,
            "lock_default": spec.default if spec is not None else None,
            "overlay_visible": r.overlay.frame.visible if getattr(r, "overlay", None) else None,
        }
        with Usd.EditContext(r.stage, layer):
            prim.CreateAttribute(attribute, Sdf.ValueTypeNames.Bool).Set(True)
        if self.viewport_restore["overlay_visible"] is not None:
            r.overlay.frame.visible = False
        view.fill_frame = False
        view.resolution_scale = 1.0
        # a viewport resolution change reallocates the render targets and this Kit build keeps the old set (about 1.15 GiB per change measured on session 91e42e63), so the resolution is written only when it differs
        if tuple(view.resolution) != tuple(sample["resolution"]):
            view.resolution = tuple(sample["resolution"])
        view.camera_path = sample["path"]
        if tuple(view.resolution) != tuple(sample["resolution"]) or str(view.camera_path) != sample["path"]:
            raise RuntimeError("viewport refused the exact mounted camera or native sensor resolution")
        r.sensor_viewport_binding = sample["path"]
        require_same(sample, camera_sample(r, sample["path"]))
        r.sky.update(force=True, camera_sample=sample)
        r.activity.emit(
            "capture.camera_bound",
            camera=sample["path"],
            resolution=sample["resolution"],
            render_product=str(view.get_render_product_path()),
            sky_ownership="selected sensor and visible viewport share one global camera-space raster",
            calibration_preparation=self.camera_calibration_preparation,
        )

    def restore_camera(self):
        saved = getattr(self, "viewport_restore", None)
        if saved is None:
            return
        from pxr import Usd

        r = self.runtime
        view = r.view
        try:
            view.camera_path = saved["camera_path"]
            view.resolution_scale = saved["resolution_scale"]
            if tuple(view.resolution) != tuple(saved["full_resolution"]):
                view.resolution = saved["full_resolution"]
            view.fill_frame = saved["fill_frame"]
            with Usd.EditContext(r.stage, r.stage.GetSessionLayer()):
                if saved["lock_authored"]:
                    attr = saved["prim"].GetAttribute("omni:kit:cameraLock")
                    if saved["lock_default"] is None:
                        attr.Clear()
                    else:
                        attr.Set(saved["lock_default"])
                else:
                    saved["prim"].RemoveProperty("omni:kit:cameraLock")
            r.sky.update(force=True)
        finally:
            if saved["overlay_visible"] is not None:
                r.overlay.frame.visible = saved["overlay_visible"]
            self.viewport_restore = None
            r.sensor_viewport_binding = None

    async def capture(self, keep_attached=False, sequence=None, camera_path=None):
        r = self.runtime
        started = time.perf_counter()
        token = None
        origin_token = None
        native_lines_token = None
        owner = asyncio.current_task()
        setup_started = False
        directory = r.root / "outputs/scientific" / r.session / uuid.uuid4().hex
        try:
            render_policy = require_capture_render_policy(carb.settings.get_settings())
            setup_started = True
            if r.overlay is not None:
                native_lines_token = r.overlay.suspend_native_lines()
            self.progress(owner, "acquiring transport hold", started, boundary="before")
            token = r.acquire_transport_hold("scientific_capture", "retain one physical packet and camera pose until all annotators and writes finish")
            self.progress(owner, "acquiring transport hold", started, boundary="after")
            if camera_path is not None:
                await self.settle_physics()
            r.materialize_authoritative_display()
            if r.capture_hold is not None:
                r.capture_hold["matrix"] = copy.deepcopy(r.camera_op.Get())
            if camera_path is not None:
                r.capture_hold = {"matrix": copy.deepcopy(r.camera_op.Get()), "started": time.perf_counter()}
                preliminary = camera_sample(r, camera_path)
                origin_token = r.begin_capture_origin(preliminary["eye_eclipj2000_m"], sensor_pixels_per_radian(preliminary))
            self.progress(owner, "reading capture configuration and camera", started, boundary="before")
            expected_configuration = configuration(r) if camera_path is None else configuration(r, camera_path)
            sample = serializable(camera_sample(r, camera_path))
            if camera_path is not None:
                self.bind_camera(sample)
            self.progress(owner, "reading capture configuration and camera", started, boundary="after")
            encounter = getattr(r, "encounter", None)
            self.progress(owner, "verifying source geometry", started, boundary="before")
            geometry = encounter.verify_geometry() if encounter is not None else None
            self.progress(owner, "verifying source geometry", started, boundary="after")
            product = str(r.view.get_render_product_path())
            require_capture_render_policy(carb.settings.get_settings())
            self.progress(owner, "preparing persistent writer", started, boundary="before")
            generation = getattr(r, "scene_generation", 0)
            built = getattr(self, "writer_generation", generation)
            if self.writer is not None and not self.attached and built != generation:
                # a writer kept across an encounter start or a reseed delivered no payload (sessions 4385cc56 and ed45b9dc)
                r.activity.emit("capture.writer_discarded", reason="encounter start or reseed since the writer was built", built_generation=built, generation=generation)
                self.writer = None
                self.product = None
            if self.writer is None:
                self.writer = SnapshotWriter()
                self.product = product
                self.writer_generation = generation
            elif product != self.product:
                raise RuntimeError("viewport render product changed; reconnect the recorder")
            self.progress(owner, "preparing persistent writer", started, boundary="after")
            if not self.attached:
                require_capture_render_policy(carb.settings.get_settings())
                self.progress(owner, "attaching synchronized annotators", started, boundary="before")
                self.writer.attach(product, trigger=None)
                self.attached = True
                self.progress(owner, "attaching synchronized annotators", started, boundary="after")
            if rep.orchestrator.get_status() == rep.orchestrator.Status.STOPPED:
                self.progress(owner, "initializing synchronized annotators", started, boundary="before")
                await self.render_step("initializing synchronized annotators")
                self.progress(owner, "initializing synchronized annotators", started, boundary="after")
            if self.semantic_refresh is None:
                self.semantic_refresh = await refresh_labels(r.stage, self.render_step)
            require_same(expected_configuration, configuration(r) if camera_path is None else configuration(r, camera_path))
            metadata = serializable(
                {
                    "identity": r.identity(),
                    "state": r.state(),
                    "snapshot": physical_metadata(r.snapshot),
                    "physical_packet": r.physics.provider.export_packet(),
                    "body_names": r.ref.names,
                    "gravity_source_mu_m3_s2": r.ref.mu,
                    "body_mu_m3_s2": r.ref.body_mu,
                    "radii_m": r.ref.radii,
                    "camera": sample,
                    "sky": r.sky.state(),
                    "trajectory_annotations": r.design_paths.state(),
                    "terrain": r.terrain.state(),
                    "renderer": {
                        "mode": carb.settings.get_settings().get("/rtx/rendermode"),
                        "pathtracing": carb.settings.get_settings().get("/rtx/pathtracing"),
                        "tonemap": carb.settings.get_settings().get("/rtx/post/tonemap"),
                    },
                    "exposure_model": "instantaneous held state; photometric exposure without time-integrated motion blur",
                    "render_product": product,
                    "utc": utc(),
                }
            )
            metadata["channels"] = {
                "rgb": "rendered observation candidate, ideal reference optics; detector response/noise/blur acceptance pending",
                "distance_to_camera": "renderer ground truth Euclidean range in metres, not a simulated range measurement",
                "semantic_segmentation": "truth labels, not policy observations",
                "instance_segmentation": "truth labels, not policy observations",
                "CameraParams": "render calibration truth",
            }
            metadata["truth"] = {
                "world_packet": metadata["physical_packet"],
                "inspector_packet": sample.get("inspector_packet"),
                "policy_access": "none; privileged evaluation metadata separated from rendered observation arrays",
            }
            metadata["global_sky_ownership"] = (
                "mounted sensor temporarily owns the same visible viewport and global raster; original operator view restored after capture"
                if camera_path is not None
                else "operator viewport"
            )
            metadata["sequence"] = sequence
            metadata["capture_configuration"] = expected_configuration
            metadata["capture_render_policy"] = render_policy
            native_lines = r.overlay.native_lines if r.overlay is not None else None
            native_evidence = None if native_lines is None else {**native_lines.metrics, "actual_lines": native_lines.draw.get_num_lines()}
            if native_evidence is not None and (not native_evidence["suspended"] or native_evidence["actual_lines"] != 0):
                raise RuntimeError("scientific capture requires all native annotation lines to be suspended")
            metadata["native_annotation_exclusion"] = native_evidence
            metadata["semantic_refresh"] = self.semantic_refresh
            if camera_path is not None:
                metadata["mounted_calibration_preparation"] = self.camera_calibration_preparation
            metadata["inspector_geometry_integrity"] = geometry
            # lamp power and aim and the wing poses are part of the scene every photograph was taken in
            metadata["veritas_actuators"] = encounter.actuators.state() if encounter is not None and getattr(encounter, "actuators", None) is not None else None
            self.writer.payload = None
            before = self.writer.received
            self.writer.pending = True
            self.writer.schedule_write()
            r.activity.emit("capture.synchronizing", directory=str(directory), et=r.snapshot["et"], render_product=product)
            await self.render_step("rendering synchronized scientific frame")
            progress = time.perf_counter()
            reported = progress
            while self.writer.pending:
                if time.perf_counter() - progress > knob("OBS_CAPTURE_WRITER_STALL_S", 30.0):
                    raise RuntimeError(
                        f"scheduled writer produced no payload; renderer frame={r.view.frame_info.get('frame_number')} writer_count={self.writer.received}"
                    )
                await omni.kit.app.get_app().next_update_async()
                if time.perf_counter() - reported >= knob("OBS_CAPTURE_PROGRESS_S", 2.0):
                    reported = time.perf_counter()
                    self.progress(asyncio.current_task(), "waiting for scheduled writer payload", progress)
            if self.writer.received != before + 1 or self.writer.payload is None:
                raise RuntimeError("Replicator did not deliver exactly one scheduled scientific frame")
            if r.snapshot["et"] != metadata["snapshot"]["et"] or not np.array_equal(
                r.snapshot["states"][r.snapshot["active"]], np.asarray(metadata["snapshot"]["states"], dtype=float)[r.snapshot["active"]]
            ):
                raise RuntimeError("physical state changed during scientific capture")
            if serializable(camera_sample(r, camera_path)) != sample:
                raise RuntimeError("selected camera or accepted inspector packet changed during scientific capture")
            if encounter is not None:
                encounter.verify_geometry()
            require_same(expected_configuration, configuration(r) if camera_path is None else configuration(r, camera_path))
            payload = self.writer.payload
            annotators = payload.get("annotators", {})
            for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation", "CameraParams"):
                if name not in annotators or not annotators[name]:
                    raise RuntimeError(f"missing synchronized annotator: {name}")
            validate_payload_camera(payload, sample)
            metadata["survey_label_validation"] = validate_payload_labels(payload, sample, getattr(encounter, "target", None))
            if metadata["survey_label_validation"]["status"] == "passed":
                # label counts agree even when the renderer's instance ids drifted from its id map (session 9d9ef077), so the geometry is judged as well
                metadata["label_geometry_validation"] = validate_payload_label_geometry(payload, r.stage)
            metadata.update(
                capture_elapsed_s=time.perf_counter() - started,
                frame_info=serializable({k: v for k, v in r.view.frame_info.items() if k != "metadata"}),
                synchronization="one scheduled Replicator writer payload, wait_for_render, frozen physical state, camera, sky and terrain",
            )
            r.activity.emit("capture.persisting", directory=str(directory), annotators=list(annotators))
            result = await self.wait_operation(
                lambda: asyncio.get_running_loop().run_in_executor(self.pool, persist, directory, payload, metadata, self.output_pool, self.output_workers),
                "persisting synchronized scientific frame",
                cancel_child=False,
            )
            self.last = result
            if camera_path is not None:
                # the Director's photograph panel shows the newest frame a mounted camera took, with the epoch and target it was taken at
                r.latest_photograph = {
                    "rgb": result["rgb"],
                    "camera_path": str(camera_path),
                    "et": float(r.snapshot["et"]),
                    "utc": r.snapshot["clock"]["utc"],
                    "target": r.encounter.photographed_target(float(r.snapshot["et"])),
                    "sequence": sequence["id"] if sequence else None,
                }
            r.activity.emit("capture.completed", **result, elapsed_s=time.perf_counter() - started)
            return result
        except asyncio.CancelledError:
            atomic_json(
                directory.parent / (directory.name + ".failed.json"),
                {"status": "cancelled", "message": "capture cancelled; owned asynchronous work drained before cleanup", "utc": utc()},
            )
            r.activity.emit("capture.cancelled", directory=str(directory), elapsed_s=time.perf_counter() - started)
            raise
        except Exception as exc:
            atomic_json(directory.parent / (directory.name + ".failed.json"), {"status": "failed", "message": f"{type(exc).__name__}: {exc}", "utc": utc()})
            raise
        finally:
            if setup_started:
                try:
                    if not keep_attached:
                        await self.release()
                finally:
                    if self.writer:
                        self.writer.pending = False
                    try:
                        # a sequence restores the operator view once at its end; every intermediate restore would toggle the viewport resolution and leak render targets
                        if not keep_attached:
                            self.restore_camera()
                    finally:
                        try:
                            if origin_token is not None:
                                r.end_capture_origin(origin_token)
                        finally:
                            r.capture_hold = None
                            if not keep_attached:
                                self.busy = False
                            try:
                                if token is not None:
                                    r.release_transport_hold(token)
                            finally:
                                if native_lines_token is not None:
                                    r.overlay.restore_native_lines(native_lines_token)

    def discard_idle_writer(self, reason):
        """Drop an idle writer so the next capture builds one against the current scene; a writer kept across a Director scene setup delivered no payload (sessions 1749d8d8 and 4385cc56)."""
        if self.writer is None or self.attached or self.busy:
            return False
        self.writer = None
        self.product = None
        self.runtime.activity.emit("capture.writer_discarded", reason=reason)
        return True

    async def release(self):
        if self.writer is None and not self.attached:
            return
        require_capture_render_policy(carb.settings.get_settings())
        owner = asyncio.current_task()
        started = time.perf_counter()
        self.runtime.timeline.begin_recorder()
        try:
            self.progress(owner, "stopping synchronized annotators", started, boundary="before", best_effort=True)
            await self.wait_operation(rep.orchestrator.stop_async, "restoring interactive renderer", cancel_child=False)
            self.progress(owner, "stopping synchronized annotators", started, boundary="after", best_effort=True)
        finally:
            try:
                if self.writer and self.attached:
                    require_capture_render_policy(carb.settings.get_settings())
                    self.progress(owner, "detaching synchronized annotators", started, boundary="before", best_effort=True)
                    self.writer.detach()
                    self.attached = False
                    self.progress(owner, "detaching synchronized annotators", started, boundary="after", best_effort=True)
            finally:
                self.runtime.timeline.end_recorder()

    def state(self):
        return {
            "busy": self.busy,
            "render_product": self.product,
            "last": self.last,
            "persistent_writer": self.writer is not None,
            "annotators_attached": self.attached,
            "sequence": self.runtime.recording.state(),
            "queue": {"capacity": 1, "in_flight": int(self.busy), "policy": "serialize render and persistence; hold physical time instead of dropping frames"},
            "output_workers": {"requested": self.output_workers, "effective_last_capture": self.last["persistence"]["output_workers_effective"] if self.last else 0,
                               "evidence": self.last["manifest"] if self.last else None, "policy": "independent array and PNG outputs within one held frame"},
            "selected_camera": str(self.runtime.view.camera_path) if getattr(self, "viewport_restore", None) else None,
            "last_progress": getattr(self, "last_progress", None),
        }

    def close(self):
        if self.writer and self.attached:
            require_capture_render_policy(carb.settings.get_settings())
            self.writer.detach()
            self.attached = False
        self.pool.shutdown(wait=False, cancel_futures=False)
        if self.output_pool is not None:
            self.output_pool.shutdown(wait=False, cancel_futures=False)
