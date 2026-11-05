"""Measure native first-launch admission without replacing scientific acceptance."""

from __future__ import annotations

import inspect
import json
import math
import os
import time
from pathlib import Path

from .common import atomic_json, knob, sha256, utc


class ProfileDeferred(RuntimeError):
    pass


class ProfileCancelled(RuntimeError):
    pass


def profile_exit_status(error, state_change):
    import asyncio

    return "cancelled" if isinstance(error, asyncio.CancelledError) else "deferred" if state_change else "failed"


def affinity_ladder(allowed, fractions):
    allowed = sorted(set(map(int, allowed)))
    if len(allowed) < 3:
        raise ValueError("native CPU ladder requires at least three allocated CPUs")
    counts = sorted({max(1, min(len(allowed), math.ceil(len(allowed) * value))) for value in fractions})
    if any(not 0 < value <= 1 for value in fractions) or len(counts) < 3:
        raise ValueError("CPU ladder fractions must produce three distinct positive allocated subsets")
    return [allowed[:count] for count in counts]


class OwnedAffinity:
    def __init__(self, pids, allowed_cpu_ids=None):
        from .launching import allocation_cpu_ids, process_environment

        self.pids = tuple(map(int, pids))
        self.original = {}
        self.starts = {pid: self.start(pid) for pid in self.pids}
        self.defaults = {
            pid: set(allowed_cpu_ids if allowed_cpu_ids is not None else allocation_cpu_ids(pid, process_environment(pid)["SLURM_JOB_ID"])) for pid in self.pids
        }
        self.discover()

    @staticmethod
    def start(pid):
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]

    def discover(self):
        for pid in self.pids:
            if self.start(pid) != self.starts[pid]:
                raise RuntimeError(f"profiling process identity changed for PID {pid}")
            for path in Path(f"/proc/{pid}/task").iterdir():
                tid = int(path.name)
                if tid not in self.original:
                    try:
                        self.original[tid] = (pid, self.start(tid), set(os.sched_getaffinity(tid)))
                    except (FileNotFoundError, ProcessLookupError):
                        continue

    def apply(self, cpus):
        self.discover()
        for tid, (pid, start, original) in list(self.original.items()):
            try:
                if self.start(tid) != start:
                    continue
                if not set(cpus).issubset(self.defaults[pid]):
                    raise RuntimeError("requested CPU affinity is outside the native allocation")
                os.sched_setaffinity(tid, set(cpus))
                if set(os.sched_getaffinity(tid)) != set(cpus):
                    raise RuntimeError(f"CPU affinity did not apply to owned thread {tid}")
            except FileNotFoundError:
                continue
            except ProcessLookupError:
                continue

    def restore(self):
        errors = []
        for tid, (pid, start, original) in self.original.items():
            try:
                if self.start(tid) == start:
                    os.sched_setaffinity(tid, original)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except Exception as exc:
                errors.append(f"{tid}: {type(exc).__name__}: {exc}")
        if errors:
            raise RuntimeError("owned affinity restoration failed: " + "; ".join(errors))


def apply_selected_affinity(session_record, selected_affinity):
    owner = OwnedAffinity([session_record["pid"], session_record["physics_worker"]["pid"]])
    try:
        owner.apply(selected_affinity)
    except Exception:
        owner.restore()
        raise
    return {"pids": list(owner.pids), "affinity": list(selected_affinity), "thread_count": len(owner.original)}


def parse_gpu_xml(document, pids):
    import xml.etree.ElementTree as ET

    tree = ET.fromstring(document)
    gpu = tree.find("gpu")
    if gpu is None:
        raise ValueError("GPU telemetry returned no device")
    memory = {}
    for row in gpu.findall("./processes/process_info"):
        pid = int(row.findtext("pid"))
        if pid in pids:
            raw = row.findtext("used_memory", "")
            if not raw.endswith(" MiB"):
                raise ValueError(f"owned GPU memory unavailable for PID {pid}: {raw}")
            memory[pid] = max(memory.get(pid, 0.0), float(raw.split()[0]))
    if not memory:
        raise ValueError("GPU telemetry contains no owned graphics or compute process memory")
    utilization = gpu.findtext("./utilization/gpu_util", "")
    if not utilization.endswith(" %"):
        raise ValueError("GPU utilization is unavailable")
    return {
        "gpu_memory_used_mib": sum(memory.values()),
        "gpu_utilization_percent": float(utilization.split()[0]),
        "gpu_memory_by_pid_mib": memory,
        "gpu_memory_scope": "owned graphics and compute processes, deduplicated by PID",
        "gpu_utilization_scope": "whole device, including co-tenants",
    }


def same_render_value(actual, recorded):
    import json

    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(recorded, sort_keys=True, allow_nan=False)


class DeliveredFrames:
    def __init__(self):
        self.count = 0
        self.last_id = None
        self.callbacks = 0
        self.events = []
        self.error = None

    def observe(self, frame_id, wall_s):
        self.callbacks += 1
        if frame_id is None:
            self.error = "renderer delivered a frame without its identifier"
        elif self.last_id is not None and frame_id < self.last_id:
            self.error = "renderer frame identity reversed during profiling"
        elif frame_id != self.last_id:
            self.last_id = frame_id
            self.count += 1
            self.events.append({"wall_s": wall_s, "delivered_frame_count": self.count, "renderer_frame_id": frame_id})


def invariant_changes(before, after):
    return {
        key: {"before": before.get(key), "after": after.get(key)} for key in set(before) | set(after) if not same_render_value(before.get(key), after.get(key))
    }


def profile_view_identity(runtime):
    import hashlib

    return {
        "state": hashlib.sha256(runtime.snapshot["states"].tobytes()).hexdigest(),
        "et": runtime.snapshot["et"],
        "branch": runtime.snapshot["branch"],
        "camera": [list(map(float, row)) for row in runtime.camera_op.Get()],
        "eye_m": runtime.eye.tolist(),
        "target_m": runtime.target.tolist(),
        "origin_m": runtime.origin.tolist(),
        "frame_rotation": runtime.frame_r.tolist(),
        "focus": runtime.focus,
        "reference_frame": runtime.frame,
        "resolution": list(runtime.view.resolution),
        "exposure": [runtime.camera.GetExposureFStopAttr().Get(), runtime.camera.GetExposureIsoAttr().Get(), runtime.camera.GetExposureTimeAttr().Get()],
    }


def validate_profile_view(expected, actual):
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("native performance workload lacks a bound view identity")
    differences = invariant_changes(expected, actual)
    if differences:
        raise RuntimeError(f"native view changed after workload identification: {differences}")


def presentation_bottleneck(samples, pacing, workload, relative_gain):
    keys = ("/app/runLoops/present", "/app/runLoops/main/syncToPresent", "/app/runLoops/rendering_0/syncToPresent")
    quality = workload["components"]["render_quality"]
    if any(key not in pacing or key not in quality or not same_render_value(pacing[key], quality[key]) for key in keys):
        return None
    present = pacing[keys[0]]
    cap = present.get("rateLimitFrequency") if isinstance(present, dict) else None
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
        return None
    if present.get("rateLimitEnabled") is not True or any(pacing[key] is not True for key in keys[1:]):
        return None
    if len(samples) < 2:
        return None
    elapsed = samples[-1]["elapsed_s"] - samples[0]["elapsed_s"]
    if elapsed <= 0:
        return None
    rate = (samples[-1]["frame_number"] - samples[0]["frame_number"]) / elapsed
    difference = abs(rate - cap) / cap
    if difference > relative_gain:
        return None
    evidence = {
        "schema": "observatory-present-cap-evidence-v1",
        "settings": {key: pacing[key] for key in keys},
        "cap_hz": cap,
        "measured_render_fps": rate,
        "relative_difference": difference,
        "workload_sha256": workload["sha256"],
    }
    return {"kind": "client_starved", "attribution": "presentation_rate_limit", "evidence": evidence}


def attribute_presentation_limit(points, workload, relative_gain, protocol=None):
    from .performance import measured_cpu_bottleneck

    loaded = [(reference, json.loads(Path(reference["evidence_path"]).read_text())) for reference in points]
    ordered = sorted(loaded, key=lambda row: row[1]["knobs"]["effective_cpu_count"])
    rates = []
    for reference, point in ordered[-2:]:
        samples = point["samples"]
        elapsed = samples[-1]["elapsed_s"] - samples[0]["elapsed_s"]
        rates.append((samples[-1]["frame_number"] - samples[0]["frame_number"]) / elapsed if elapsed > 0 else 0.0)
    if len(rates) < 2 or max(rates) <= 0 or abs(rates[1] - rates[0]) / max(rates) > relative_gain:
        return points
    result = []
    for reference, point in loaded:
        proof = presentation_bottleneck(point["samples"], point.get("pacing_observations", {}), workload, relative_gain)
        if proof is None and protocol is not None:
            proof = measured_cpu_bottleneck(point, workload, protocol)
        if proof:
            point["bottleneck"] = proof
            point["measurement_source"] = reference
            path = Path(reference["evidence_path"]).with_suffix(".evaluated.json")
            atomic_json(path, point)
            result.append({"evidence_path": str(path), "sha256": sha256(path)})
        else:
            result.append(reference)
    return result


async def _native_profile(directory, session, workload, controls):
    import asyncio
    import hashlib
    import json
    import os
    import subprocess
    import time
    from pathlib import Path

    import carb
    import omni.kit.app

    from observatory.common import atomic_json, utc
    from observatory.runtime import Runtime

    r = Runtime.active_instance
    out = Path(directory)
    app = omni.kit.app.get_app()
    settings = carb.settings.get_settings()
    original_playing = r.playing
    last_command = None
    completed = set()
    clock = time.perf_counter
    changed = clock()
    quality_paths = [name for name in workload["components"]["render_quality"] if name.startswith("/")]
    frame_counter = DeliveredFrames()
    frame_subscription = None
    state_change = None
    counter_stamps = {}
    try:
        import pynvml

        pynvml.nvmlInit()
        gpu_handle = pynvml.nvmlDeviceGetHandleByUUID(workload["components"]["gpu_uuid"].encode("ascii"))
        counter_error = None
    except Exception as exc:
        gpu_handle = None
        counter_error = f"{type(exc).__name__}: {exc}"

    def invariant_payload():
        return {
            **profile_view_identity(r),
            "renderer": settings.get("/rtx/rendermode"),
            "settings": {name: settings.get(name) for name in quality_paths},
            "playing": r.playing,
        }

    def invariant():
        return hashlib.sha256(json.dumps(invariant_payload(), sort_keys=True, default=str).encode()).hexdigest()

    def resources():
        pids = [os.getpid(), r.physics.process.pid]
        started = clock()
        command = ["nvidia-smi", "-i", workload["components"]["gpu_uuid"], "-q", "-x"]
        result = subprocess.run(command, text=True, capture_output=True, timeout=controls["resource_stall_s"])
        if result.returncode:
            raise RuntimeError(f"allocated GPU telemetry failed: {result.stderr.strip()}")
        row = parse_gpu_xml(result.stdout, pids)
        row["owned_gpu_utilization"] = None
        if gpu_handle is not None:
            try:
                raw = pynvml.nvmlDeviceGetProcessUtilization(gpu_handle, 0)
                query_time = int(time.time() * 1000000)
                latest = {}
                for sample in raw:
                    if (
                        sample.pid in pids
                        and sample.timeStamp > counter_stamps.get(sample.pid, 0)
                        and (sample.pid not in latest or sample.timeStamp > latest[sample.pid].timeStamp)
                    ):
                        latest[sample.pid] = sample
                fresh = [
                    {name: int(getattr(sample, name)) for name in ("pid", "timeStamp", "smUtil", "memUtil", "encUtil", "decUtil")} for sample in latest.values()
                ]
                counter_stamps.update({sample.pid: sample.timeStamp for sample in latest.values()})
                if fresh:
                    row["owned_gpu_utilization"] = {
                        "schema": "observatory-owned-gpu-utilization-v1",
                        "source": "nvmlDeviceGetProcessUtilization",
                        "session": session,
                        "gpu_uuid": workload["components"]["gpu_uuid"],
                        "sampled_at_unix_us": query_time,
                        "process_samples": fresh,
                    }
                row["owned_gpu_counter_status"] = "fresh" if fresh else "no new owned-process sample"
            except Exception as exc:
                row["owned_gpu_counter_status"] = f"unavailable: {type(exc).__name__}: {exc}"
        else:
            row["owned_gpu_counter_status"] = f"unavailable: {counter_error}"
        rss = 0.0
        cpu_s = 0.0
        io_bytes = {}
        for pid in pids:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            cpu_s += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
            rss += int(fields[21]) * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
            for line in Path(f"/proc/{pid}/io").read_text().splitlines():
                key, value = line.split(":", 1)
                io_bytes[key] = io_bytes.get(key, 0) + int(value)
        main_fields = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
        main_cpu_s = (int(main_fields[11]) + int(main_fields[12])) / os.sysconf("SC_CLK_TCK")
        row.update(
            cpu_counter_observed_unix_s=time.time(),
            cpu_clock_ticks_per_second=os.sysconf("SC_CLK_TCK"),
            cpu_counter_scope={"source": "procfs", "owned_process_ids": pids, "main_process_id": os.getpid(), "main_thread_id": os.getpid()},
            process_rss_mib=rss,
            process_cpu_s=cpu_s,
            main_thread_cpu_s=main_cpu_s,
            latest_python_phase_wall_s=getattr(r, "latest_phase_wall_s", {}),
            process_io_bytes=io_bytes,
            resource_sample_elapsed_s=clock() - started,
        )
        return row

    try:
        if not quality_paths:
            raise RuntimeError("profiling workload render_quality must retain explicit native setting paths")
        if r.session != session or not r.first_frame:
            raise RuntimeError("profiling requires the selected ready native session")
        if settings.get("/rtx/rendermode") != workload["components"]["renderer"] or list(r.view.resolution) != workload["components"]["resolution"]:
            raise RuntimeError("native renderer or resolution changed after workload identification")
        if any(not same_render_value(settings.get(name), workload["components"]["render_quality"][name]) for name in quality_paths):
            raise RuntimeError("native render quality changed after workload identification")
        if r.tour or r.flyover or r.capture_hold or r.recording.active:
            raise RuntimeError("profiling requires no active tour, flyover or recording")
        paused = r.dispatch("pause", source="profiling")
        if paused.get("status") != "success":
            raise RuntimeError(f"profiling pause failed: {paused}")
        while r.physics.future is not None or r.transition:
            await app.next_update_async()
            if clock() - changed > controls["stall_s"]:
                raise RuntimeError("native startup did not settle before profiling")
        validate_profile_view(workload["components"].get("view_identity"), profile_view_identity(r))
        baseline_payload = invariant_payload()
        baseline = invariant()
        identity = r.identity()

        def delivered(*args):
            frame_counter.observe(r.view.frame_info.get("frame_number"), clock())

        frame_subscription = r.view.subscribe_to_frame_change(delivered)
        atomic_json(
            out / "native_ready.json",
            {
                "status": "ready",
                "identity": identity,
                "baseline": baseline,
                "baseline_payload": baseline_payload,
                "original_playing": original_playing,
                "allowed_cpu_ids": sorted(os.sched_getaffinity(0)),
                "frame_measurement": "unique delivered-frame callbacks from ViewportAPI.subscribe_to_frame_change; renderer IDs may have gaps",
            },
        )
        r.activity.emit(
            "profiling.started", directory=str(out), scope="paused native admission; full demo scientific and performance acceptance remain pending"
        )
        r.profiling_active = True
        while True:
            await app.next_update_async()
            request_path = out / "request.json"
            request = json.loads(request_path.read_text()) if request_path.exists() else None
            if request and request.get("command") == "stop":
                break
            if not request or request.get("point_id") in completed:
                if clock() - changed > controls["stall_s"]:
                    raise RuntimeError("profiling host stopped supplying measured ladder points")
                continue
            point_id = request["point_id"]
            last_command = point_id
            started = clock()
            started_utc = utc()
            samples = []
            first_event = len(frame_counter.events)
            last_sample = -float("inf")
            progress_stamp = started
            while True:
                await app.next_update_async()
                now = clock()
                if now - last_sample < controls["sample_s"]:
                    continue
                last_sample = now
                if (out / "cancel").exists():
                    raise asyncio.CancelledError("profiling host requested cancellation")
                if invariant() != baseline:
                    state_change = invariant_changes(baseline_payload, invariant_payload())
                    raise RuntimeError(f"profiling workload changed in {sorted(state_change)} during {point_id}")
                if frame_counter.error:
                    raise RuntimeError(frame_counter.error)
                frame = frame_counter.count
                renderer_frame_id = frame_counter.last_id
                resource = await asyncio.to_thread(resources)
                sample = {
                    "elapsed_s": now - started - controls["warmup_s"],
                    "frame_number": int(frame),
                    "renderer_frame_id": renderer_frame_id,
                    "reported_viewport_fps": float(r.view.fps),
                    **resource,
                }
                if sample["elapsed_s"] >= 0:
                    samples.append(sample)
                if now - progress_stamp >= controls["progress_s"]:
                    progress_stamp = now
                    r.activity.emit("profiling.progress", point_id=point_id, sample_count=len(samples), rendered_frame=frame, elapsed_s=now - started)
                atomic_json(
                    out / "native_progress.json",
                    {
                        "point_id": point_id,
                        "wall_s": now,
                        "samples": len(samples),
                        "phase": "measurement" if sample["elapsed_s"] >= 0 else "warmup",
                        "latest": sample,
                    },
                )
                span = samples[-1]["elapsed_s"] - samples[0]["elapsed_s"] if len(samples) > 1 else 0.0
                if now - started >= controls["warmup_s"] + controls["measure_s"] and span >= controls["min_span_s"]:
                    break
            point = {
                "schema": "observatory-performance-point-v1",
                "point_id": point_id,
                "session": session,
                "workload_sha256": workload["sha256"],
                "started_utc": started_utc,
                "completed_utc": utc(),
                "knobs": request["knobs"],
                "correctness": {
                    "ready": bool(r.first_frame),
                    "stage_matches": r.stage_path == identity["stage"],
                    "session_matches": r.session == session,
                    "physical_state_unchanged": invariant() == baseline,
                    "render_settings_unchanged": invariant() == baseline,
                    "affinity_applied": request["affinity_applied"],
                },
                "samples": samples,
                "native_identity": identity,
                "baseline_sha256": baseline,
                "controls": controls,
                "scope": "paused startup-view native admission; not whole-tour or scientific acceptance",
            }
            point["pacing_observations"] = {
                name: settings.get(name) for name in ("/app/runLoops/present", "/app/runLoops/main/syncToPresent", "/app/runLoops/rendering_0/syncToPresent")
            }
            point["render_events"] = frame_counter.events[first_event:]
            point["frame_measurement"] = {
                "method": "unique ViewportAPI.subscribe_to_frame_change delivered-frame notifications",
                "counter_field": "frame_number",
                "raw_id_field": "renderer_frame_id",
                "raw_identifiers_are_not_counts": True,
            }
            atomic_json(out / (point_id + ".json"), point)
            completed.add(point_id)
            changed = clock()
            last_command = point_id
    except BaseException as exc:
        status = profile_exit_status(exc, state_change)
        atomic_json(
            out / "native_failure.json",
            {
                "status": status,
                "error": f"{type(exc).__name__}: {exc}",
                "point_id": last_command,
                "session": session,
                "utc": utc(),
                "invariant_changes": state_change,
                "last_action": r.activity.last_action,
            },
        )
        r.activity.emit(
            "profiling." + status,
            message="Profiling cancelled by its owner; no admission verdict was produced."
            if status == "cancelled"
            else "Scene or camera changed; fixed-view measurement deferred. Navigation remains available."
            if state_change
            else f"{type(exc).__name__}: {exc}",
            directory=str(out),
        )
    finally:
        r.profiling_active = False
        if gpu_handle is not None:
            pynvml.nvmlShutdown()
        if frame_subscription is not None:
            frame_subscription.destroy()
        if original_playing and not r.playing:
            r.dispatch("play", source="profiling")
        atomic_json(out / "native_closed.json", {"session": session, "utc": utc(), "playback_restored": r.playing == original_playing})


def run_profile(connection_path, workload, directory, protocol):
    from control import call

    from .performance import evaluate_profile

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    connection = json.loads(Path(connection_path).read_text())
    session = connection["session"]
    controls = {
        "warmup_s": knob("OBS_PROFILE_WARMUP_S", 30.0),
        "measure_s": knob("OBS_PROFILE_MEASURE_S", 60.0),
        "sample_s": knob("OBS_PROFILE_SAMPLE_S", 1.0),
        "progress_s": knob("OBS_PROFILE_PROGRESS_S", 10.0),
        "stall_s": knob("OBS_PROFILE_STALL_S", 120.0),
        "resource_stall_s": knob("OBS_PROFILE_RESOURCE_STALL_S", 15.0),
    }
    controls["min_span_s"] = float(protocol["min_elapsed_s"]["value"])
    controls["measure_s"] = max(controls["measure_s"], controls["min_span_s"] + controls["sample_s"])
    if any(value <= 0 for value in controls.values()):
        raise ValueError("profiling timing knobs must be positive")
    atomic_json(directory / "protocol.json", {"workload": workload, "protocol": protocol, "controls": controls})
    fractions = [float(value) for value in knob("OBS_PROFILE_CPU_FRACTIONS", "0.25,0.5,1.0").split(",")]
    permitted = workload["components"]["allowed_cpu_ids"][: workload["components"]["allocated_cpus"]]
    subsets = affinity_ladder(permitted, fractions)
    code = (
        "import asyncio\n"
        + inspect.getsource(parse_gpu_xml)
        + "\n"
        + inspect.getsource(same_render_value)
        + "\n"
        + inspect.getsource(DeliveredFrames)
        + "\n"
        + inspect.getsource(invariant_changes)
        + "\n"
        + inspect.getsource(profile_view_identity)
        + "\n"
        + inspect.getsource(validate_profile_view)
        + "\n"
        + inspect.getsource(profile_exit_status)
        + "\n"
        + inspect.getsource(_native_profile)
        + "\n"
    )
    code += "from observatory.runtime import Runtime\n"
    code += (
        "Runtime.active_instance.track_task(_native_profile("
        + repr(str(directory))
        + ","
        + repr(session)
        + ","
        + repr(workload)
        + ","
        + repr(controls)
        + '),"native_admission_profile")\n'
    )
    affinity = None
    keep = False
    points = []

    def wait_for(path):
        previous = None
        changed = time.monotonic()
        while not path.exists():
            failure = directory / "native_failure.json"
            if failure.exists():
                payload = json.loads(failure.read_text())
                if payload.get("status") == "deferred":
                    raise ProfileDeferred(payload["error"])
                if payload.get("status") == "cancelled":
                    raise ProfileCancelled(payload["error"])
                raise RuntimeError(failure.read_text())
            progress = directory / "native_progress.json"
            signature = progress.stat().st_mtime_ns if progress.exists() else None
            if signature != previous:
                previous = signature
                changed = time.monotonic()
            if time.monotonic() - changed > controls["stall_s"]:
                raise RuntimeError(f"native profiling stopped producing evidence while waiting for {path.name}")
            if affinity is not None:
                affinity.apply(current_subset)
            time.sleep(controls["sample_s"])
        return json.loads(path.read_text())

    try:
        response = call(connection_path, "simulation.execute_script", {"code": code}, session=session)
        if response.get("status") != "success" or response.get("result", {}).get("status") == "error":
            raise RuntimeError(f"native profiling setup failed: {response}")
        ready = wait_for(directory / "native_ready.json")
        identity = ready["identity"]
        if identity["session"] != session or identity["stage"] != connection["stage"]:
            raise RuntimeError("native profile readiness belongs to a different session or stage")
        affinity = OwnedAffinity([identity["pid"], identity["physics_worker"]["pid"]], workload["components"]["allowed_cpu_ids"])
        atomic_json(
            directory / "affinity_before.json",
            {str(tid): {"pid": value[0], "start": value[1], "cpus": sorted(value[2])} for tid, value in affinity.original.items()},
        )
        for index, current_subset in enumerate(subsets):
            affinity.apply(current_subset)
            point_id = f"cpu-{len(current_subset)}"
            print(
                f"Native admission measurement point={point_id} warmup_s={controls['warmup_s']} measure_s={controls['measure_s']} evidence={directory}",
                flush=True,
            )
            atomic_json(
                directory / "request.json",
                {"point_id": point_id, "knobs": {"effective_cpu_count": len(current_subset), "affinity": current_subset}, "affinity_applied": True},
            )
            path = directory / (point_id + ".json")
            point = wait_for(path)
            points.append({"evidence_path": str(path), "sha256": sha256(path)})
            atomic_json(directory / "progress.json", {"completed_points": points, "total_points": len(subsets), "session": session})
        points = attribute_presentation_limit(points, workload, protocol["plateau_relative_gain"]["value"], protocol)
        result = evaluate_profile(points, workload, protocol)
        if result["verdict"] == "GO":
            affinity.apply(result["operating_point"]["affinity"])
        atomic_json(directory / "result.json", result)
        keep = result["verdict"] == "GO"
        return result
    except Exception as exc:
        atomic_json(
            directory / "failure.json",
            {
                "status": "cancelled" if isinstance(exc, ProfileCancelled) else "deferred" if isinstance(exc, ProfileDeferred) else "failed",
                "session": session,
                "error": f"{type(exc).__name__}: {exc}",
                "completed_points": points,
                "utc": utc(),
            },
        )
        raise
    finally:
        atomic_json(directory / "request.json", {"command": "stop"})
        (directory / "cancel").touch()
        if affinity is not None and not keep:
            affinity.restore()
        started = time.monotonic()
        while not (directory / "native_closed.json").exists() and time.monotonic() - started < controls["resource_stall_s"]:
            time.sleep(controls["sample_s"])
        if not (directory / "native_closed.json").exists():
            if affinity is not None:
                affinity.restore()
            atomic_json(directory / "cleanup_failure.json", {"session": session, "utc": utc(), "error": "native playback restoration is unconfirmed"})
            raise RuntimeError(f"Native profile cleanup is unconfirmed; inspect {directory}")
