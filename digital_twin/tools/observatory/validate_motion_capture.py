#!/usr/bin/env python3
"""Exercise delayed native playback to authoritative scientific capture on real scene cameras."""

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import omni.kit.app

from observatory.capture_contract import camera_sample
from observatory.common import atomic_json, knob, sha256, utc
from observatory.recorder import physical_metadata, serializable


def fingerprint(value):
    return hashlib.sha256(json.dumps(serializable(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def native_evidence(runtime):
    backend = getattr(runtime.overlay, "native_lines", None)
    return None if backend is None else {**backend.metrics, "actual_lines": backend.draw.get_num_lines(), "suspension_depth": backend.suspension}


async def delayed_boundary(runtime, stall_window_s):
    """Accept real completed propagation on Kit's thread and stop at a delayed display boundary."""
    r = runtime
    started = progress = time.perf_counter()
    first_count = r.display_buffer.accepted_count
    maximum = int(knob("OBS_CAPTURE_MOTION_VERIFY_ARRIVALS", 16))
    if maximum < 2:
        raise ValueError("OBS_CAPTURE_MOTION_VERIFY_ARRIVALS must permit an interpolation bracket")
    signature = None
    app = omni.kit.app.get_app()
    r.play()
    while True:
        if r.sub is None:
            raise RuntimeError("native runtime halted before a delayed capture boundary")
        future = r.physics.future
        if future is not None and future.done():
            r.poll_snapshot()
        current = (r.snapshot["et"], r.display_buffer.accepted_count)
        if current != signature:
            signature, progress = current, time.perf_counter()
        settled = r.physics.future is None and not r.encounter.busy and (r.calendar_task is None or r.calendar_task.done())
        if settled:
            r._render()
            display = dict(r.display_status)
            if display.get("presentation_only") and float(display.get("epoch_age_s", 0.0)) > 0.0:
                before = {"presentation": display, "authoritative_et": float(r.snapshot["et"]), "camera_matrix": np.asarray(r.camera_op.Get()).tolist(),
                          "render_origin_m": r.origin.tolist(), "native_annotations": native_evidence(r), "wait_s": time.perf_counter() - started}
                r.pause()
                return before
        accepted = r.display_buffer.accepted_count - first_count
        if accepted >= maximum:
            raise RuntimeError(f"real playback did not produce a settled delayed boundary within configured accepted arrivals: detected={accepted} configured={maximum}")
        if time.perf_counter() - progress > stall_window_s:
            raise RuntimeError(f"native playback stopped accepting physical states: stall_s={time.perf_counter() - progress} configured_stall_s={stall_window_s} future_done={future.done() if future else None} display={dict(r.display_status)}")
        await app.next_update_async()


def verify_files(manifest):
    files = json.loads(manifest.read_text())["files"]
    checked = []
    for row in files:
        path = Path(row["path"])
        actual = sha256(path)
        if actual != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"scientific output changed after persistence: {path}")
        checked.append({"path": str(path), "sha256": actual, "bytes": row["bytes"]})
    if not checked:
        raise RuntimeError("scientific capture manifest has no retained output files")
    return checked


async def verify(runtime, output, *, stall_window_s, mounted_paths=None):
    """Validate every requested real sensor plus the operator view without changing render fidelity."""
    r, output = runtime, Path(output)
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("capture motion validation requires the scheduled native application")
    if not np.isfinite(stall_window_s) or stall_window_s <= 0:
        raise ValueError("provide a positive stall window derived from the native baseline")
    if r.transition or r.tour or r.flyover or r.capture_hold or r.recorder.busy or r.recording.active:
        raise RuntimeError("settle native navigation and existing scientific work before capture validation")
    if not r.encounter.packet or r.encounter.packet["status"] != "running":
        raise RuntimeError("capture validation requires a real active running encounter with published mounted cameras")
    if not bool(knob("OBS_DISPLAY_POSE_ENABLED", 1)) or r.transport.rate <= 0:
        raise RuntimeError("capture validation requires enabled display buffering and forward physical playback")
    available = tuple(r.encounter.receipt["cameras"])
    selected = available if mounted_paths is None else tuple(str(path) for path in mounted_paths)
    if not selected or len(set(selected)) != len(selected) or any(path not in available for path in selected):
        raise ValueError("select at least one unique published mounted camera from the active encounter")
    if output.exists():
        raise FileExistsError(f"retain the prior validation receipt and select a new output: {output}")
    source = Path(__file__).resolve()
    result = {"schema": "observatory-motion-capture-validation-v1", "utc": utc(), "status": "running", "identity": r.identity(),
              "validator": {"path": str(source), "sha256": sha256(source)}, "job_id": os.environ["SLURM_JOB_ID"],
              "stall_window_s": stall_window_s, "mounted_cameras": list(selected), "captures": [],
              "qualification": "capture pose and output correspondence; visual temporal-history review remains a separate gate"}
    initial_playing, succeeded = r.playing, False
    try:
        atomic_json(output, result)
        for camera_path in (None, *selected):
            print(f"Capture motion validation waiting for accepted buffered playback camera={camera_path or r.camera.GetPath()} rate={r.transport.rate}", flush=True)
            before = await delayed_boundary(r, stall_window_s)
            authoritative = physical_metadata(r.snapshot)
            accepted_packet = serializable(r.encounter.packet)
            action = r.recorder.start(camera_path=camera_path)
            barrier = {"presentation": dict(r.display_status), "authoritative_snapshot": r.display_snapshot is r.snapshot,
                       "authoritative_packet": r.display_packet is r.encounter.packet}
            try:
                barrier["camera"] = serializable(camera_sample(r, camera_path))
            except Exception as exc:
                barrier["camera_error"] = f"{type(exc).__name__}: {exc}"
            capture = await action.future
            directory = Path(capture["directory"])
            metadata = json.loads((directory / "state.json").read_text())
            manifest = Path(capture["manifest"])
            retained = await asyncio.to_thread(verify_files, manifest)
            sample = metadata["camera"]
            matching_fields = ("eye_eclipj2000_m", "camera_to_eclipj2000", "resolution", "focal_length_usd", "horizontal_aperture_usd", "vertical_aperture_usd")
            checks = {"delayed_pose_exercised": before["presentation"]["epoch_age_s"] > 0.0,
                      "barrier_snapshot_authoritative": barrier["authoritative_snapshot"],
                      "barrier_packet_authoritative": barrier["authoritative_packet"],
                      "barrier_not_interpolated": not barrier["presentation"].get("presentation_only", False),
                      "captured_physical_state_exact": fingerprint(metadata["snapshot"]) == fingerprint(authoritative),
                      "accepted_physical_state_unchanged": fingerprint(physical_metadata(r.snapshot)) == fingerprint(authoritative),
                      "accepted_inspector_unchanged": fingerprint(r.encounter.packet) == fingerprint(accepted_packet),
                      "authoritative_camera_and_fidelity": all(sample[key] == barrier.get("camera", {}).get(key) for key in matching_fields),
                      "capture_epoch_authoritative": metadata["state"]["presentation"]["display_et"] == authoritative["et"],
                      "capture_presentation_authoritative": not metadata["state"]["presentation"].get("presentation_only", False),
                      "capture_holds_released": r.capture_hold is None and not r.recorder.busy}
            native = metadata.get("native_annotation_exclusion")
            after_native = native_evidence(r)
            checks["native_annotations_excluded"] = native is None or bool(native["suspended"] and native["lines"] == 0 and native["actual_lines"] == 0)
            checks["native_hold_restored"] = after_native is None or after_native["suspension_depth"] == before["native_annotations"]["suspension_depth"]
            if camera_path is not None:
                checks["mounted_epoch_authoritative"] = sample["composite_epoch"]["et"] == authoritative["et"]
                checks["mounted_inspector_exact"] = fingerprint(sample["inspector_packet"]) == fingerprint(accepted_packet)
            row = {"camera_path": camera_path, "before": before, "barrier": barrier, "checks": checks,
                   "after_native_annotations": after_native, "capture": capture, "manifest_sha256": sha256(manifest), "retained_outputs": retained,
                   "passed": all(checks.values())}
            result["captures"].append(row)
            atomic_json(output, result)
            print(f"Capture motion validation camera={sample['path']} passed={row['passed']} epoch={authoritative['et']} retained_outputs={len(retained)} manifest={manifest}", flush=True)
            if not row["passed"]:
                raise RuntimeError(f"capture boundary validation failed: {[name for name, passed in checks.items() if not passed]}")
        succeeded = True
        result.update(status="passed", passed=True)
    except BaseException as exc:
        result.update(status="failed", passed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if initial_playing and succeeded:
            r.play()
        else:
            r.pause()
        result["finished_utc"] = utc()
        result["restored_playing"] = r.playing
        atomic_json(output, result)
    return result
