"""Deterministic frame capture inside the seat: one manifest row per frame, the mission clock and timeline frozen while the renderer settles, a receipt per frame proving no time advanced."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from pathlib import Path

import carb
import omni.kit.app
import omni.timeline


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _camera_pose(d) -> dict:
    """World matrix and intrinsics of the camera the frame was rendered through, so the compositor can project overlays."""
    import omni.usd
    from pxr import Usd, UsdGeom
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(d.camera_path) if d.camera_path else None
    if not prim:
        return {}
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode(d.timeline.get_current_time() * d.tcps))
    camera = UsdGeom.Camera(prim)
    return {"world_matrix_rows": [[float(matrix[i][j]) for j in range(4)] for i in range(4)], "focal_length": float(camera.GetFocalLengthAttr().Get() or 0.0), "horizontal_aperture": float(camera.GetHorizontalApertureAttr().Get() or 0.0), "vertical_aperture": float(camera.GetVerticalApertureAttr().Get() or 0.0), "path": d.camera_path}


async def _run(d, manifest_path: Path, params: dict) -> None:
    import omni.replicator.core as rep
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    from . import rehearse

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["frames"]
    out_dir = Path(params.get("out_dir") or manifest.get("out_dir") or (manifest_path.parent / "frames"))
    out_dir.mkdir(parents=True, exist_ok=True)
    width = int(params.get("width") or manifest.get("width") or knob("DT_CAPTURE_WIDTH", "1920"))
    height = int(params.get("height") or manifest.get("height") or knob("DT_CAPTURE_HEIGHT", "1080"))
    subframes = int(params.get("rt_subframes") or manifest.get("rt_subframes") or knob("DT_CAPTURE_RT_SUBFRAMES", "8"))
    settle_frames = int(params.get("settle_frames") or manifest.get("settle_frames") or knob("DT_CAPTURE_SETTLE_FRAMES", "2"))
    start_index = int(params.get("start_index") or 0)
    receipts_path = out_dir / "receipts.jsonl"
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    d.playing = False
    rep.orchestrator.set_capture_on_play(False)
    viewport = get_active_viewport()
    viewport.resolution = (width, height)
    d.set_viewport_options(grid=False, gizmos=False)
    d.capture = {"manifest": str(manifest_path), "phase": "running", "frame": start_index, "frames": len(rows), "out_dir": str(out_dir), "started": time.time(), "failed": 0}
    carb.log_warn(f"[dt.demo.director] capture start manifest={manifest_path} frames={len(rows)} out={out_dir} {width}x{height} subframes={subframes}")
    current_stage = None
    try:
        with receipts_path.open("a") as receipts:
            for index in range(start_index, len(rows)):
                row = rows[index]
                t0 = time.time()
                stage_path = row.get("stage")
                if stage_path and stage_path != current_stage:
                    rehearse._open(Path(stage_path))
                    current_stage = stage_path
                    for _ in range(max(settle_frames, 2)):
                        await app.next_update_async()
                if row.get("data_dir"):
                    d.data_dir = Path(row["data_dir"])
                if row.get("focus"):
                    d.focus = row["focus"]
                d.seek(jd=float(row["jd_tdb"]))
                if row.get("exposure"):
                    d.set_exposure(row["exposure"])
                if row.get("pilot_history"):
                    from . import pilot as pilot_module
                    if d.pilot is None:
                        pilot_module.command(d, {"action": "arm"})
                        timeline.pause()
                    receipt_pilot = pilot_module.command(d, {"action": "pose_from_history", "path": row["pilot_history"], "fraction": float(row.get("pilot_fraction", 0.0))})
                elif d.pilot is not None and not row.get("pilot_history"):
                    from . import pilot as pilot_module
                    pilot_module.command(d, {"action": "release"})
                    receipt_pilot = None
                else:
                    receipt_pilot = None
                if row.get("preset"):
                    if row["preset"] == "body_inspection":
                        d.inspection_azimuth_deg = float(row.get("inspection_azimuth_deg", 0.0))
                    d.set_preset(row["preset"])
                for _ in range(settle_frames):
                    await app.next_update_async()
                # the clock is read once the seek has been applied, so the receipt compares the frozen state
                jd_before = d.jd
                t_before = timeline.get_current_time()
                await rep.orchestrator.step_async(delta_time=0.0, pause_timeline=True, rt_subframes=subframes)
                filename = out_dir / f"frame_{index:06d}.png"
                capture_viewport_to_file(viewport, str(filename))
                await app.next_update_async()
                jd_after, t_after = d.jd, timeline.get_current_time()
                ok = jd_after == jd_before and abs(t_after - t_before) < 1e-9
                snapshot = d.telemetry_snapshot()
                receipt = {"index": index, "file": filename.name, "jd_tdb": jd_before, "epoch_tdb": d._tdb_string_from_jd(jd_before), "stage": current_stage, "kind": d.kind, "mode": d.mode, "preset": row.get("preset"), "camera": d.camera_path, "camera_pose": _camera_pose(d), "focus": d.focus, "timeline_before_s": t_before, "timeline_after_s": t_after, "clock_unchanged": ok, "rt_subframes": subframes, "resolution": [width, height], "exposure": d.read_exposure(), "rate_label": row.get("rate_label") or snapshot.get("rate"), "elapsed_ms": int((time.time() - t0) * 1000), "telemetry": snapshot["crafts"].get(d.focus, {}).get("telemetry", {}), "state": snapshot["crafts"].get(d.focus, {}).get("state", {}), "dual": snapshot.get("dual", {}), "provenance": {k: snapshot["crafts"].get(d.focus, {}).get(k) for k in ("attitude_kind", "trajectory_kind", "alignment")}, "overlay": row.get("overlay", {}), "pilot": receipt_pilot}
                receipts.write(json.dumps(receipt, default=str) + "\n")
                receipts.flush()
                d.capture["frame"] = index + 1
                if not ok:
                    d.capture["failed"] += 1
                    carb.log_error(f"[dt.demo.director] capture frame {index}: physical time advanced during capture")
                if index % 25 == 0:
                    carb.log_warn(f"[dt.demo.director] capture frame {index}/{len(rows)} elapsed_ms={receipt['elapsed_ms']} epoch={receipt['epoch_tdb']} preset={row.get('preset')}")
        d.capture["phase"] = "done" if d.capture["failed"] == 0 else "done_with_failures"
    except Exception as exc:
        d.capture["phase"] = "failed"
        d.capture["error"] = f"{type(exc).__name__}: {exc}"
        d.last_error = d.capture["error"]
        carb.log_error(f"[dt.demo.director] capture failed: {exc}")
    finally:
        d.capture["ended"] = time.time()
        with contextlib.suppress(Exception):
            await rep.orchestrator.wait_until_complete_async()
        timeline.pause()
        d.playing = False


def start(d, params: dict) -> dict:
    """Schedule a manifest capture; progress is read back through jwst.director.state (capture field)."""
    if params.get("status"):
        return getattr(d, "capture", {"phase": "idle"})
    manifest = Path(str(params.get("manifest") or ""))
    if not manifest.is_file():
        raise ValueError(f"manifest not found: {manifest}")
    current = getattr(d, "capture", None)
    if current and current.get("phase") == "running":
        raise RuntimeError(f"a capture is already running: frame {current['frame']}/{current['frames']}")
    asyncio.ensure_future(_run(d, manifest, params))
    return {"scheduled": True, "manifest": str(manifest)}
