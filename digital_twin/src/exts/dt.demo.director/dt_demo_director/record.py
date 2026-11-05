"""Record a director show as it plays: every presentation frame captured with a receipt of the numbers behind it.

The deterministic capture in capture.py steps mission time frame by frame from a manifest. Camera flights in the
true-scale scene run on the wall clock, so a show is recorded instead: the rehearsal script runs exactly as a viewer
sees it on the seat, and at the requested cadence the viewport is written to disk together with the telemetry
snapshot, camera pose, preset, flight state and rehearsal step of that instant. The host composites the overlay and
encodes (tools/make_show_film.py); the clean frames are never modified.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import carb

from . import rehearse
from .capture import _camera_pose


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


async def _run(d, params: dict) -> None:
    import omni.kit.app
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    script = str(params.get("script") or "")
    fps = float(params.get("fps") or knob("DT_RECORD_FPS", "24"))
    out_dir = Path(params.get("out_dir") or Path(knob("DT_RECORD_ROOT", "/data/scratch/ov-pool/recordings")) / f"{script}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    max_s = float(params.get("max_s") or knob("DT_RECORD_MAX_S", "900"))
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts = (out_dir / "receipts.jsonl").open("w")
    viewport = get_active_viewport()
    width, height = viewport.resolution
    app = omni.kit.app.get_app()
    rec = d.recording
    rec.update({"phase": "running", "script": script, "out_dir": str(out_dir), "fps": fps, "frames": 0, "started": time.time(), "resolution": [int(width), int(height)]})
    carb.log_warn(f"[dt.demo.director] record start script={script} fps={fps} out={out_dir} {width}x{height}")
    try:
        # start the show; it drives every camera flight, exposure and rate change on the main thread between frames
        plan = rehearse.start(d, script, {k: v for k, v in params.items() if k in ("scale",)})
        rec["plan"] = plan.get("plan") or plan.get("steps")
        t0 = time.time()
        next_t = t0
        index = 0
        period = 1.0 / fps
        while True:
            await app.next_update_async()
            now = time.time()
            status = getattr(d, "rehearsal", None) or {}
            if status.get("phase") in ("done", "failed") and now - t0 > 1.0:
                break
            if now - t0 > max_s:
                rec["note"] = f"stopped at max_s={max_s}"
                break
            if now < next_t:
                continue
            next_t += period
            if now - next_t > 2 * period:
                next_t = now + period  # fell behind: resume cadence from now rather than bursting
            filename = out_dir / f"frame_{index:06d}.png"
            capture_viewport_to_file(viewport, str(filename))
            snapshot = d.telemetry_snapshot()
            craft = snapshot["crafts"].get(d.focus, {})
            flight = d.truescale.flight if getattr(d, "truescale", None) is not None else None
            preset = d.preset
            receipt = {
                "index": index, "file": filename.name, "t_present_s": round(now - t0, 4), "jd_tdb": d.jd, "epoch_tdb": d._tdb_string_from_jd(d.jd),
                "stage": d.stage_path, "kind": d.kind, "mode": d.mode, "preset": preset, "camera": d.camera_path, "camera_pose": _camera_pose(d), "focus": d.focus,
                "shot": status.get("current") or script, "step": status.get("step"), "rate_label": snapshot.get("rate"), "playing": d.playing, "hold_epoch": d.hold_epoch,
                "flight": ({"to": flight["preset"], "elapsed_s": round(now - flight["t0"], 3), "duration_s": flight["duration"]} if flight else None),
                "resolution": [int(width), int(height)], "exposure": d.read_exposure(),
                "telemetry": craft.get("telemetry", {}), "state": craft.get("state", {}), "dual": snapshot.get("dual", {}),
                "provenance": {k: craft.get(k) for k in ("attitude_kind", "trajectory_kind", "alignment")},
                "presentation": (d.presentation if hasattr(d, "presentation") else {}),
                "pilot": d.pilot.state() if d.pilot is not None else None,
            }
            receipts.write(json.dumps(receipt, default=str) + "\n")
            index += 1
            rec["frames"] = index
        # let the last captures flush before declaring the recording complete
        for _ in range(int(fps) + 5):
            await app.next_update_async()
        rec.update({"phase": "done", "duration_s": round(time.time() - t0, 3), "ended": time.time(), "rehearsal": status.get("phase")})
        (out_dir / "recording.json").write_text(json.dumps({k: v for k, v in rec.items() if k != "plan"} | {"plan": rec.get("plan")}, indent=1, default=str))
        carb.log_warn(f"[dt.demo.director] record done frames={index} duration_s={rec['duration_s']} out={out_dir}")
    except Exception as exc:  # noqa: BLE001 - the recording reports its own failure
        rec.update({"phase": "failed", "error": repr(exc)})
        carb.log_error(f"[dt.demo.director] record failed: {exc!r}")
    finally:
        receipts.close()


def start(d, params: dict) -> dict:
    """Schedule a recording; progress is read back through jwst.director.state (recording block)."""
    current = getattr(d, "recording", None)
    if current and current.get("phase") == "running":
        raise RuntimeError(f"recording {current['script']} is still running at frame {current['frames']}")
    rehearsal = getattr(d, "rehearsal", None)
    if rehearsal and rehearsal.get("phase") == "running":
        raise RuntimeError(f"rehearsal {rehearsal['script']} is still running; a recording starts its own show")
    d.recording = {"phase": "scheduled", "script": params.get("script")}
    asyncio.ensure_future(_run(d, params))
    return dict(d.recording)
