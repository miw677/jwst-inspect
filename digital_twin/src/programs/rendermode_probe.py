#!/usr/bin/env python
"""Probe one render mode on the pinned build: whether the mode is honoured at startup, whether the path-tracing sample knobs move its output, and whether repeated identical frames accumulate.

Runs inside the pinned Isaac Sim container as a job step of an allocation that already exists. The probe states
what it observed and never what it expected: a mode the build silently replaces is recorded as replaced, and a
test whose setting path does not exist on this build is recorded as absent rather than passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from programs import nvtxranges
from programs.exposure import RENDERMODE_PATH, defaults_path
from programs.kit_app import load_contract, shutdown, start

# The sample controls the register names; a path this build does not carry is reported absent, never as a pass.
RT_MODE_ENABLED_PATH = "/persistent/rtx/modes/rt/enabled"
SPP_PATH = "/rtx/pathtracing/spp"
TOTAL_SPP_PATH = "/rtx/pathtracing/totalSpp"
# the other half of the path tracer's accumulation limit (capture_suite.accumulation_limit); read back, never written,
# so the ladder measures the same thing as the probes before it while the sidecar says what the limit held
CLAMP_SPP_PATH = "/rtx/pathtracing/clampSpp"


def _digest(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def _difference(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """Compare two frames as the probe reads them: identical bytes, and how far apart they are if not."""
    if first.shape != second.shape:
        return {"comparable": False, "reason": f"shapes differ, {first.shape} against {second.shape}"}
    left, right = first.astype(np.float64), second.astype(np.float64)
    delta = np.abs(left - right)
    return {
        "comparable": True,
        "identical_bytes": _digest(first) == _digest(second),
        "max_abs_difference": float(delta.max()),
        "mean_abs_difference": float(delta.mean()),
        "changed_pixel_fraction": float((delta.max(axis=-1) > 0).mean()) if delta.ndim == 3 else float((delta > 0).mean()),
    }


def probe(
    stage_path: Path,
    *,
    requested_mode: str,
    contract: dict[str, Any],
    width: int,
    height: int,
    spp_ladder: tuple[int, ...],
    repeats: int,
    warmup_steps: int,
    out_dir: Path,
    out_path: Path,
    require_honoured: bool = True,
) -> dict[str, Any]:
    """Start the app in the requested mode, then record the readback, the sample-knob response and the repeat behaviour."""
    started_all = time.perf_counter()
    # The rendermode expectation is dropped from the startup contract on purpose: a build that replaces the mode
    # is the finding this probe exists to record, and a raised startup error would leave nothing to measure.
    contract = dict(contract)
    declared_paths = {RENDERMODE_PATH, *(contract.get("launch_settings") or {})}
    contract["settings_expected"] = [entry for entry in contract.get("settings_expected", []) if entry["path"] not in declared_paths]
    app, kit_report = start(contract, tag=f"rendermode_probe_{requested_mode}")

    import carb.settings
    import omni.replicator.core as rep
    import omni.usd
    from pxr import UsdGeom

    settings = carb.settings.get_settings()
    honoured_mode = settings.get(RENDERMODE_PATH)
    defaults_mode = settings.get(defaults_path(RENDERMODE_PATH))
    print(f"[PROBE readback] requested={requested_mode} rtx={honoured_mode!r} rtx_defaults={defaults_mode!r} honoured={honoured_mode == requested_mode}", flush=True)
    observed = {RT_MODE_ENABLED_PATH: settings.get(RT_MODE_ENABLED_PATH)}
    print(f"[PROBE observed] path={RT_MODE_ENABLED_PATH} held={observed[RT_MODE_ENABLED_PATH]!r} present={observed[RT_MODE_ENABLED_PATH] is not None}", flush=True)
    launch_declared = dict(contract.get("launch_settings") or {})
    launch_readback = {path: settings.get(path) for path in launch_declared}
    for path, wanted in launch_declared.items():
        held = launch_readback[path]
        print(f"[PROBE launch setting] path={path} declared={wanted!r} held={held!r} present={held is not None} honoured={held == wanted}", flush=True)

    # The setting alone does not switch the renderer on this build: the director binds engine and mode to the
    # viewport's backing texture instead. What surface a headless render product offers is discovered here rather
    # than assumed, and every attempt records the name it called and what the setting read back afterwards.
    surfaces: dict[str, Any] = {"replicator_settings": [], "viewport": None, "render_product": []}
    try:
        surfaces["replicator_settings"] = sorted(name for name in dir(rep.settings) if not name.startswith("_"))
    except Exception as error:  # noqa: BLE001 - the absence of the surface is the finding
        surfaces["replicator_settings_error"] = repr(error)
    viewport = None
    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        surfaces["viewport"] = {"present": viewport is not None, "methods": sorted(n for n in dir(viewport) if not n.startswith("_"))[:60] if viewport is not None else []}
    except Exception as error:  # noqa: BLE001 - headless sessions may carry no viewport at all
        surfaces["viewport"] = {"present": False, "error": repr(error)}
    print(f"[PROBE surfaces] replicator_settings={len(surfaces['replicator_settings'])} viewport_present={bool(surfaces['viewport'] and surfaces['viewport'].get('present'))}", flush=True)

    # the settle updates render, so a mode's first-use shader compile can land here as well as in the first frame
    stage_load_started = time.perf_counter()
    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()
    stage_load_s = round(time.perf_counter() - stage_load_started, 3)
    print(f"[PROBE stage] path={stage_path} load_and_settle_s={stage_load_s:,.2f}", flush=True)

    stage = omni.usd.get_context().get_stage()
    cameras = [prim for prim in stage.Traverse() if UsdGeom.Camera(prim)]
    if not cameras:
        raise RuntimeError(f"stage {stage_path} carries no camera to probe through")
    camera = str(cameras[0].GetPath())
    render_product = rep.create.render_product(camera, (width, height))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach([render_product])
    out_dir.mkdir(parents=True, exist_ok=True)
    surfaces["render_product"] = sorted(name for name in dir(render_product) if not name.startswith("_"))

    # Bind the mode through whatever surface this build exposes, recording each attempt and the readback after it.
    bindings: list[dict[str, Any]] = []

    def attempt(name: str, call) -> None:
        record: dict[str, Any] = {"surface": name}
        try:
            call()
            record["called"] = True
        except Exception as error:  # noqa: BLE001 - a refusal is the measurement
            record["called"] = False
            record["error"] = repr(error)
        app.update()
        record["rendermode_after"] = settings.get(RENDERMODE_PATH)
        bindings.append(record)
        print(f"[PROBE bind] surface={name} called={record['called']} rendermode_after={record['rendermode_after']!r} error={record.get('error', 'none')}", flush=True)

    replicator_names = set(surfaces["replicator_settings"])
    if requested_mode == "PathTracing" and "set_render_pathtraced" in replicator_names:
        attempt("rep.settings.set_render_pathtraced", lambda: rep.settings.set_render_pathtraced())
    if requested_mode in ("RaytracedLighting", "RealTimePathTracing") and "set_render_rtx_realtime" in replicator_names:
        attempt("rep.settings.set_render_rtx_realtime", lambda: rep.settings.set_render_rtx_realtime())
    if viewport is not None and hasattr(viewport, "set_hd_engine"):
        attempt("viewport.set_hd_engine", lambda: viewport.set_hd_engine("rtx", requested_mode))
    if not bindings:
        print("[PROBE bind] no binding surface this build exposes matched the requested mode; the setting stands alone", flush=True)

    held_after_binding = settings.get(RENDERMODE_PATH)
    if require_honoured and held_after_binding != requested_mode:
        detail = {
            "schema": "rendermode_probe_refusal_v1",
            "requested_mode": requested_mode,
            "honoured_mode": honoured_mode,
            "rendermode_after_binding": held_after_binding,
            "defaults_branch_mode": defaults_mode,
            "launch_settings_declared": launch_declared,
            "launch_settings_readback": launch_readback,
            "observed_settings": observed,
            "binding_attempts": bindings,
            "surfaces": surfaces,
            "kit": kit_report,
            "stage_load_s": stage_load_s,
            "elapsed_s": round(time.perf_counter() - started_all, 3),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(detail, indent=2, default=str) + "\n", encoding="utf-8")
        shutdown(app)
        raise RuntimeError(
            f"render mode {requested_mode!r} is not held after startup and binding: /rtx/rendermode reads {held_after_binding!r}, "
            f"the defaults branch reads {defaults_mode!r}, launch settings {launch_declared} read back {launch_readback}, "
            f"and the binding surfaces tried were {[b['surface'] for b in bindings] or 'none'}; refusal written to {out_path}"
        )

    def render_once(label: str) -> tuple[np.ndarray, float]:
        started = time.perf_counter()
        with nvtxranges.annotate("rtx_render"):
            rep.orchestrator.step(rt_subframes=1)
        frame = np.array(annotator.get_data())
        elapsed = time.perf_counter() - started
        print(f"[PROBE frame] label={label} shape={frame.shape} nonzero={bool(frame.any())} s={elapsed:,.3f} sha={_digest(frame)[:12]}", flush=True)
        return frame, elapsed

    # the first frame of a mode on a fresh shader cache carries that mode's compile, so each warm-up frame is timed
    warmup_records = []
    for index in range(warmup_steps):
        _, elapsed = render_once(f"warmup_{index + 1}")
        warmup_records.append({"index": index + 1, "s_per_frame": round(elapsed, 4)})

    # The sample controls are read back before they are written, so a path this build does not carry is named.
    knob_state = {path: settings.get(path) for path in (SPP_PATH, TOTAL_SPP_PATH, CLAMP_SPP_PATH)}
    ladder: list[dict[str, Any]] = []
    frames: dict[int, np.ndarray] = {}
    for spp in spp_ladder:
        settings.set(SPP_PATH, int(spp))
        settings.set(defaults_path(SPP_PATH), int(spp))
        settings.set(TOTAL_SPP_PATH, int(spp))
        settings.set(defaults_path(TOTAL_SPP_PATH), int(spp))
        applied = {path: settings.get(path) for path in (SPP_PATH, TOTAL_SPP_PATH, CLAMP_SPP_PATH)}
        frame, elapsed = render_once(f"spp_{spp}")
        frames[spp] = frame
        path = out_dir / f"probe_spp_{spp:04d}.npy"
        np.save(path, frame)
        ladder.append({"spp_requested": int(spp), "applied": applied, "s_per_frame": round(elapsed, 4), "sha256": _digest(frame), "frame": path.name, "nonzero": bool(frame.any())})

    lowest, highest = min(spp_ladder), max(spp_ladder)
    sample_response = _difference(frames[lowest], frames[highest])
    sample_response.update({"lowest_spp": int(lowest), "highest_spp": int(highest), "knob_paths_present": {path: value is not None for path, value in knob_state.items()}, "knob_state_before": knob_state})

    repeat_records: list[dict[str, Any]] = []
    repeat_frames: list[np.ndarray] = []
    for index in range(repeats):
        frame, elapsed = render_once(f"repeat_{index + 1}")
        repeat_frames.append(frame)
        path = out_dir / f"probe_repeat_{index + 1:02d}.npy"
        np.save(path, frame)
        repeat_records.append({"index": index + 1, "s_per_frame": round(elapsed, 4), "sha256": _digest(frame), "frame": path.name})
    accumulation = [_difference(repeat_frames[0], frame) for frame in repeat_frames[1:]]

    result = {
        "schema": "rendermode_probe_v1",
        "requested_mode": requested_mode,
        "honoured_mode": honoured_mode,
        "defaults_branch_mode": defaults_mode,
        "mode_honoured": honoured_mode == requested_mode,
        "rendermode_after_binding": settings.get(RENDERMODE_PATH),
        "launch_settings_declared": launch_declared,
        "launch_settings_readback": launch_readback,
        "binding_attempts": bindings,
        "surfaces": surfaces,
        "stage": str(stage_path),
        "camera": camera,
        "width": width,
        "height": height,
        "warmup_steps": warmup_steps,
        "stage_load_s": stage_load_s,
        "warmup_frames": warmup_records,
        "launch_samples_per_pixel_per_frame": contract.get("samples_per_pixel_per_frame"),
        "sample_ladder": ladder,
        "sample_response": sample_response,
        "repeats": repeat_records,
        "repeat_differences": accumulation,
        "repeats_identical": all(entry.get("identical_bytes") for entry in accumulation) if accumulation else None,
        "kit": kit_report,
        "nvtx": nvtxranges.summary(),
        "elapsed_s": round(time.perf_counter() - started_all, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(out_path)
    print(f"[PROBE launch] samples_per_pixel_per_frame={contract.get('samples_per_pixel_per_frame')} median_s_per_frame={float(np.median([entry['s_per_frame'] for entry in ladder])):.4f}", flush=True)
    print(f"[PROBE sidecar] path={out_path} mode_honoured={result['mode_honoured']} sample_identical={sample_response.get('identical_bytes')} repeats_identical={result['repeats_identical']} elapsed_s={result['elapsed_s']:,.1f}", flush=True)

    shutdown(app)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="probe sidecar JSON the finding is cited from")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory the probe frames are retained in")
    parser.add_argument("--mode", required=True, help="render mode requested at startup, written to /rtx and /rtx-defaults by the contract")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--spp-ladder", required=True, help="comma-separated path-tracing sample counts the response test sweeps")
    parser.add_argument("--repeats", type=int, required=True, help="identical frames rendered back to back for the accumulation test")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--require-honoured", action=argparse.BooleanOptionalAction, default=True, help="refuse as soon as the requested mode is not held, instead of measuring a lane the build substituted")
    parser.add_argument("--contract", type=Path, default=None, help="Kit application contract, defaults to the DT_KIT_CONTRACT path")
    args = parser.parse_args(argv)

    ladder = tuple(int(part) for part in args.spp_ladder.split(",") if part)
    if len(ladder) < 2:
        raise ValueError(f"the sample response test needs at least two rungs, got {args.spp_ladder!r}")
    print(f"[PROBE start] stage={args.stage} mode={args.mode} px={args.width}x{args.height} ladder={ladder} repeats={args.repeats}", flush=True)
    result = probe(
        args.stage,
        requested_mode=args.mode,
        contract=load_contract(args.contract),
        width=args.width,
        height=args.height,
        spp_ladder=ladder,
        repeats=args.repeats,
        warmup_steps=args.warmup_steps,
        out_dir=args.out_dir,
        out_path=args.out,
        require_honoured=args.require_honoured,
    )
    print(
        f"[PROBE done] status=MEASURED requested={result['requested_mode']} honoured={result['honoured_mode']!r} "
        f"sample_knobs_moved_output={not result['sample_response'].get('identical_bytes')} repeats_identical={result['repeats_identical']} out={args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
