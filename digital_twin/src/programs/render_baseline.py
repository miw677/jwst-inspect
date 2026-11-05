#!/usr/bin/env python
"""Measure render throughput on a stage at a fixed configuration and write the sidecar the number is cited from.

Runs inside the pinned Isaac Sim container as a job step of an allocation that already exists. Device memory is
sampled per frame through programs.devicemem (NVML by device UUID, else nvidia-smi) and reported with its
attribution; when no backend can read the card the sidecar says so instead of carrying a number.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from programs import nvtxranges
from programs.devicemem import MemoryTracker
from programs.kit_app import load_contract, render_iterations_for, shutdown, start


def measure(
    stage_path: Path,
    *,
    frames: int,
    total_spp: int,
    width: int,
    height: int,
    contract: dict[str, Any],
    warmup: int,
    out_path: Path,
    memory_probe: str = "auto",
) -> dict[str, Any]:
    """Render a fixed number of frames and return per-frame timings with the peak memory observed."""
    started_all = time.perf_counter()
    app, kit_report = start(contract, tag="render_baseline")
    tracker = MemoryTracker(memory_probe)
    baseline = tracker.baseline()
    print(f"[RENDER memory] source={baseline['source']} measured={baseline['measured']} device_used_mib={baseline['device_used_mib']} error={baseline['error']}", flush=True)

    import omni.replicator.core as rep
    import omni.usd
    from pxr import UsdGeom

    with nvtxranges.annotate("stage_load"):
        omni.usd.get_context().open_stage(str(stage_path))
        for _ in range(int(contract.get("stage_settle_updates", 60))):
            app.update()

    stage = omni.usd.get_context().get_stage()
    cameras = [p for p in stage.Traverse() if UsdGeom.Camera(p)]
    if not cameras:
        raise RuntimeError(f"stage {stage_path} carries no camera to measure through")
    source_camera = cameras[0]
    camera = str(source_camera.GetPath())
    # The measurement camera is authored unposed and posed after the render product exists: the colour pass wakes on the
    # first camera transform change, so a product created on an already-posed camera renders black colour buffers.
    measure_camera = UsdGeom.Camera.Define(stage, "/World/DtBaselineCamera")
    measure_camera.GetFocalLengthAttr().Set(UsdGeom.Camera(source_camera).GetFocalLengthAttr().Get())
    measure_camera.GetHorizontalApertureAttr().Set(UsdGeom.Camera(source_camera).GetHorizontalApertureAttr().Get())
    xformable = UsdGeom.Xformable(measure_camera.GetPrim())
    xformable.ClearXformOpOrder()
    pose_op = xformable.AddTransformOp()
    with nvtxranges.annotate("render_product_create"):
        render_product = rep.create.render_product(str(measure_camera.GetPath()), (width, height))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([render_product])
    rep.orchestrator.step(rt_subframes=1)
    pose_op.Set(UsdGeom.Xformable(source_camera).ComputeLocalToWorldTransform(0.0))

    iterations = render_iterations_for(total_spp)
    timings: list[float] = []
    nonzero_frames = 0
    maximum_warmup = int(os.environ.get("DT_RENDER_BASELINE_WARMUP_MAX_FRAMES", "16"))
    if maximum_warmup < warmup:
        raise ValueError(f"render baseline warm-up maximum {maximum_warmup} is below the configured minimum {warmup}")

    warmup_rendered = False
    warmup_frames = 0
    for frame in range(maximum_warmup):
        started = time.perf_counter()
        with nvtxranges.annotate("rtx_render"):
            for _ in range(iterations):
                rep.orchestrator.step(rt_subframes=1)
        with nvtxranges.annotate("gpu_to_cpu"):
            data = annotator.get_data()
        elapsed = time.perf_counter() - started
        pixels = int(getattr(data, "size", 0))
        rendered = bool(pixels) and bool(data.any())
        nonzero_frames += int(rendered)
        warmup_frames += 1
        sample = tracker.sample(f"frame_{frame + 1}")
        used = sample["device_used_mib"]
        used_text = f"{used:,.0f}" if used is not None else "unmeasured"
        print(f"[RENDER step] phase=warmup frame={frame + 1}/{maximum_warmup} s_per_frame={elapsed:,.3f} pixels={pixels:,} rendered={rendered} device_used_mib={used_text}", flush=True)
        if warmup_frames >= warmup and rendered:
            warmup_rendered = True
            break
    if not warmup_rendered:
        raise RuntimeError(f"annotator produced no nonzero frame after {warmup_frames}/{maximum_warmup} warm-up frames")

    for frame in range(frames):
        started = time.perf_counter()
        with nvtxranges.annotate("rtx_render"):
            for _ in range(iterations):
                rep.orchestrator.step(rt_subframes=1)
        with nvtxranges.annotate("gpu_to_cpu"):
            data = annotator.get_data()
        elapsed = time.perf_counter() - started
        pixels = int(getattr(data, "size", 0))
        rendered = bool(pixels) and bool(data.any())
        nonzero_frames += int(rendered)
        timings.append(elapsed)
        sample = tracker.sample(f"frame_{warmup_frames + frame + 1}")
        used = sample["device_used_mib"]
        used_text = f"{used:,.0f}" if used is not None else "unmeasured"
        print(f"[RENDER step] phase=measure frame={frame + 1}/{frames} s_per_frame={elapsed:,.3f} pixels={pixels:,} rendered={rendered} device_used_mib={used_text}", flush=True)
        if not rendered:
            raise RuntimeError(f"measurement frame {frame + 1} is empty or all zero after {warmup_frames} warm-up frames")

    memory = tracker.peak()
    # peak_mib stays for readers of the older sidecar: -1 when unmeasured, never a fabricated zero.
    peak = float(memory["peak_device_used_mib"]) if memory["measured"] else -1.0
    ordered = sorted(timings)
    middle = len(ordered) // 2
    result = {
        "stage": str(stage_path),
        "camera": camera,
        "frames_measured": len(timings),
        "frames_warmup": warmup_frames,
        "frames_rendered_nonzero": nonzero_frames,
        "width": width,
        "height": height,
        "total_spp": total_spp,
        "iterations_per_frame": iterations,
        "s_per_frame_mean": sum(timings) / len(timings) if timings else -1.0,
        "s_per_frame_median": ordered[middle] if ordered else -1.0,
        "s_per_frame_min": ordered[0] if ordered else -1.0,
        "s_per_frame_max": ordered[-1] if ordered else -1.0,
        "per_frame_s": timings,
        "peak_mib": peak,
        "peak_measured": bool(memory["measured"]),
        "memory": memory,
        "memory_probe": memory_probe,
        "kit": kit_report,
        "nvtx": nvtxranges.summary(),
        "elapsed_s": round(time.perf_counter() - started_all, 3),
    }
    # Written before shutdown: Kit can exit during close with a zero status, and a sidecar written after that
    # point is lost along with the measurement it describes.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(out_path)
    print(f"[RENDER sidecar] path={out_path} frames={result['frames_measured']} elapsed_s={result['elapsed_s']:,.1f}", flush=True)

    shutdown(app)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="sidecar JSON the throughput number is cited from")
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--warmup-frames", type=int, default=1, help="frames rendered and discarded before timing starts")
    parser.add_argument("--total-spp", type=int, required=True, help="total samples per pixel, reached by repeating iterations")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--contract", type=Path, default=None, help="Kit application contract, defaults to the DT_KIT_CONTRACT path")
    parser.add_argument("--memory-probe", choices=("auto", "pynvml", "nvidia-smi", "none"), default="auto", help="device memory backend; none records the memory as unmeasured")
    args = parser.parse_args(argv)

    print(f"[RENDER start] stage={args.stage} frames={args.frames} warmup={args.warmup_frames} total_spp={args.total_spp} px={args.width}x{args.height}", flush=True)

    contract = load_contract(args.contract)
    result = measure(
        args.stage,
        frames=args.frames,
        total_spp=args.total_spp,
        width=args.width,
        height=args.height,
        contract=contract,
        warmup=args.warmup_frames,
        out_path=args.out,
        memory_probe=args.memory_probe,
    )

    print(
        f"[RENDER done] status=MEASURED s_per_frame_median={result['s_per_frame_median']:,.3f} "
        f"peak_mib={result['peak_mib']:,.0f} peak_measured={result['peak_measured']} frames={result['frames_measured']} out={args.out} elapsed_s={result['elapsed_s']:,.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
