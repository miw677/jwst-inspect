#!/usr/bin/env python
"""Export a time-sampled clip from a flight stage through a persistent Replicator render product on a mounted camera.

One Kit session: open the replay stage, attach one render product to the named camera prim, and step the timeline
across the requested time codes with a Replicator writer capturing every frame. The writer is the Cosmos writer when
the pinned image registers one, otherwise the basic writer, and the report records which was live; frames then ride
with a metadata JSON carrying the stage identity, camera, time-code map, and writer configuration.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import os
import sys
import time
from pathlib import Path
from typing import Any

from programs import kit_app
from programs.scripted_episode import sha256_file, write_json

REPORT_SCHEMA = "clip_export_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True, help="time-sampled flight stage")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--camera", required=True, help="camera prim path authored in the stage")
    parser.add_argument("--frames", type=int, default=int(os.environ.get("DT_CLIP_FRAMES", "48")))
    parser.add_argument("--start-timecode", type=float, default=float(os.environ.get("DT_CLIP_START_TIMECODE", "0.0")))
    parser.add_argument("--timecode-stride", type=float, default=float(os.environ.get("DT_CLIP_TIMECODE_STRIDE", "1.0")))
    parser.add_argument("--width", type=int, default=int(os.environ.get("DT_CLIP_WIDTH", "1280")))
    parser.add_argument("--height", type=int, default=int(os.environ.get("DT_CLIP_HEIGHT", "720")))
    parser.add_argument("--rt-subframes", type=int, default=int(os.environ.get("DT_CLIP_RT_SUBFRAMES", "32")), help="path-traced accumulation subframes per captured frame")
    parser.add_argument("--writer", default=os.environ.get("DT_CLIP_WRITER", "auto"), help="auto probes CosmosWriter then falls back to BasicWriter; a name forces that writer")
    parser.add_argument("--executed-by", default=getpass.getuser())
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    if not args.scene.is_file():
        raise FileNotFoundError(f"scene {args.scene} does not exist")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CLIP start] scene={args.scene.name} camera={args.camera} frames={args.frames} stride={args.timecode_stride} px={args.width}x{args.height} subframes={args.rt_subframes}", flush=True)

    contract = kit_app.load_contract(args.contract)
    app, startup = kit_app.start(contract, "clip_export", require_extra=("omni.replicator.core",))
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "executed_by": args.executed_by,
        "executed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scene": str(args.scene),
        "scene_sha256": sha256_file(args.scene),
        "startup": {"startup_s": startup["startup_s"], "required": startup["required"]},
        "cli": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "status": "FAILED",
    }
    try:
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd

        context = omni.usd.get_context()
        opened = context.open_stage(str(args.scene))
        if not opened:
            raise RuntimeError(f"open_stage refused {args.scene}")
        stage = context.get_stage()
        camera_prim = stage.GetPrimAtPath(args.camera)
        if not camera_prim or camera_prim.GetTypeName() != "Camera":
            raise RuntimeError(f"no Camera prim at {args.camera}; the flight stage must author mounted cameras")

        registry_names = sorted(rep.WriterRegistry.get_writers().keys()) if hasattr(rep.WriterRegistry, "get_writers") else []
        chosen = args.writer
        if chosen == "auto":
            chosen = "CosmosWriter" if "CosmosWriter" in registry_names else "BasicWriter"
        report["writer_registry"] = registry_names[:80]
        report["writer"] = chosen
        print(f"[CLIP writer] chosen={chosen} registry_count={len(registry_names)} cosmos_available={'CosmosWriter' in registry_names}", flush=True)

        render_product = rep.create.render_product(args.camera, (args.width, args.height))
        writer = rep.WriterRegistry.get(chosen)
        if chosen == "BasicWriter":
            writer.initialize(output_dir=str(frames_dir), rgb=True)
        else:
            writer.initialize(output_dir=str(frames_dir))
        writer.attach([render_product])

        timeline = omni.timeline.get_timeline_interface()
        timecodes_per_second = float(stage.GetTimeCodesPerSecond() or 24.0)
        frame_map = []
        capture_started = time.perf_counter()
        for index in range(args.frames):
            timecode = args.start_timecode + index * args.timecode_stride
            timeline.set_current_time(timecode / timecodes_per_second)
            rep.orchestrator.step(rt_subframes=args.rt_subframes, pause_timeline=True)
            frame_map.append({"frame": index, "timecode": timecode, "time_s": timecode / timecodes_per_second})
            if index % 8 == 0 or index == args.frames - 1:
                print(f"[CLIP frame] {index + 1}/{args.frames} timecode={timecode} elapsed_s={time.perf_counter() - capture_started:.1f}", flush=True)
        rep.orchestrator.wait_until_complete()
        writer.detach()

        produced = sorted(str(p.relative_to(args.out_dir)) for p in frames_dir.rglob("*") if p.is_file())
        if not produced:
            raise RuntimeError("the writer produced no files; the render product or writer configuration is wrong")
        report["frames"] = {"requested": args.frames, "produced_files": len(produced), "first": produced[0], "last": produced[-1]}
        report["frame_map"] = frame_map
        metadata = {
            "schema": "digital-twin-clip-metadata-v1",
            "scene": str(args.scene),
            "scene_sha256": report["scene_sha256"],
            "camera": args.camera,
            "camera_focal_mm": float(camera_prim.GetAttribute("focalLength").Get()),
            "camera_mounting": str(camera_prim.GetAttribute("camera:mounting").Get()),
            "writer": chosen,
            "resolution_px": [args.width, args.height],
            "rt_subframes": args.rt_subframes,
            "timecodes_per_second": timecodes_per_second,
            "frame_map": frame_map,
        }
        write_json(args.out_dir / "clip_metadata.json", metadata)
        report["metadata"] = str(args.out_dir / "clip_metadata.json")
        report["status"] = "MEASURED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[CLIP fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        write_json(args.report, report)
        kit_app.shutdown(app)
    print(f"[CLIP done] status={report['status']} writer={report.get('writer')} files={report.get('frames', {}).get('produced_files', 0)} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
