#!/usr/bin/env python3
"""Produce one demo film end to end on a warm seat: build the frame manifest, run the in-seat deterministic capture with a stall window, composite the overlays from the receipts, encode, and write the acceptance record."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dtlib import demofilm, seatcontrol  # noqa: E402


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def coverage_from_data(data_dir: Path) -> dict[str, tuple[str, str]]:
    """Each craft's demo coverage is what its overview stage encodes (the flight stage shares the grid), not the full source table."""
    from pxr import Usd
    out = {}
    for craft in ("JWST", "Roman"):
        stage = Usd.Stage.Open(str(data_dir / f"overview_{craft.lower()}.usda"))
        world = stage.GetPrimAtPath("/World")
        out[craft] = (demofilm.tdb_from_jd(float(world.GetAttribute("astro:jdTdbFirst").Get())), demofilm.tdb_from_jd(float(world.GetAttribute("astro:jdTdbLast").Get())))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("film", choices=["jwst_flight_replay", "roman_flight_replay", "jwst_flight_epoch", "roman_flight_epoch", "dual_observatory", "pilot_clip"])
    parser.add_argument("--seat", default=knob("DT_SEAT", "spare"))
    parser.add_argument("--data-dir", default=knob("DT_DEMO_DATA_DIR", "/data/scratch/ov-pool/demo_data"))
    parser.add_argument("--stage-root", default=knob("DT_FLIGHT_STAGE_ROOT", "/data/shared/assets/digital_twin/flight_stages/versions/v6"))
    parser.add_argument("--epoch-tdb", default=knob("DT_DEMO_EPOCH_TDB", "2026-09-10 00:00:00"))
    parser.add_argument("--fps", type=int, default=int(knob("DT_FILM_FPS", "30")))
    parser.add_argument("--width", type=int, default=int(knob("DT_FILM_WIDTH", "1920")))
    parser.add_argument("--height", type=int, default=int(knob("DT_FILM_HEIGHT", "1080")))
    parser.add_argument("--rt-subframes", type=int, default=int(knob("DT_CAPTURE_RT_SUBFRAMES", "8")))
    parser.add_argument("--out-root", default=knob("DT_FILM_OUT_ROOT", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{os.environ.get('USER', 'apmc5')}/digital_twin/demo_films"))
    parser.add_argument("--pilot-history", default=knob("DT_PILOT_HISTORY_JSON", ""), help="recorded Live Maneuver history for the epoch films' maneuver chapter; absent means the chapter is rendered as the held epoch and marked pending")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip capture when frames and receipts already exist")
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    data_dir, stage_root = Path(args.data_dir), Path(args.stage_root)
    out_dir = Path(args.out_root) / args.film / stamp
    frames_dir = out_dir / "frames"
    delivery_dir = out_dir / "delivery"
    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = coverage_from_data(data_dir)
    plans = demofilm.shot_plans(epoch_tdb=args.epoch_tdb, coverage=coverage, overview_dir=data_dir, stage_root=stage_root)
    if args.film == "pilot_clip":
        base = plans["jwst_flight_replay"]
        shots = [demofilm.Shot("pilot: orbit oblique advancing", 4, base[1].kind, "orbit_oblique", coverage["JWST"][0], coverage["JWST"][1], "JWST", "overview", overlay={"labels": True, "scale": True}), demofilm.Shot("pilot: sunward three quarter", 4, base[5].kind, "sunward_three_quarter", args.epoch_tdb, demofilm.tdb_from_jd(demofilm.jd_from_tdb(args.epoch_tdb) + 2.0), "JWST", "sunward", overlay={"inset": True, "arrows": True}), demofilm.Shot("pilot: optics dark side", 4, base[7].kind, "optics_three_quarter", args.epoch_tdb, None, "JWST", "dark_side", overlay={"inset": True, "arrows": True})]
    else:
        shots = plans[args.film]
    manifest = demofilm.build_manifest(args.film, shots, fps=args.fps, width=args.width, height=args.height, rt_subframes=args.rt_subframes, out_dir=frames_dir, data_dir=data_dir)
    maneuver_pending = False
    for row in manifest["frames"]:
        if row["overlay"].get("maneuver"):
            if args.pilot_history:
                row["pilot_history"] = args.pilot_history
                row["pilot_fraction"] = row["shot_frame"] / max(row["shot_frames"] - 1, 1)
            else:
                maneuver_pending = True
                row["overlay"] = {**row["overlay"], "pending": True}
    manifest["maneuver_chapter"] = "recorded branch from " + args.pilot_history if args.pilot_history else ("pending: no recorded branch supplied, rendered as the held epoch" if maneuver_pending else "not part of this film")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"[FILM manifest] {args.film} frames={manifest['frame_count']} duration_s={manifest['duration_s']:.1f} shots={len(shots)} out={out_dir} maneuver={manifest['maneuver_chapter'][:60]}", flush=True)
    if args.manifest_only:
        return 0
    lease = seatcontrol.checkout_seat(args.seat)
    if not lease.get("ok"):
        print(f"seat {args.seat} refused: {lease.get('detail')}")
        return 2
    client = seatcontrol.SeatClient.for_seat(args.seat)
    receipts_path = frames_dir / "receipts.jsonl"
    if not (args.resume and receipts_path.exists()):
        frames_dir.mkdir(parents=True, exist_ok=True)
        client.call("jwst.director.configure", {"data_dir": str(data_dir)})
        started = client.call("jwst.director.capture", {"manifest": str(manifest_path), "out_dir": str(frames_dir)})
        print(f"[FILM capture] scheduled={started.get('scheduled')} manifest={manifest_path}", flush=True)
        stall_s = float(knob("DT_CAPTURE_STALL_S", "600"))
        poll_s = float(knob("DT_CAPTURE_POLL_S", "10"))
        last_frame, last_change, t0 = -1, time.time(), time.time()
        while True:
            time.sleep(poll_s)
            status = client.call("jwst.director.capture", {"status": True})
            frame = int(status.get("frame", 0))
            if frame != last_frame:
                last_frame, last_change = frame, time.time()
                elapsed = time.time() - t0
                rate = frame / elapsed if elapsed > 0 else 0.0
                print(f"[FILM capture] frame={frame}/{manifest['frame_count']} elapsed_s={elapsed:.0f} s_per_frame={(elapsed / frame) if frame else 0.0:.2f} eta_s={((manifest['frame_count'] - frame) / rate) if rate else 0.0:.0f} phase={status.get('phase')}", flush=True)
            if status.get("phase") in ("done", "done_with_failures", "failed"):
                print(f"[FILM capture done] phase={status.get('phase')} frames={frame} failed={status.get('failed')} error={status.get('error', 'none')}", flush=True)
                if status.get("phase") == "failed":
                    return 1
                break
            if time.time() - last_change > stall_s:
                print(f"[FILM capture stall] no new frame for {stall_s:.0f}s at frame {frame}; last status {status}", flush=True)
                return 1
    receipts = [json.loads(line) for line in receipts_path.read_text().splitlines() if line.strip()]
    by_index = {r["index"]: r for r in receipts}
    trails = {craft: demofilm.trail_for(data_dir, craft) for craft in ("JWST", "Roman")}
    composited = 0
    t1 = time.time()
    for row in manifest["frames"]:
        receipt = by_index.get(row["index"])
        clean = frames_dir / f"frame_{row['index']:06d}.png"
        if receipt is None or not clean.exists():
            continue
        trail = trails.get(row["focus"])
        current = None
        if trail is not None:
            k = int(np.argmin(np.abs(trail[:, 0] - row["jd_tdb"])))
            current = (float(trail[k, 1]), float(trail[k, 2]))
        demofilm.composite_frame(clean, receipt, row, delivery_dir / f"frame_{row['index']:06d}.png", trail_xy_km=trail[:, 1:3] if trail is not None else None, trail_current_km=current, film_name=args.film)
        composited += 1
        if composited % 200 == 0:
            print(f"[FILM composite] {composited}/{manifest['frame_count']} elapsed_s={time.time() - t1:.0f}", flush=True)
    indices = sorted(int(p.stem.split("_")[1]) for p in delivery_dir.glob("frame_*.png"))
    gap_free = indices == list(range(len(indices)))
    clock_ok = all(r.get("clock_unchanged") for r in receipts)
    encoded = demofilm.encode(delivery_dir, "frame_%06d.png", out_dir / f"{args.film}_demo.mp4", fps=args.fps, crf=int(knob("DT_FILM_CRF", "18")), preset=knob("DT_FILM_X264_PRESET", "slow"))
    acceptance = {"film": args.film, "manifest": str(manifest_path), "frames_expected": manifest["frame_count"], "frames_captured": len(receipts), "frames_delivered": len(indices), "gap_free": gap_free, "clock_unchanged_all": clock_ok, "receipts": str(receipts_path), "encoded": encoded, "duration_expected_s": manifest["duration_s"], "resolution": [args.width, args.height], "maneuver_chapter": manifest["maneuver_chapter"], "capture_s_per_frame": float(np.mean([r["elapsed_ms"] for r in receipts]) / 1000.0) if receipts else None, "green": gap_free and clock_ok and len(indices) == manifest["frame_count"]}
    (out_dir / "acceptance.json").write_text(json.dumps(acceptance, indent=1, default=str))
    print(f"[FILM done] {args.film} green={acceptance['green']} frames={len(indices)}/{manifest['frame_count']} gap_free={gap_free} clock_ok={clock_ok} s_per_frame={acceptance['capture_s_per_frame']} mp4={encoded['file']} {encoded.get('width')}x{encoded.get('height')} nb_frames={encoded.get('nb_frames')} duration={encoded.get('duration')}", flush=True)
    client.close()
    return 0 if acceptance["green"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
