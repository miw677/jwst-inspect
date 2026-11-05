#!/usr/bin/env python3
"""Turn a recorded director show (jwst.director.record) into a delivery film: overlay composited from each frame's own receipt, then encoded."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import demofilm  # noqa: E402

CLOSE = ("sunward_three_quarter", "shield_edge", "optics_three_quarter", "orbital_follow", "body_inspection")


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


def overlay_for(receipt: dict, dual: bool) -> dict:
    """What the compositor draws for this frame: arrows and the orbit inset in close views, the separation line for dual films, a scale note while a flight crosses scales."""
    preset = receipt.get("preset") or ""
    flight = receipt.get("flight") or {}
    close = preset in CLOSE and not flight
    over = {"arrows": close, "inset": close, "dual": dual and close}
    if flight:
        over["transition"] = True
    if receipt.get("pilot") and (receipt.get("pilot") or {}).get("armed"):
        over["maneuver"] = True
    return over


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, help="directory written by jwst.director.record (frame_*.png, receipts.jsonl, recording.json)")
    parser.add_argument("--film", required=True, help="film name, e.g. truescale_jwst")
    parser.add_argument("--data-dir", default=knob("DT_DEMO_DATA_DIR", "/data/scratch/ov-pool/demo_data"))
    parser.add_argument("--out-root", default=knob("DT_FILM_OUT_ROOT", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{os.environ.get('USER', 'apmc5')}/digital_twin/films"))
    args = parser.parse_args()
    rec_dir = Path(args.recording)
    meta = json.loads((rec_dir / "recording.json").read_text())
    receipts = [json.loads(line) for line in (rec_dir / "receipts.jsonl").read_text().splitlines() if line.strip()]
    fps = int(round(float(meta.get("fps") or 24)))
    out_dir = Path(args.out_root) / f"{args.film}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    delivery = out_dir / "delivery"
    delivery.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    trails = {}
    for craft in ("JWST", "Roman"):
        with contextlib.suppress(FileNotFoundError):
            trails[craft] = demofilm.trail_for(data_dir, craft)
    crafts = sorted({r.get("focus") for r in receipts if r.get("focus")})
    dual = len(crafts) > 1
    print(f"[SHOW FILM] recording={rec_dir} frames={len(receipts)} fps={fps} duration_s={meta.get('duration_s')} crafts={crafts} out={out_dir}", flush=True)
    t0 = time.time()
    delivered = 0
    for receipt in receipts:
        clean = rec_dir / receipt["file"]
        if not clean.exists():
            continue
        row = {"index": receipt["index"], "shot": str(receipt.get("shot") or args.film), "preset": receipt.get("preset") or "orbit_oblique", "rate_label": receipt.get("rate_label") or "", "epoch_tdb": receipt.get("epoch_tdb"), "focus": receipt.get("focus"), "presentation_s": receipt.get("t_present_s", 0.0), "jd_tdb": receipt.get("jd_tdb"), "overlay": overlay_for(receipt, dual)}
        trail = trails.get(row["focus"])
        current = None
        if trail is not None and row["jd_tdb"] is not None:
            k = int(np.argmin(np.abs(trail[:, 0] - row["jd_tdb"])))
            current = (float(trail[k, 1]), float(trail[k, 2]))
        demofilm.composite_frame(clean, receipt, row, delivery / f"frame_{delivered:06d}.png", trail_xy_km=trail[:, 1:3] if trail is not None else None, trail_current_km=current, film_name=args.film)
        delivered += 1
        if delivered % 300 == 0:
            print(f"[SHOW FILM composite] {delivered}/{len(receipts)} elapsed_s={time.time() - t0:.0f}", flush=True)
    # the seat captures at whatever cadence the PNG writes allow; the delivery is resampled onto a constant frame rate from
    # each receipt's wall-clock stamp (nearest earlier frame), so mission time and flights play at the pace a viewer saw
    times = [float(r.get("t_present_s", 0.0)) for r in receipts[:delivered]]
    duration = float(meta.get("duration_s") or (times[-1] if times else 0.0))
    seq = out_dir / "sequence"
    seq.mkdir(exist_ok=True)
    j = 0
    total = int(round(duration * fps))
    for k in range(total):
        t = k / fps
        while j + 1 < len(times) and times[j + 1] <= t:
            j += 1
        src = delivery / f"frame_{j:06d}.png"
        dst = seq / f"frame_{k:06d}.png"
        if not dst.exists():
            os.link(src, dst)
    effective_fps = delivered / duration if duration else 0.0
    encoded = demofilm.encode(seq, "frame_%06d.png", out_dir / f"{args.film}_demo.mp4", fps=fps, crf=int(knob("DT_FILM_CRF", "18")), preset=knob("DT_FILM_X264_PRESET", "medium"))
    presets = sorted({r.get("preset") for r in receipts if r.get("preset")})
    acceptance = {"film": args.film, "recording": str(rec_dir), "script": meta.get("script"), "frames_recorded": len(receipts), "frames_delivered": delivered, "fps": fps, "capture_fps_effective": round(effective_fps, 2), "frames_encoded": total, "duration_s": meta.get("duration_s"), "presets_seen": presets, "flights": sum(1 for r in receipts if r.get("flight")), "kind": sorted({r.get("kind") for r in receipts}), "encoded": encoded, "rehearsal_phase": meta.get("rehearsal"), "green": delivered == len(receipts) and delivered > 0 and meta.get("rehearsal") == "done"}
    (out_dir / "acceptance.json").write_text(json.dumps(acceptance, indent=1, default=str))
    (out_dir / "receipts.jsonl").write_bytes((rec_dir / "receipts.jsonl").read_bytes())
    print(f"[SHOW FILM done] {out_dir / (args.film + '_demo.mp4')} frames={delivered} green={acceptance['green']} elapsed_s={time.time() - t0:.0f}", flush=True)
    return 0 if acceptance["green"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
