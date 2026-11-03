"""Render RTX PathTracing (PT128) nav frames along a recorded truth trajectory.

Reproduces the earlier project's "PT" arm (e.g. PT1622 / PT422 missions). Stage, sensor, settings,
encoding and the warm-up/priming logic live in oa/pt_sensor.py (shared with oa.loop --nav-renderer pt):
  * physical scene  : /root/o2/assets/mission_scene_flat.usdc  (sha f92887d5...)
  * NAV appearance  : materials of /root/o2/scene/space_supported.usdc (sha b787d9f6...)
                      overlaid in an owned layer ("Preview-NAV-appearance098");
                      Inspector floodlights muted; Sun/StarDome identical in both files.
  * camera          : /World/Inspector/WideNavigationCamera, 1232x1028,
                      fx=fy=1066.9432974624285, cx=616, cy=514 (wide60_1232 optics)
  * profile         : PT128 (128 spp, 8 bounces, OptiX denoiser, AA op 3, fixed tonemap)
  * encoding        : shared_reinhard_srgb_v1 (HdrColor -> x/(1+x) -> sRGB, unit scale 1)

Usage: /isaac-sim/python.sh tools/render_route_pt.py <physical-states.jsonl> <out_dir>
          [--every 1.0] [--t0 0] [--t1 1e9] [--times t1,t2,...] [--profile PT128]
          [--headlight I] [--floods I --flood-cone C] [--prime 4]
Writes out_dir/rgb/tNNNNNNN.png (tenths of a second) and out_dir/frames.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("states"); ap.add_argument("out")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--t1", type=float, default=1e9)
    ap.add_argument("--times", default="", help="comma-separated list of times to render instead of a range")
    ap.add_argument("--profile", default="PT128")
    ap.add_argument("--headlight", type=float, default=0.0, help="SphereLight intensity under the camera; 0=off")
    ap.add_argument("--headlight-radius", type=float, default=0.05)
    ap.add_argument("--floods", type=float, default=0.0,
                    help="oa-v3 inspection lights: intensity for the 4 Inspector floodlights (0 = muted, as in the original PT arm)")
    ap.add_argument("--flood-cone", type=float, default=35.0, help="floodlight cone half-angle, deg")
    ap.add_argument("--prime", type=int, default=4, help="minimum render-only warm-up captures at the first pose")
    ap.add_argument("--prime-timeout", type=float, default=120., help="max seconds of priming")
    a = ap.parse_args()
    want = sorted(float(x) for x in a.times.split(",") if x)
    out = Path(a.out).resolve(); (out / "rgb").mkdir(parents=True, exist_ok=True)

    # Select poses first (cheap) so the app is only started when there is work.
    poses, next_t = [], a.t0
    with open(a.states) as f:
        for line in f:
            b = json.loads(line)["body"]; t = b["t_s"]
            if want:
                if not any(abs(t - w) < 0.05 for w in want): continue
            else:
                if t + 1e-6 < next_t or t > a.t1: continue
                next_t = round(t + a.every, 6)
            poses.append(b)
    print(f"{len(poses)} poses selected", flush=True)
    if not poses: return

    t_start = time.time()
    from oa.pt_sensor import start_app, PTNavSensor
    app = start_app()
    from PIL import Image
    log = lambda s: print(s, flush=True)
    sensor = PTNavSensor(app, out, profile=a.profile, floods=a.floods, flood_cone=a.flood_cone,
                         headlight=a.headlight, headlight_radius=a.headlight_radius, log=log)
    sensor.prime(poses[0], min_n=a.prime, timeout=a.prime_timeout)
    startup = time.time() - t_start
    meta = dict(sensor.meta, startup_s=startup)
    (out / "render-meta.json").write_text(json.dumps(meta, indent=1))
    print(f"renderer ready in {startup:.1f}s; appearance={meta['appearance_layer']}", flush=True)

    fo = open(out / "frames.jsonl", "a")
    n, tw = 0, time.time()
    for b in poses:
        t = b["t_s"]; t0 = time.time()
        rgb = sensor.capture_at(b)
        name = f"rgb/t{int(round(t * 10)):07d}.png"
        Image.fromarray(rgb).save(out / name, compress_level=1)
        fo.write(json.dumps({"t": t, "png": name, "mean": float(rgb.mean()),
                             "frac_nonzero": float((rgb.max(-1) > 0).mean()),
                             "p": b["actual_position_m"], "q_wxyz": b["actual_quaternion_wxyz"],
                             "clear": b.get("clearance_lower_bound_m"), "wall_s": time.time() - t0, "step_s": list(sensor.step_s)}) + "\n")
        fo.flush(); n += 1
        if n % 50 == 0:
            print(f"{n} frames, t={t:.0f}s, {(time.time() - tw) / n:.3f}s/frame", flush=True)
    fo.close()
    print(f"done: {n} frames, {(time.time() - tw) / max(n, 1):.3f}s/frame (startup {startup:.1f}s)", flush=True)
    app.close()


if __name__ == "__main__":
    main()
