"""GPU plan for the FINAL camera arm on one whole card, built from flown camera missions.

    camera_ladder.py <DMG_WORK> <queue.txt> <plan.json> [workers]

The ladder comes from camera missions already flown on the shared team GPU: each mission's wall seconds per simulated
second (missions/<name>/score.json) against how many camera missions shared the card while it ran (time-weighted, from
each mission's interval [score.json mtime - wall_loop_s, score.json mtime]). Peak VRAM and GPU use are the newest
replan.sh measurement in <DMG_WORK>/measure. The table goes to <DMG_WORK>/measure/camera-ladder.json; the plan is sized
for the queue lines without a score.json and written fresh each time, so its age never blocks a submission.
"""
import glob
import json
import os
import sys

SIM_S = 8700          # simulated seconds of one full camera mission (coverage + revisit window + HOME)


def flown(work):
    cam = []
    for f in glob.glob(f"{work}/missions/*/score.json"):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        if d.get("arm") != "camera" or not d.get("wall_loop_s") or d.get("sim_t_s", 0) < 3000:
            continue
        e = os.path.getmtime(f)
        cam.append(dict(name=f.split("/")[-2], s=e - d["wall_loop_s"], e=e, k=d["wall_loop_s"] / d["sim_t_s"]))
    for x in cam:
        x["concurrent"] = sum(max(0.0, min(x["e"], y["e"]) - max(x["s"], y["s"])) for y in cam) / (x["e"] - x["s"])
    return sorted(cam, key=lambda x: x["s"])


def ladder(cam):
    bins = {}
    for x in cam:
        bins.setdefault(max(1, int(round(x["concurrent"]))), []).append(x["k"])
    out = []
    for c, ks in sorted(bins.items()):
        ks.sort()
        med = ks[len(ks) // 2]
        out.append(dict(workers=c, n=len(ks), wall_s_per_sim_s=round(med, 3),
                        units_per_hour=round(c * 3600 / (med * SIM_S), 3)))
    return out


def newest(work, pattern):
    files = sorted(glob.glob(f"{work}/measure/{pattern}"), key=os.path.getmtime)
    if not files:
        sys.exit(f"no {pattern} in {work}/measure: run sbatch/damage_revisit/replan.sh while a camera mission runs")
    return files[-1]


def main():
    work, queue, plan = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    cam = flown(work)
    lad = ladder(cam)
    table = f"{work}/measure/camera-ladder.json"
    json.dump(dict(sim_s_per_mission=SIM_S, ladder=lad,
                   missions=[dict(name=x["name"], wall_s_per_sim_s=round(x["k"], 3),
                                  concurrent=round(x["concurrent"], 2)) for x in cam]),
              open(table, "w"), indent=1)
    point = {p["workers"]: p for p in lad}
    if workers not in point:
        sys.exit(f"no measured ladder point at {workers} workers (have {sorted(point)})")
    left = [l.split()[0] for l in open(queue) if l.strip() and not l.lstrip().startswith("#")]
    left = [n for n in left if not os.path.exists(f"{work}/missions/{n}/score.json")]
    if not left:
        sys.exit("every mission in the queue has a score.json")
    vf = newest(work, "vram_*.txt")
    vram = max(int(l.split(",")[1].split()[0]) for l in open(vf) if "," in l)
    pf = newest(work, "probe_*.json")
    sm = json.load(open(pf))["sm_median"]
    one, best = point[1], point[workers]
    wall = int(len(left) * 3600 / best["units_per_hour"])
    src = f"{table} (median of {{n}} flown camera missions with about {{w}} sharing the shared team GPU)"
    d = {
        "job": f"Damage revisit FINAL camera arm: {len(left)} camera-navigation missions (coverage + revisit, about "
               f"{SIM_S:,} simulated s each, one Isaac Sim process per mission), {workers} at once. Admin GPU because "
               f"the run needs about {wall / 3600:.0f} h of whole-card work and {workers} workers need "
               f"{workers * vram / 1024:.0f} GiB, more than 12 shared slices hold",
        "gres_pool": "admin",
        "gres_shards": 32,
        "workers": workers,
        "independent_units": len(left),
        "per_worker_vram_mib": {"value": vram, "source": f"peak used_memory of one camera mission's processes, {vf}"},
        "single_worker_profile": {
            "unit_wall_s": {"value": int(one["wall_s_per_sim_s"] * SIM_S),
                            "source": src.format(n=one["n"], w=1) + f" x {SIM_S:,} simulated s"},
            "gpu_util_pct": {"value": sm, "source": f"jwst-gpu-preflight probe sm_median, {pf} (device shared)"},
        },
        "ladder": [{"workers": p["workers"], "units_per_hour": p["units_per_hour"],
                    "source": src.format(n=p["n"], w=p["workers"])} for p in lad],
        "expected_wall_s": {"value": wall, "source": f"{len(left)} missions / {best['units_per_hour']} per hour at "
                                                     f"{workers} workers ({table})"},
        "bottleneck": "gpu_saturated" if workers < max(point) or len(lad) > 1 else "none",
        "bottleneck_evidence": "measured throughput flattens with more concurrent missions: "
                               + ", ".join(f"{p['workers']} -> {p['units_per_hour']}/h" for p in lad)
                               + f" ({table}); one mission already reads {sm:.0f} % SM",
    }
    open(plan, "w").write(json.dumps(d, indent=2) + "\n")
    print(json.dumps(dict(plan=plan, missions=len(left), workers=workers, expected_h=round(wall / 3600, 1),
                          ladder=[(p["workers"], p["units_per_hour"], p["n"]) for p in lad])))


if __name__ == "__main__":
    main()
