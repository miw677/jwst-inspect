"""Christian's inspection task as a view-selection problem, and the truth-informed greedy pilot on it.

Read from his atlas (live-nav-mission200 atlas.npz and config.json, kit o2): 192 candidate views on an 18.94 m shell
around the target, each aimed at one of 13 aim points of a component; 8,192 surface samples (2,048 per component,
area weights, external flags); visibility[d, s], the samples view d covers under his view-quality rules (incidence
cosine >= 0.2588, ground sample distance <= 0.02 m, edge margin); per-component denominators (external area). His
geometric coverage of a component is the covered area over its denominator, and the mission score is their mean
(the union of all 192 views reaches 94.2 / 67.6 / 96.9 / 88.0 %, mean 86.7 %).

Time model (his config "flight": cruise 0.1 m/s, acceleration 0.01 m/s2, settle about 12 s, dwell 4 s, 9,000 s,
128 decisions): a move of length L along the shell (the great-circle arc between view positions, his views all
lying on it; his guard keeps the path outside the keep-out) takes the trapezoid time of L at that speed and
acceleration, plus the settle and dwell at arrival. The mission starts at home (his view 0's position), and every
choice must leave enough time to return home.

The greedy pilot (the expert our behaviour cloning imitates, which sees the truth): at each decision, the view with
the most new mean coverage per second of its move, among those that still leave the time to return; it stops when no
view adds coverage. Its result bounds what an image policy can learn by imitating it under this model.

Usage (any Python with numpy): python cnav_task.py ATLAS_DIR [--max-time 9000] [--out greedy.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def move_time(length_m, cruise=0.1, accel=0.01):
    """Trapezoid (or triangle) time to cover length_m from rest to rest."""
    length_m = np.asarray(length_m, dtype=float)
    ramp = cruise * cruise / accel                         # distance to reach cruise and stop again
    return np.where(length_m >= ramp, length_m / cruise + cruise / accel, 2.0 * np.sqrt(length_m / accel))


class Task:
    def __init__(self, atlas_dir: Path):
        z = np.load(atlas_dir / "atlas.npz")
        config = json.loads((atlas_dir / "config.json").read_text(encoding="utf-8"))
        self.config = config
        self.components = [c["id"] for c in config["components"]]
        self.targets = np.array([c["target_fraction"] for c in config["components"]])
        self.positions, self.aims = z["positions"], z["aims"]
        self.center = z["center"].astype(float)
        self.radius = float(z["radius"])
        self.visible = z["visibility"]
        self.groups, self.weights, self.denominators = z["sample_groups"], z["sample_weights"], z["denominators"]
        flight = config["flight"]
        self.cruise, self.accel = flight["cruise_mps"], flight["max_acceleration_mps2"]
        self.overhead_s = flight["settle_time_approx_s"] + flight["capture_dwell_s"]
        self.max_decisions = flight["max_decisions"]
        home = z["home"]
        self.home = int(np.argmin(np.linalg.norm(self.positions - home, axis=1)))
        directions = (self.positions - self.center) / np.linalg.norm(self.positions - self.center, axis=1, keepdims=True)
        angle = np.arccos(np.clip(directions @ directions.T, -1.0, 1.0))
        np.fill_diagonal(angle, 0.0)                       # rounding leaves a view a few nanoradians from itself
        self.arc_m = angle * np.linalg.norm(self.positions - self.center, axis=1).mean()
        self.move_s = move_time(self.arc_m, self.cruise, self.accel)
        # value of each sample toward the mean coverage: its area over its component's denominator, over 4 components
        self.value = self.weights / self.denominators[self.groups] / len(self.components)

    def coverage(self, covered) -> np.ndarray:
        return np.array([(self.weights * covered * (self.groups == g)).sum() / self.denominators[g]
                         for g in range(len(self.components))])

    def greedy(self, max_time_s: float) -> dict:
        covered = np.zeros(self.visible.shape[1], dtype=bool)
        current, clock, route = self.home, 0.0, []
        covered |= self.visible[current]                    # home is a view: its capture counts
        clock += self.overhead_s
        route.append(int(current))
        while len(route) < self.max_decisions:
            gain = (self.visible & ~covered) @ self.value                     # (D,)
            cost = self.move_s[current] + self.overhead_s                       # (D,)
            back = self.move_s[:, self.home]
            feasible = clock + cost + back <= max_time_s
            feasible[current] = False
            score = np.where(feasible & (gain > 0), gain / cost, -1.0)
            pick = int(np.argmax(score))
            if score[pick] <= 0:
                break
            clock += cost[pick]
            covered |= self.visible[pick]
            current = pick
            route.append(pick)
        clock_home = clock + self.move_s[current, self.home]
        per = self.coverage(covered)
        return {"max_time_s": max_time_s, "views": len(route), "route": route, "mission_s": float(clock_home),
                "coverage": dict(zip(self.components, per.round(4).tolist())), "mean": float(per.mean()),
                "targets_met": int((per >= self.targets).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas_dir", type=Path)
    parser.add_argument("--max-time", type=float, nargs="+", default=[9000.0])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    task = Task(args.atlas_dir)
    union = task.coverage(task.visible.any(0))
    print(f"union of {len(task.positions)} views: {np.round(100 * union, 1)} mean {100 * union.mean():.1f} %; "
          f"home view {task.home}; arc median {np.median(task.arc_m):.1f} m, move median "
          f"{np.median(task.move_s):.0f} s + {task.overhead_s:.0f} s per view")
    results = []
    for t in args.max_time:
        r = task.greedy(t)
        results.append(r)
        print(f"greedy, {t:.0f} s: {r['views']} views, mission {r['mission_s']:.0f} s, coverage "
              f"{ {k: round(100 * v, 1) for k, v in r['coverage'].items()} } mean {100 * r['mean']:.1f} %, "
              f"targets met {r['targets_met']}/4")
    if args.out:
        args.out.write_text(json.dumps({"union": union.tolist(), "results": results}, indent=1) + "\n",
                            encoding="utf-8")


if __name__ == "__main__":
    main()
