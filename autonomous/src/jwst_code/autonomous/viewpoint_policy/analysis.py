"""Paired analysis of a viewpoint-policy study (study.py): coverage per arm, stage and rendering condition, the R2P
gaps between conditions, and the effects of domain randomization between arms, each with a percentile bootstrap
interval over evaluation episodes.

Every policy played the same evaluation episodes, so one resample of episode indices serves every arm, run, stage and
condition at once (paired). Runs (perception seed x policy seed) are averaged, not resampled: an interval says how
well the episodes pin down the mean of these trained policies; runs_same_sign counts the runs whose own mean agrees in
sign with the estimate, so one seed cannot carry a mean unnoticed.

Quantities (coverage: an episode's final mean component coverage, in [0, 1]):
- coverage of an arm, stage and condition;
- gap: coverage under one condition minus another, per run and episode: pt - raster (path traced against the Raster
  the policies trained in), pt - rt (the R2P harness's pair) and rt - raster;
- effect: an arm minus a reference arm, run paired with the run of the same name, on every coverage and gap, and
  gap_closed = |reference gap| - |arm gap| (positive when the arm's gap is smaller);
- image value: an arm minus the blind control of the same policy seed, per condition (does reading the camera help?);
- divergence: the share of episodes whose flown poses differ between two conditions (the renderer changed at least
  one decision), per arm, and its effect between arms;
- the expert's coverage (truth-informed; it reads no image, so it is the same under every condition).

The verdict applies the study plan's rule to the primary stage (PPO) and contrast (full - none): "worse" when the
path-traced or RTX real-time coverage effect has its interval below 0, or the Raster coverage falls by more than the
path-traced coverage gains (a harm outranks any gain); else "improves" when the path-traced coverage effect and the
pt - raster gap_closed both have their interval above 0; otherwise "no clear effect". It is reported only if the none
arm's policies use the images (their Raster coverage beats the blind control's, interval above 0) and there is a gap
to close (the none arm's pt - raster gap has its interval away from 0); otherwise the verdict says which failed.

    python -m autonomous.viewpoint_policy.analysis STUDY [--n-boot 2000] [--alpha 0.05] [--seed 50]
Writes STUDY/analysis/policy_results.csv, policy_results.json and summary.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.viewpoint_policy.atlas import CLASSES

STAGES = ("ppo", "bc")
CONDITIONS = ("raster", "rt", "pt")
GAPS = (("pt", "raster"), ("pt", "rt"), ("rt", "raster"))
CONTRASTS = (("full", "none"), ("perception", "none"), ("policy", "none"), ("full", "perception"),
             ("full", "policy"), ("strong", "none"), ("strong", "full"))
PRIMARY = ("ppo", ("full", "none"))
N_BOOT = 2000
FIELDS = ("kind", "stage", "arm", "reference", "metric", "estimate", "lo", "hi", "run_min", "run_max", "n_runs",
          "runs_same_sign", "n_episodes", "n_boot")


# ========================================================================================================
# LOADING
# ========================================================================================================
def load(study: Path) -> dict:
    """{"coverage": {(arm, stage, condition): (runs, (R, E) array)}, "families": same with (R, E, 8), "poses": same
    with each episode's flown poses as text (when recorded), "seeds": (E,), "expert": (E,) or None, "files":
    {relative path: sha256}}; every file must list the same episodes in order."""
    evals = Path(study) / "evals"
    tables, families, poses, files, seeds = {}, {}, {}, {}, None
    for path in sorted(evals.glob("*/*/*.csv")):
        arm, run = path.parent.parent.name, path.parent.name
        stage, condition = path.stem.split("_", 1)
        episode_seeds, coverage, family, flown = _read(path)
        seeds = episode_seeds if seeds is None else seeds
        if not np.array_equal(seeds, episode_seeds):
            raise ValueError(f"{path} lists other evaluation episodes than the rest of the study")
        tables.setdefault((arm, stage, condition), {})[run] = coverage
        families.setdefault((arm, stage, condition), {})[run] = family
        if flown is not None:
            poses.setdefault((arm, stage, condition), {})[run] = flown
        files[str(path.relative_to(study))] = _sha256(path)
    if not tables:
        raise ValueError(f"No evaluation results under {evals}")
    expert = None
    if (evals / "expert.csv").is_file():
        expert_seeds, expert, _, _ = _read(evals / "expert.csv")
        if not np.array_equal(expert_seeds, seeds):
            raise ValueError("The expert played other evaluation episodes than the policies")
        files["evals/expert.csv"] = _sha256(evals / "expert.csv")

    def stack(table):
        return {key: (sorted(runs), np.stack([runs[name] for name in sorted(runs)])) for key, runs in table.items()}

    return {"coverage": stack(tables), "families": stack(families), "poses": stack(poses), "seeds": seeds,
            "expert": expert, "files": files}


def _read(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path} holds no episodes")
    seeds = np.array([int(row["seed"]) for row in rows])
    coverage = np.array([float(row["coverage"]) for row in rows])
    family = np.array([[float(row[f"coverage_{name}"]) for name in CLASSES] for row in rows])
    flown = np.array([row["poses"] for row in rows], dtype=object) if "poses" in rows[0] else None
    return seeds, coverage, family, flown


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ========================================================================================================
# STATISTICS
# ========================================================================================================
class Bootstrap:
    """One set of episode resamples (multinomial counts) shared by every statistic: all intervals are paired."""

    def __init__(self, episodes: int, n_boot: int, seed: int, alpha: float):
        rng = np.random.default_rng([seed, 41])
        self.counts = rng.multinomial(episodes, np.full(episodes, 1.0 / episodes), size=n_boot).astype(np.float64)
        self.episodes, self.n_boot, self.alpha = episodes, n_boot, alpha

    def means(self, per_episode: np.ndarray) -> np.ndarray:
        return self.counts @ per_episode / self.episodes

    def interval(self, draws: np.ndarray) -> tuple[float, float]:
        lo, hi = np.quantile(draws, [self.alpha / 2, 1 - self.alpha / 2])
        return float(lo), float(hi)


def _row(boot, kind, stage, arm, reference, metric, estimate, draws, run_means=None):
    lo, hi = boot.interval(draws)
    row = {"kind": kind, "stage": stage, "arm": arm, "reference": reference, "metric": metric,
           "estimate": float(estimate), "lo": lo, "hi": hi, "run_min": None, "run_max": None, "n_runs": None,
           "runs_same_sign": None, "n_episodes": boot.episodes, "n_boot": boot.n_boot}
    if run_means is not None and len(run_means):
        row.update(run_min=float(np.min(run_means)), run_max=float(np.max(run_means)), n_runs=int(len(run_means)),
                   runs_same_sign=int(np.sum(np.sign(run_means) == np.sign(estimate))))
    return row


def analyse(data: dict, *, n_boot: int = N_BOOT, seed: int = 50, alpha: float = 0.05) -> list[dict]:
    coverage = data["coverage"]
    boot = Bootstrap(len(data["seeds"]), n_boot, seed, alpha)
    arms = sorted({arm for arm, _, _ in coverage})
    rows = []

    def table(arm, stage, condition):
        return coverage.get((arm, stage, condition))

    def paired(arm, reference, stage, condition_pair=None):
        """Per-run (R, E) differences of an arm and a reference over their common runs, or None."""
        if condition_pair is None:
            return None
        left = {c: table(arm, stage, c) for c in condition_pair}
        right = {c: table(reference, stage, c) for c in condition_pair}
        if any(value is None for value in (*left.values(), *right.values())):
            return None
        names = sorted(set(left[condition_pair[0]][0]) & set(right[condition_pair[0]][0]))
        if not names:
            return None

        def pick(entry, name):
            return entry[1][entry[0].index(name)]

        return names, {c: (np.stack([pick(left[c], n) for n in names]), np.stack([pick(right[c], n) for n in names]))
                       for c in condition_pair}

    def diverged(arm, stage, a, b):
        """(runs, (R, E) of 1.0 where the flown poses differ between conditions a and b), or None."""
        left, right = data["poses"].get((arm, stage, a)), data["poses"].get((arm, stage, b))
        if left is None or right is None or left[0] != right[0]:
            return None
        return left[0], (left[1] != right[1]).astype(float)

    for stage in STAGES:
        for arm in arms:
            for condition in CONDITIONS:
                entry = table(arm, stage, condition)
                if entry is None:
                    continue
                values = entry[1]
                rows.append(_row(boot, "coverage", stage, arm, "", condition, values.mean(),
                                 boot.means(values.mean(0)), values.mean(1)))
            for a, b in GAPS:
                if table(arm, stage, a) is None or table(arm, stage, b) is None:
                    continue
                difference = table(arm, stage, a)[1] - table(arm, stage, b)[1]
                rows.append(_row(boot, "gap", stage, arm, "", f"{a}-{b}", difference.mean(),
                                 boot.means(difference.mean(0)), difference.mean(1)))
                split = diverged(arm, stage, a, b)
                if split is not None:
                    rows.append(_row(boot, "divergence", stage, arm, "", f"{a}-{b}", split[1].mean(),
                                     boot.means(split[1].mean(0)), split[1].mean(1)))
        for arm, reference in CONTRASTS:
            for condition in CONDITIONS:
                pair = paired(arm, reference, stage, (condition,))
                if pair is None:
                    continue
                left, right = pair[1][condition]
                difference = left - right
                rows.append(_row(boot, "effect", stage, arm, reference, f"coverage_{condition}", difference.mean(),
                                 boot.means(difference.mean(0)), difference.mean(1)))
            for a, b in GAPS:
                pair = paired(arm, reference, stage, (a, b))
                if pair is None:
                    continue
                (left_a, right_a), (left_b, right_b) = pair[1][a], pair[1][b]
                arm_gap, reference_gap = left_a - left_b, right_a - right_b
                difference = arm_gap - reference_gap
                rows.append(_row(boot, "effect", stage, arm, reference, f"gap_{a}-{b}", difference.mean(),
                                 boot.means(difference.mean(0)), difference.mean(1)))
                closed = abs(reference_gap.mean()) - abs(arm_gap.mean())
                closed_draws = np.abs(boot.means(reference_gap.mean(0))) - np.abs(boot.means(arm_gap.mean(0)))
                closed_runs = np.abs(reference_gap.mean(1)) - np.abs(arm_gap.mean(1))
                rows.append(_row(boot, "effect", stage, arm, reference, f"gap_closed_{a}-{b}", closed,
                                 closed_draws, closed_runs))
                left, right = diverged(arm, stage, a, b), diverged(reference, stage, a, b)
                names = sorted(set(left[0]) & set(right[0])) if left and right else []
                if names:
                    difference = np.stack([left[1][left[0].index(n)] - right[1][right[0].index(n)] for n in names])
                    rows.append(_row(boot, "effect", stage, arm, reference, f"divergence_{a}-{b}", difference.mean(),
                                     boot.means(difference.mean(0)), difference.mean(1)))
        for arm in arms:
            if arm == "blind":
                continue
            for condition in CONDITIONS:
                entry, blind = table(arm, stage, condition), table("blind", stage, condition)
                if entry is None or blind is None:
                    continue
                by_policy_seed = {name: values for name, values in zip(*blind)}
                differences = [values - by_policy_seed[f"p{name.split('_p')[-1]}"]
                               for name, values in zip(*entry) if f"p{name.split('_p')[-1]}" in by_policy_seed]
                if not differences:
                    continue
                difference = np.stack(differences)
                rows.append(_row(boot, "image_value", stage, arm, "blind", f"coverage_{condition}",
                                 difference.mean(), boot.means(difference.mean(0)), difference.mean(1)))
    if data["expert"] is not None:
        rows.append(_row(boot, "expert", "", "expert", "", "coverage", data["expert"].mean(),
                         boot.means(data["expert"])))
    return rows


def verdict(rows: list[dict]) -> dict:
    """The study plan's decision rule on the primary stage and contrast (see the module docstring)."""
    stage, (arm, reference) = PRIMARY

    def find(kind, metric, which=arm, against=reference):
        for row in rows:
            if (row["kind"], row["stage"], row["arm"], row["reference"], row["metric"]) == (
                    kind, stage, which, against, metric):
                return row
        return None

    uses_images = find("image_value", "coverage_raster", reference, "blind")
    gap = find("gap", "pt-raster", reference, "")
    pt, rt, raster = (find("effect", f"coverage_{c}") for c in ("pt", "rt", "raster"))
    closed = find("effect", "gap_closed_pt-raster")
    if None in (pt, rt, raster, closed, gap):
        return {"verdict": "incomplete", "reason": "the primary arms or conditions are missing"}
    checks = {"none_uses_images": None if uses_images is None else uses_images["lo"] > 0,
              "none_has_gap": gap["hi"] < 0 or gap["lo"] > 0}
    harms = [name for name, harmed in (("path-traced coverage falls", pt["hi"] < 0),
                                       ("RTX real-time coverage falls", rt["hi"] < 0),
                                       ("Raster coverage falls by more than path-traced coverage gains",
                                        raster["estimate"] < 0 and -raster["estimate"] > pt["estimate"])) if harmed]
    if checks["none_uses_images"] is False:
        result = "not applicable: the policies without randomization do not use the images (blind control)"
    elif not checks["none_has_gap"]:
        result = "no gap to close: the policies without randomization show no pt - raster gap"
    elif harms:
        result = "worse"
    elif pt["lo"] > 0 and closed["lo"] > 0:
        result = "improves"
    else:
        result = "no clear effect"
    return {"verdict": result, "stage": stage, "contrast": f"{arm} - {reference}", "checks": checks, "harms": harms,
            "rows": {"coverage_pt": pt, "coverage_rt": rt, "coverage_raster": raster, "gap_closed_pt-raster": closed,
                     "none_gap_pt-raster": gap, "none_image_value_raster": uses_images}}


# ========================================================================================================
# REPORT
# ========================================================================================================
def _pp(row, signed=False) -> str:
    sign = "+" if signed else ""
    return (f"{100 * row['estimate']:{sign}.2f} [{100 * row['lo']:{sign}.2f}, {100 * row['hi']:{sign}.2f}]"
            + (f" ({row['runs_same_sign']}/{row['n_runs']})" if signed and row["n_runs"] else ""))


def summary_markdown(rows: list[dict], decision: dict) -> str:
    index = {(r["kind"], r["stage"], r["arm"], r["reference"], r["metric"]): r for r in rows}
    arms = [arm for arm in ("none", "full", "perception", "policy", "strong", "blind")
            if any(r["arm"] == arm for r in rows if r["kind"] == "coverage")]
    lines = ["# Viewpoint policies: domain randomization and the R2P gap", "",
             f"Verdict ({decision.get('stage', '')}, {decision.get('contrast', '')}): **{decision['verdict']}**", "",
             "Coverage and differences in percentage points, 95 % paired bootstrap interval over evaluation episodes; "
             "(k/n): runs agreeing in sign.", ""]
    for stage in STAGES:
        lines += [f"## {stage.upper()}", "", "| Arm | Raster | RT | PT | PT - Raster | PT - RT | RT - Raster |",
                  "|---|---|---|---|---|---|---|"]
        for arm in arms:
            cells = [index.get(("coverage", stage, arm, "", c)) for c in CONDITIONS]
            gaps = [index.get(("gap", stage, arm, "", f"{a}-{b}")) for a, b in GAPS]
            if all(cell is None for cell in cells):
                continue
            lines.append(f"| {arm} | " + " | ".join(_pp(c) if c else "" for c in cells) + " | "
                         + " | ".join(_pp(g, True) if g else "" for g in gaps) + " |")
        lines += ["", "| Effect | Raster | RT | PT | gap PT - Raster | closed PT - Raster | gap PT - RT | "
                  "closed PT - RT |", "|---|---|---|---|---|---|---|---|"]
        for arm, reference in CONTRASTS:
            keys = [f"coverage_{c}" for c in CONDITIONS] + ["gap_pt-raster", "gap_closed_pt-raster", "gap_pt-rt",
                                                            "gap_closed_pt-rt"]
            cells = [index.get(("effect", stage, arm, reference, key)) for key in keys]
            if all(cell is None for cell in cells):
                continue
            lines.append(f"| {arm} - {reference} | " + " | ".join(_pp(c, True) if c else "" for c in cells) + " |")
        lines += ["", "| Image value (arm - blind) | Raster | RT | PT |", "|---|---|---|---|"]
        for arm in arms:
            cells = [index.get(("image_value", stage, arm, "blind", f"coverage_{c}")) for c in CONDITIONS]
            if any(cells):
                lines.append(f"| {arm} | " + " | ".join(_pp(c, True) if c else "" for c in cells) + " |")
        lines += ["", "| Episodes whose flown poses differ (%) | PT vs Raster | PT vs RT | RT vs Raster |",
                  "|---|---|---|---|"]
        for arm in arms:
            cells = [index.get(("divergence", stage, arm, "", f"{a}-{b}")) for a, b in GAPS]
            if any(cells):
                lines.append(f"| {arm} | " + " | ".join(_pp(c) if c else "" for c in cells) + " |")
        for arm, reference in CONTRASTS:
            cells = [index.get(("effect", stage, arm, reference, f"divergence_{a}-{b}")) for a, b in GAPS]
            if any(cells):
                lines.append(f"| {arm} - {reference} | " + " | ".join(_pp(c, True) if c else "" for c in cells) + " |")
        lines.append("")
    expert = index.get(("expert", "", "expert", "", "coverage"))
    if expert:
        lines += [f"Expert (truth-informed, reads no image): {_pp(expert)}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", type=Path)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args(argv)
    floor = int(os.environ.get("R2P_BOOTSTRAP_N", "1000"))
    if args.n_boot < floor:
        raise SystemExit(f"--n-boot {args.n_boot} is below the team's R2P_BOOTSTRAP_N of {floor}")
    data = load(args.study)
    rows = analyse(data, n_boot=args.n_boot, seed=args.seed, alpha=args.alpha)
    decision = verdict(rows)
    out = args.study / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (out / "policy_results.csv").write_text(stream.getvalue(), encoding="utf-8")
    families = {f"{arm}/{stage}/{condition}": dict(zip(CLASSES, values.mean((0, 1)).round(5).tolist()))
                for (arm, stage, condition), (_, values) in data["families"].items()}
    atomic_json(out / "policy_results.json", {"settings": {"n_boot": args.n_boot, "alpha": args.alpha,
                                                           "seed": args.seed, "episodes": len(data["seeds"])},
                                              "inputs": data["files"], "verdict": decision, "rows": rows,
                                              "family_coverage": families})
    (out / "summary.md").write_text(summary_markdown(rows, decision), encoding="utf-8")
    print(json.dumps({"verdict": decision["verdict"], "rows": len(rows), "out": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
