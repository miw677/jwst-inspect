"""Policy fine-tuning screens: arms (changes to the training or evaluation settings) times policy seeds, each trained
as the study trains (BC with DAgger, then PPO from that BC) and evaluated by learn.py on the same held-out episodes
under every renderer, plus each arm's seed ensemble (mean action probabilities); then every arm is compared with the
baseline arm, episode by episode, by the rule the spec fixes before any result.

Spec (JSON, schema SPEC_SCHEMA):
  atlas, model             the atlas file and the perception model whose features the policies read
  inspection               optional: InspectionEvidence of the atlas (ledger rewards; ledger scores reported)
  train, bc, ppo, evaluate learn.py arguments for both trainings, BC only, PPO only, and every evaluation
  arms                     {name: {"train": [...], "bc": [...], "ppo": [...], "evaluate": [...]}}, added to the above
  baseline                 the arm the others are compared with
  seeds                    policy seeds (each arm trains one BC and one PPO per seed)
  stages                   ["bc", "ppo"] (default both)
  variants, episodes       the renderers evaluated (raster, rt, pt) and the held-out episodes per evaluation
  score                    "ledger": an episode scores the mean of its geometric and accepted coverage (needs
                           inspection); "coverage": the 8-part coverage
  rule                     {"renderer": "pt", "guard": "raster", "min_gain": 0.005, "bootstrap": 1000, "seed": 50}
Rule: per stage, an arm (or its seed ensemble) passes when its mean episode score under rule.renderer rises by at
least min_gain over the baseline's (the seed mean of each episode, paired by episode), the 95 % bootstrap interval of
that gain lies above 0, and any loss under rule.guard is smaller than the gain. Passing arms are ranked by the gain.

Outputs under OUT: runs/<arm>/s<seed>/{bc,ppo}.{pt,json,log}, evals/<arm>/<s<seed>|ensemble>/<stage>_<variant>.csv,
summary.json and summary.md. Finished files are kept, so a rerun only does what is missing.

    python -m autonomous.viewpoint_policy.screen SPEC.json OUT [--jobs 4] [--device cuda]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

SPEC_SCHEMA = "jwst-viewpoint-screen-v1"
STAGES = ("bc", "ppo")
SCORES = ("ledger", "coverage")
RULE_DEFAULTS = {"renderer": "pt", "guard": "raster", "min_gain": 0.005, "bootstrap": 1000, "seed": 50}
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def read_spec(path) -> dict:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("schema") != SPEC_SCHEMA:
        raise ValueError(f"{path} is not a {SPEC_SCHEMA} spec")
    for key in ("atlas", "model", "arms", "baseline", "seeds", "variants", "episodes"):
        if key not in spec:
            raise ValueError(f"{path} lacks {key}")
    spec = {"inspection": None, "train": [], "bc": [], "ppo": [], "evaluate": [], "stages": list(STAGES),
            "score": "ledger" if spec.get("inspection") else "coverage", **spec}
    spec["rule"] = {**RULE_DEFAULTS, **spec.get("rule", {})}
    if spec["baseline"] not in spec["arms"]:
        raise ValueError(f"The baseline {spec['baseline']!r} is not one of the arms")
    if spec["score"] not in SCORES or (spec["score"] == "ledger" and not spec["inspection"]):
        raise ValueError(f"score must be one of {SCORES}; ledger needs inspection")
    if not set(spec["stages"]) <= set(STAGES) or not spec["stages"]:
        raise ValueError(f"stages are some of {STAGES}")
    for rule_key in ("renderer", "guard"):
        if spec["rule"][rule_key] not in spec["variants"]:
            raise ValueError(f"rule {rule_key} {spec['rule'][rule_key]!r} is not an evaluated variant")
    for name, arm in spec["arms"].items():
        if not name.replace("_", "").replace("-", "").isalnum() or name == "ensemble":
            raise ValueError(f"Arm name {name!r}: letters, digits, '_' and '-' only")
        if unknown := sorted(set(arm) - {"train", "bc", "ppo", "evaluate"}):
            raise ValueError(f"Arm {name}: unknown keys {unknown}")
    return spec


def _learn(args: list[str], log: Path) -> None:
    """One learn.py command in its own process (the screen's jobs run side by side); its output goes to log."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        status = subprocess.run([sys.executable, "-B", "-m", "autonomous.viewpoint_policy.learn", *args],
                                cwd=PACKAGE_ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}).returncode
    if status != 0:
        raise RuntimeError(f"learn {args[0]} failed ({status}); see {log}")


def _common(spec: dict, device: str) -> list[str]:
    return ["--atlas", str(spec["atlas"]), "--model", spec["model"], "--device", device]


def train_and_evaluate(spec: dict, out: Path, arm: str, seed: int, device: str) -> None:
    """One arm and seed: BC, PPO from it, and each stage's evaluation under every variant; finished steps are kept."""
    extra = spec["arms"][arm]
    run = out / "runs" / arm / f"s{seed}"
    train = [*_common(spec, device), "--seed", str(seed), *spec["train"], *extra.get("train", [])]
    if not (run / "bc.pt").is_file():
        _learn(["bc", *train, *spec["bc"], *extra.get("bc", []), "--out", str(run)], run / "bc.log")
    if "ppo" in spec["stages"] and not (run / "ppo.pt").is_file():
        _learn(["ppo", *train, *spec["ppo"], *extra.get("ppo", []), "--init", str(run / "bc.pt"), "--out", str(run)],
               run / "ppo.log")
    for stage in spec["stages"]:
        evaluate(spec, out, arm, f"s{seed}", [run / f"{stage}.pt"], stage, device)


def evaluate(spec: dict, out: Path, arm: str, label: str, policies: list[Path], stage: str, device: str) -> None:
    extra = spec["arms"][arm]
    ledgers = ["--inspection", str(spec["inspection"])] if spec["inspection"] else []
    for variant in spec["variants"]:
        target = out / "evals" / arm / label / f"{stage}_{variant}.csv"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            _learn(["evaluate", *_common(spec, device), *spec["evaluate"], *extra.get("evaluate", []), *ledgers,
                    "--variants", variant, "--episodes", str(spec["episodes"]), "--policy", *map(str, policies),
                    "--out", str(target)], target.with_suffix(".log"))


def episode_scores(path: Path, score: str) -> dict[int, float]:
    """{seed: score} of one evaluation CSV: the mean of geometric and accepted coverage, or the 8-part coverage."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if score == "ledger":
        return {int(r["seed"]): 0.5 * (float(r["geometric_coverage"]) + float(r["accepted_coverage"])) for r in rows}
    return {int(r["seed"]): float(r["coverage"]) for r in rows}


def paired_gain(arm: np.ndarray, baseline: np.ndarray, *, bootstrap: int, seed: int) -> dict:
    """Mean of the per-episode differences and its 95 % percentile bootstrap interval over episodes."""
    difference = np.asarray(arm, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, len(difference), size=(int(bootstrap), len(difference)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"gain": float(difference.mean()), "low": float(low), "high": float(high), "episodes": len(difference)}


def decide(gains: dict, rule: dict) -> bool:
    """The screen rule on one candidate's gains {variant: paired_gain}."""
    main, guard = gains[rule["renderer"]], gains[rule["guard"]]
    return (main["gain"] >= rule["min_gain"] and main["low"] > 0.0
            and (guard["gain"] >= 0.0 or -guard["gain"] < main["gain"]))


def summarize(spec: dict, out: Path) -> dict:
    """Per stage: every arm's (and seed ensemble's) mean scores and its paired gains over the baseline's seed mean."""
    rule, seeds = spec["rule"], [f"s{s}" for s in spec["seeds"]]

    def seed_mean(arm, stage, variant, labels):
        tables = [episode_scores(out / "evals" / arm / label / f"{stage}_{variant}.csv", spec["score"])
                  for label in labels]
        episodes = sorted(tables[0])
        if any(sorted(t) != episodes for t in tables):
            raise ValueError(f"{arm} {stage} {variant}: the evaluations hold different episodes")
        return episodes, np.mean([[t[e] for e in episodes] for t in tables], axis=0)

    result = {"spec": {k: spec[k] for k in ("atlas", "model", "inspection", "seeds", "variants", "episodes", "score",
                                            "baseline", "stages", "rule")}, "stages": {}}
    for stage in spec["stages"]:
        base = {v: seed_mean(spec["baseline"], stage, v, seeds) for v in spec["variants"]}
        rows = []
        for arm in spec["arms"]:
            for labels, name in ((seeds, arm), (["ensemble"], f"{arm}+ensemble")):
                row = {"candidate": name, "arm": arm, "ensemble": labels == ["ensemble"], "mean": {}, "gain": {}}
                for variant in spec["variants"]:
                    episodes, values = seed_mean(arm, stage, variant, labels)
                    if episodes != base[variant][0]:
                        raise ValueError(f"{name} {stage} {variant}: other episodes than the baseline's")
                    row["mean"][variant] = float(values.mean())
                    row["gain"][variant] = paired_gain(values, base[variant][1], bootstrap=rule["bootstrap"],
                                                       seed=rule["seed"])
                row["passes"] = name != spec["baseline"] and decide(row["gain"], rule)
                rows.append(row)
        winners = sorted((r for r in rows if r["passes"]), key=lambda r: -r["gain"][rule["renderer"]]["gain"])
        result["stages"][stage] = {"candidates": rows, "winners": [r["candidate"] for r in winners]}
    return result


def markdown(summary: dict) -> str:
    rule, variants = summary["spec"]["rule"], summary["spec"]["variants"]
    lines = [f"Screen of {summary['spec']['model']}: {summary['spec']['score']} score, {len(summary['spec']['seeds'])} "
             f"policy seeds, {summary['spec']['episodes']} episodes; baseline {summary['spec']['baseline']}; rule: "
             f"{rule['renderer']} up by at least {100 * rule['min_gain']:.1f} points with the interval above 0, any "
             f"{rule['guard']} loss smaller than the gain.", ""]
    for stage, block in summary["stages"].items():
        lines += [f"## {stage.upper()}", "", "| Candidate | " + " | ".join(f"{v} (gain [95 %])" for v in variants)
                  + " | Passes |", "|---|" + "---|" * len(variants) + "---|"]
        for row in block["candidates"]:
            cells = [f"{100 * row['mean'][v]:.1f} ({100 * row['gain'][v]['gain']:+.1f} "
                     f"[{100 * row['gain'][v]['low']:+.1f}, {100 * row['gain'][v]['high']:+.1f}])" for v in variants]
            lines.append(f"| {row['candidate']} | " + " | ".join(cells) + f" | {'yes' if row['passes'] else ''} |")
        lines += ["", f"Winners: {', '.join(block['winners']) or 'none'}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4, help="arm-seed runs side by side")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    spec = read_spec(args.spec)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "spec.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    tasks = [(arm, seed) for arm in spec["arms"] for seed in spec["seeds"]]
    started = time.perf_counter()

    def timed(arm, seed):
        begun = time.perf_counter()
        train_and_evaluate(spec, args.out, arm, seed, args.device)
        return time.perf_counter() - begun

    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        futures = {pool.submit(timed, arm, seed): (arm, seed) for arm, seed in tasks}
        for done, future in enumerate(as_completed(futures), 1):     # throughput, for sizing the next screen
            arm, seed = futures[future]
            print(f"[screen] {arm} s{seed}: trained and evaluated in {future.result() / 60:.1f} min; "
                  f"{len(tasks) - done} of {len(tasks)} left; {(time.perf_counter() - started) / 60:.1f} min in, "
                  f"{args.jobs} at a time", flush=True)
        jobs = [pool.submit(evaluate, spec, args.out, arm, "ensemble",
                            [args.out / "runs" / arm / f"s{seed}" / f"{stage}.pt" for seed in spec["seeds"]], stage,
                            args.device) for arm in spec["arms"] for stage in spec["stages"]]
        for future in jobs:
            future.result()
    summary = summarize(spec, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown(summary) + "\n", encoding="utf-8")
    print(json.dumps({stage: block["winners"] for stage, block in summary["stages"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
