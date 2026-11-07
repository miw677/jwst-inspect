"""Fine-tuning screens (screen.py): arms x policy seeds trained and evaluated through learn.py, each arm's seed
ensemble, paired gains over the baseline with a bootstrap interval, the rule fixed in the spec, and a rerun that
redoes nothing (CPU)."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from autonomous.viewpoint_policy import screen  # noqa: E402
from tests.autonomous.viewpoint_policy.test_viewpoint_policy import synthetic_atlas, synthetic_evidence  # noqa: E402


def test_the_rule_needs_a_gain_with_its_interval_above_zero_and_a_smaller_guard_loss():
    base = np.linspace(0.5, 0.7, 200)
    rule = dict(screen.RULE_DEFAULTS)
    gain = screen.paired_gain(base + 0.01, base, bootstrap=200, seed=1)
    assert gain["gain"] == pytest.approx(0.01) and gain["low"] == pytest.approx(0.01) and gain["episodes"] == 200
    small_loss = screen.paired_gain(base - 0.004, base, bootstrap=200, seed=1)
    assert screen.decide({"pt": gain, "raster": small_loss}, rule)
    large_loss = screen.paired_gain(base - 0.02, base, bootstrap=200, seed=1)
    assert not screen.decide({"pt": gain, "raster": large_loss}, rule)          # the Raster loss exceeds the gain
    tiny = screen.paired_gain(base + 0.003, base, bootstrap=200, seed=1)
    assert not screen.decide({"pt": tiny, "raster": small_loss}, rule)           # below the minimum gain
    noisy = screen.paired_gain(base + np.random.default_rng(0).normal(0.006, 0.2, 200), base, bootstrap=200, seed=1)
    assert noisy["low"] < 0 and not screen.decide({"pt": noisy, "raster": small_loss}, rule)


def write_spec(tmp_path, **changes):
    atlas = synthetic_atlas(noise=0.1)
    atlas_path, evidence_path = tmp_path / "atlas.npz", tmp_path / "evidence.npz"
    atlas.save(atlas_path)
    synthetic_evidence(atlas).save(evidence_path)
    task = ["--candidates", "24", "--budget-m", "150"]
    spec = {"schema": screen.SPEC_SCHEMA, "atlas": str(atlas_path), "model": "m", "inspection": str(evidence_path),
            "train": [*task, "--variants", "raster"], "bc": ["--bc-iterations", "1", "--bc-episodes", "16",
                                                               "--bc-epochs", "1"],
            "ppo": ["--ppo-updates", "1", "--ppo-episodes", "16", "--ppo-batch", "64", "--critic-warmup", "1"],
            "evaluate": task, "arms": {"baseline": {}, "floor": {"train": ["--feature-floor", "0.05"],
                                                                    "evaluate": ["--feature-floor", "0.05"]}},
            "baseline": "baseline", "seeds": [0, 1], "variants": ["raster", "pt"], "episodes": 6,
            "rule": {"bootstrap": 100}, **changes}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def scores(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(r["seed"]): 0.5 * (float(r["geometric_coverage"]) + float(r["accepted_coverage"]))
                for r in csv.DictReader(stream)}


def test_a_screen_trains_evaluates_compares_and_resumes(tmp_path, capsys):
    spec, out = write_spec(tmp_path), tmp_path / "screen"
    assert screen.main([str(spec), str(out), "--jobs", "2", "--device", "cpu"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[screen]")]
    assert len(lines) == 4 and "0 of 4 left" in lines[-1]                     # one per arm and seed, as each ends
    for arm in ("baseline", "floor"):
        for seed in (0, 1):
            run = out / "runs" / arm / f"s{seed}"
            assert (run / "bc.pt").is_file() and (run / "ppo.pt").is_file()
            settings = torch.load(run / "ppo.pt", weights_only=False)["provenance"]["settings"]
            assert settings["feature_floor"] == (0.05 if arm == "floor" else 0.0)
        for label in ("s0", "s1", "ensemble"):
            for stage in ("bc", "ppo"):
                for variant in ("raster", "pt"):
                    assert (out / "evals" / arm / label / f"{stage}_{variant}.csv").is_file()
    ensemble_log = (out / "evals" / "floor" / "ensemble" / "ppo_pt.log").read_text(encoding="utf-8")
    record = json.loads(ensemble_log.strip().splitlines()[-1])
    assert record["policy"] == [str(out / "runs" / "floor" / f"s{s}" / "ppo.pt") for s in (0, 1)]
    assert record["settings"]["feature_floor"] == 0.05

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = {r["candidate"]: r for r in summary["stages"]["ppo"]["candidates"]}
    assert sorted(rows) == ["baseline", "baseline+ensemble", "floor", "floor+ensemble"]
    assert rows["baseline"]["gain"]["pt"]["gain"] == 0.0 and not rows["baseline"]["passes"]
    # the floor's gain, recomputed here: per episode, the mean over seeds of floor minus that of the baseline
    seeds = sorted(scores(out / "evals" / "baseline" / "s0" / "ppo_pt.csv"))
    mean = {arm: np.mean([[scores(out / "evals" / arm / f"s{s}" / "ppo_pt.csv")[e] for e in seeds] for s in (0, 1)],
                         axis=0) for arm in ("baseline", "floor")}
    assert rows["floor"]["gain"]["pt"]["gain"] == pytest.approx(float((mean["floor"] - mean["baseline"]).mean()))
    assert rows["floor"]["mean"]["pt"] == pytest.approx(float(mean["floor"].mean()))
    assert rows["floor"]["passes"] == screen.decide(rows["floor"]["gain"], summary["spec"]["rule"])
    assert "## PPO" in (out / "summary.md").read_text(encoding="utf-8")

    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.suffix in (".pt", ".csv")}
    assert screen.main([str(spec), str(out), "--jobs", "2", "--device", "cpu"]) == 0
    assert {p: p.stat().st_mtime_ns for p in stamps} == stamps                 # nothing trained or evaluated again


def test_the_spec_is_checked(tmp_path):
    with pytest.raises(ValueError, match="baseline"):
        screen.read_spec(write_spec(tmp_path, baseline="other"))
    with pytest.raises(ValueError, match="ledger"):
        screen.read_spec(write_spec(tmp_path, inspection=None, score="ledger"))
    with pytest.raises(ValueError, match="evaluated variant"):
        screen.read_spec(write_spec(tmp_path, rule={"renderer": "rt"}))
    with pytest.raises(ValueError, match="unknown keys"):
        screen.read_spec(write_spec(tmp_path, arms={"baseline": {"training": []}}))
    assert screen.read_spec(write_spec(tmp_path, inspection=None))["score"] == "coverage"


def test_a_reusing_arm_evaluates_another_arms_policies_and_the_path_rule_compares_part_way_scores(tmp_path, capsys):
    near = {"reuse": "baseline", "evaluate": ["--near-ratio", "0.5"]}
    spec = write_spec(tmp_path, arms={"baseline": {}, "near": near}, path_rule={"at": 0.75, "tolerance": 0.01})
    out = tmp_path / "screen"
    assert screen.main([str(spec), str(out), "--jobs", "2", "--device", "cpu"]) == 0
    assert not (out / "runs" / "near").exists()                         # the reusing arm trains nothing
    for label in ("s0", "s1", "ensemble"):
        record = json.loads((out / "evals" / "near" / label / "ppo_pt.log").read_text(encoding="utf-8")
                            .strip().splitlines()[-1])
        policies = record["policy"] if isinstance(record["policy"], list) else [record["policy"]]
        assert record["near_ratio"] == 0.5 and all(f"{out}/runs/baseline/" in p for p in policies)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = {r["candidate"]: r for r in summary["stages"]["ppo"]["candidates"]}
    # the path rule's first difference, recomputed: per episode, the seed mean of the near arm's score after 75 % of
    # the budget, minus the seed mean of the baseline's final score
    seeds = sorted(scores(out / "evals" / "baseline" / "s0" / "ppo_pt.csv"))
    early = np.mean([[screen.episode_scores(out / "evals" / "near" / f"s{s}" / "ppo_pt.csv", "ledger", 0.75)[e]
                      for e in seeds] for s in (0, 1)], axis=0)
    final = np.mean([[scores(out / "evals" / "baseline" / f"s{s}" / "ppo_pt.csv")[e] for e in seeds] for s in (0, 1)],
                    axis=0)
    path = rows["near"]["path"]
    assert path["early"]["gain"] == pytest.approx(float((early - final).mean()))
    assert path["early_mean"] == pytest.approx(float(early.mean()))
    assert rows["near"]["path_passes"] == (path["early"]["low"] > -0.01 and path["final"]["low"] > -0.01)
    assert not rows["baseline"]["path_passes"]
    assert "Path rule" in (out / "summary.md").read_text(encoding="utf-8")
    for arms, match in (({"baseline": {}, "near": {"reuse": "missing"}}, "reuses"),
                        ({"baseline": {}, "near": {"reuse": "baseline", "train": ["--blind"]}}, "reuses"),
                        ({"baseline": {}, "a": {"reuse": "baseline"}, "b": {"reuse": "a"}}, "reuses")):
        with pytest.raises(ValueError, match=match):
            screen.read_spec(write_spec(tmp_path, arms=arms))
    for path_rule in ({"renderer": "rt"}, {"at": 1.0}, {"tolerance": 0.0}):
        with pytest.raises(ValueError, match="path_rule"):
            screen.read_spec(write_spec(tmp_path, path_rule=path_rule))
