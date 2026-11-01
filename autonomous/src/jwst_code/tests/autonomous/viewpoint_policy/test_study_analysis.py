"""The viewpoint-policy study driver and its analysis: a small study trains, evaluates and resumes through the real
learn.py steps; a failing step stops its run and is reported; the analysis pairs episodes and runs, and its verdict
follows the study plan's rule."""
from __future__ import annotations

import contextlib
import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from autonomous.viewpoint_policy import analysis, learn, study  # noqa: E402
from autonomous.viewpoint_policy.atlas import CLASSES, Atlas  # noqa: E402
from tests.autonomous.viewpoint_policy.test_viewpoint_policy import synthetic_atlas  # noqa: E402

SMALL = ["--candidates", "24", "--budget-m", "150", "--bc-iterations", "1", "--bc-episodes", "24", "--bc-epochs", "2",
         "--ppo-updates", "1", "--ppo-episodes", "12", "--critic-warmup", "1"]


def in_process(command, log) -> int:
    """The real learn.py step in this process (one worker, so global seeding stays per step)."""
    with contextlib.redirect_stdout(log):
        try:
            return learn.main(command)
        except Exception as error:                      # what a crashed step's process would exit with
            log.write(f"{type(error).__name__}: {error}\n")
            return 1


def study_atlas(path):
    base = synthetic_atlas(noise=0.1)
    images = base.features["m"]
    rng = np.random.default_rng(5)
    variants = {**images, "dr0": images["raster"] + 0.05 * rng.random(images["raster"].shape).astype(np.float32),
                "dr1": images["rt"]}
    atlas = Atlas(base.directions, base.standoff_m, base.visible, base.sample_region,
                  {"base_s50": variants, "dr_s50": {key: value * 0.9 for key, value in variants.items()}},
                  {"kind": "synthetic"})
    atlas.save(path)
    return path


def argv(atlas_path, out, *extra):
    return [str(atlas_path), str(out), "--arms", "none", "full", "blind", "--perception-seeds", "50",
            "--policy-seeds", "0", "--workers", "1", "--episodes", "12", "--device", "cpu", "--dr-variants", "dr0",
            "dr1", *extra, "--learn-args", *SMALL]


def test_the_study_trains_evaluates_resumes_and_analyses(tmp_path, capsys):
    atlas_path = study_atlas(tmp_path / "atlas.npz")
    out = tmp_path / "study"
    assert study.main(argv(atlas_path, out), runner=in_process) == 0
    progress = json.loads((out / "progress.json").read_text())
    assert progress["failed"] == [] and progress["done_steps"] == progress["total_steps"] == 3 * 8 + 1
    for name in ("none/s50_p0", "full/s50_p0", "blind/p0"):
        for stage in ("bc", "ppo"):
            assert (out / "runs" / name / f"{stage}.pt").is_file()
            for condition in ("raster", "rt", "pt"):
                with (out / "evals" / name / f"{stage}_{condition}.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                assert [int(r["seed"]) for r in rows] == list(learn.EVAL_SEEDS + np.arange(12))
    assert not list(out.rglob("*.tmp"))
    full = json.loads((out / "runs" / "full" / "s50_p0" / "bc.json").read_text())
    assert full["sizes"] == {"iterations": 1, "episodes": 24, "epochs": 2} and full["model"] == "dr_s50"
    assert full["settings"]["variants"] == ["dr0", "dr1"] and not full["settings"]["blind"]
    assert json.loads((out / "runs" / "blind" / "p0" / "ppo.json").read_text())["settings"]["blind"]
    # a blind policy sees no image, so every rendering condition gives it the same episodes
    blind = [(out / "evals" / "blind" / "p0" / f"ppo_{c}.csv").read_text() for c in ("raster", "rt", "pt")]
    assert blind[0] == blind[1] == blind[2]

    # a restart redoes nothing
    stamps = {path: path.stat().st_mtime_ns for path in out.rglob("*") if path.suffix in (".pt", ".csv")}
    assert study.main(argv(atlas_path, out), runner=in_process) == 0
    again = json.loads((out / "progress.json").read_text())
    assert again["skipped_steps"] == again["total_steps"] and again["done_steps"] == 0
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in stamps.items())
    capsys.readouterr()
    assert study.main(argv(atlas_path, out, "--dry-run")) == 0
    assert all(line.startswith("done ") for line in capsys.readouterr().out.splitlines())

    assert analysis.main([str(out), "--n-boot", "1000"]) == 0
    result = json.loads((out / "analysis" / "policy_results.json").read_text())
    kinds = {(row["kind"], row["arm"], row["reference"]) for row in result["rows"]}
    assert {("coverage", "none", ""), ("gap", "full", ""), ("effect", "full", "none"), ("divergence", "none", ""),
            ("image_value", "full", "blind"), ("expert", "expert", "")} <= kinds
    # a blind policy flies the same poses under every renderer: no divergence
    blind_split = [row for row in result["rows"] if row["kind"] == "divergence" and row["arm"] == "blind"]
    assert blind_split and all(row["estimate"] == 0 for row in blind_split)
    assert result["verdict"]["verdict"] and "Verdict" in (out / "analysis" / "summary.md").read_text()
    with pytest.raises(SystemExit):
        analysis.main([str(out), "--n-boot", "10"])         # below the team's R2P_BOOTSTRAP_N


def test_a_failing_step_stops_its_run_and_is_reported(tmp_path):
    atlas_path = study_atlas(tmp_path / "atlas.npz")
    out = tmp_path / "study"
    code = study.main(argv(atlas_path, out, "--base-prefix", "nobody"), runner=in_process)
    progress = json.loads((out / "progress.json").read_text())
    assert code == 1
    assert {(f["run"], f["step"]) for f in progress["failed"]} == {("none/s50_p0", "bc"), ("blind/p0", "bc"),
                                                                    ("expert", "expert")}
    assert not (out / "runs" / "none" / "s50_p0" / "ppo.pt").exists()
    assert (out / "runs" / "full" / "s50_p0" / "ppo.pt").is_file()       # other runs carry on
    assert "no features of perception model 'nobody_s50'" in (out / "logs" / "none__s50_p0.log").read_text()


# ========================================================================================================
# ANALYSIS ARITHMETIC AND VERDICT
# ========================================================================================================
EPISODES = 40


def write_eval(path, coverage, poses=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "coverage", "views", "travel_m", *(f"coverage_{c}" for c in CLASSES),
                         *(["poses"] if poses else [])])
        for k, value in enumerate(coverage):
            writer.writerow([learn.EVAL_SEEDS + k, value, 10, 100.0, *([value] * len(CLASSES)),
                             *([poses[k]] if poses else [])])


def write_study(root, levels, blind=0.6, noise=0.01):
    """levels: {arm: {condition: coverage}}; two runs per arm, per-episode noise shared by every arm and condition
    (episode difficulty), plus a small per-run offset."""
    rng = np.random.default_rng(0)
    difficulty = noise * rng.normal(size=EPISODES)
    for arm, by_condition in levels.items():
        for r, run in enumerate(("s50_p0", "s51_p0")):
            for condition, level in by_condition.items():
                write_eval(root / "evals" / arm / run / f"ppo_{condition}.csv", level + 0.001 * r + difficulty)
    for condition in ("raster", "rt", "pt"):
        write_eval(root / "evals" / "blind" / "p0" / f"ppo_{condition}.csv", blind + difficulty)
    write_eval(root / "evals" / "expert.csv", 0.9 + difficulty)
    return analysis.load(root)


def rows_of(data):
    rows = analysis.analyse(data, n_boot=1000)
    return {(r["kind"], r["arm"], r["reference"], r["metric"]): r for r in rows if r["stage"] in ("ppo", "")}, rows


def test_the_analysis_pairs_episodes_and_runs_and_applies_the_rule(tmp_path):
    none = {"raster": 0.80, "rt": 0.78, "pt": 0.70}
    data = write_study(tmp_path / "a", {"none": none, "full": {"raster": 0.80, "rt": 0.80, "pt": 0.79}})
    index, rows = rows_of(data)
    gap = index[("gap", "none", "", "pt-raster")]
    assert gap["estimate"] == pytest.approx(-0.10) and gap["hi"] < 0 and gap["runs_same_sign"] == 2
    effect = index[("effect", "full", "none", "coverage_pt")]
    assert effect["estimate"] == pytest.approx(0.09)
    # shared episode difficulty cancels in every paired difference: the interval collapses onto the estimate
    assert effect["lo"] == pytest.approx(0.09) and effect["hi"] == pytest.approx(0.09)
    assert index[("effect", "full", "none", "gap_pt-raster")]["estimate"] == pytest.approx(0.09)
    assert index[("effect", "full", "none", "gap_closed_pt-raster")]["estimate"] == pytest.approx(0.09)
    assert index[("image_value", "none", "blind", "coverage_raster")]["estimate"] == pytest.approx(0.2005)
    difficulty = np.mean(0.01 * np.random.default_rng(0).normal(size=EPISODES))
    coverage = index[("coverage", "none", "", "raster")]
    assert coverage["estimate"] == pytest.approx(0.8005 + difficulty) and coverage["lo"] < coverage["estimate"] < \
        coverage["hi"] and coverage["run_max"] - coverage["run_min"] == pytest.approx(0.001)
    assert index[("expert", "expert", "", "coverage")]["estimate"] == pytest.approx(0.9 + difficulty)
    assert analysis.verdict(rows)["verdict"] == "improves"

    worse = write_study(tmp_path / "b", {"none": none, "full": {"raster": 0.80, "rt": 0.78, "pt": 0.65}})
    assert analysis.verdict(rows_of(worse)[1])["verdict"] == "worse"
    # PT gains a little and the gap closes, but Raster falls by more than PT gains: a harm outranks the gain
    trade = write_study(tmp_path / "c", {"none": none, "full": {"raster": 0.70, "rt": 0.78, "pt": 0.705}})
    decision = analysis.verdict(rows_of(trade)[1])
    assert decision["verdict"] == "worse" and decision["harms"] == [
        "Raster coverage falls by more than path-traced coverage gains"]
    blind = write_study(tmp_path / "d", {"none": none, "full": none}, blind=0.85)
    assert analysis.verdict(rows_of(blind)[1])["verdict"].startswith("not applicable")
    flat = {"raster": 0.8, "rt": 0.8, "pt": 0.8}
    no_gap = write_study(tmp_path / "e", {"none": flat, "full": flat})
    assert analysis.verdict(rows_of(no_gap)[1])["verdict"].startswith("no gap")


def test_divergence_counts_the_episodes_whose_flown_poses_differ(tmp_path):
    flown = [f"{k} {k + 1}" for k in range(EPISODES)]
    for arm, share in (("none", 0.5), ("full", 0.1)):
        changed = [poses + (" 99" if k < share * EPISODES else "") for k, poses in enumerate(flown)]
        for run in ("s50_p0", "s51_p0"):
            write_eval(tmp_path / "evals" / arm / run / "ppo_raster.csv", np.full(EPISODES, 0.8), flown)
            write_eval(tmp_path / "evals" / arm / run / "ppo_pt.csv", np.full(EPISODES, 0.7), changed)
    index, _ = rows_of(analysis.load(tmp_path))
    assert index[("divergence", "none", "", "pt-raster")]["estimate"] == pytest.approx(0.5)
    assert index[("divergence", "full", "", "pt-raster")]["estimate"] == pytest.approx(0.1)
    assert index[("effect", "full", "none", "divergence_pt-raster")]["estimate"] == pytest.approx(-0.4)


def test_the_analysis_refuses_unpaired_episodes(tmp_path):
    write_study(tmp_path, {"none": {"raster": 0.8, "rt": 0.8, "pt": 0.7}})
    path = tmp_path / "evals" / "none" / "s50_p0" / "ppo_pt.csv"
    text = path.read_text().replace(str(learn.EVAL_SEEDS + 3), str(learn.EVAL_SEEDS + 999), 1)
    path.write_text(text)
    with pytest.raises(ValueError, match="other evaluation episodes"):
        analysis.load(tmp_path)
