"""R2P sweep sizing: measured cost from a harness attempt, matrix validation, cells and totals."""

from autonomous.evaluation import sweep_plan as sp
from pathlib import Path
import csv
import json
import pytest


CONFIG = {"name": "t", "dimensions": {"policy": ["scripted", "bc"], "render": ["rasterized", "path_traced"]},
          "episodes_per_cell": 100, "max_steps": 1000, "eval_seed_start": 600000, "training_seeds": [50, 51],
          "gpu_slices": 6}


def _attempt(tmp_path: Path, *, accepted=True) -> Path:
    """Two arms of one pair: rasterized 0.1 s/step, path-traced 0.5 s/step, 2,000 steps over two episodes."""
    root = tmp_path / "attempt"
    (root / "exports").mkdir(parents=True)
    with (root / "exports" / "episode_records.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id", "arm", "mode", "episode_id", "steps"])
        for arm in ("rasterized", "path_traced"):
            writer.writerows([["p1", arm, "closed_loop", 1, 1200], ["p1", arm, "closed_loop", 2, 800]])
    for arm, wall in (("rasterized", 200.0), ("path_traced", 1000.0)):
        folder = root / "pairs" / "p1" / arm
        folder.mkdir(parents=True)
        (folder / "arm_receipt.json").write_text(json.dumps({"accepted": accepted, "wall_s": wall}))
        (folder / "frames.bin").write_bytes(b"x" * (2000 * (10 if arm == "path_traced" else 2)))
    return root


def test_measured_cost_is_per_step_from_accepted_arms(tmp_path):
    cost = sp.measured_cost(_attempt(tmp_path))
    assert cost["rasterized"]["seconds_per_step"] == pytest.approx(0.1)
    assert cost["path_traced"]["seconds_per_step"] == pytest.approx(0.5)
    assert cost["path_traced"]["episodes"] == 2 and cost["path_traced"]["bytes_per_step"] > 10


def test_unaccepted_arms_are_refused(tmp_path):
    with pytest.raises(ValueError, match="accepted arms"):
        sp.measured_cost(_attempt(tmp_path, accepted=False))


def test_plan_cells_and_totals(tmp_path):
    plan = sp.plan_matrix(CONFIG, sp.measured_cost(_attempt(tmp_path)))
    assert plan["cell_count"] == 4 and plan["totals"]["episodes"] == 400
    pt = [c for c in plan["cells"] if c["render"] == "path_traced"][0]
    assert pt["wall_hours"] == pytest.approx(100 * 1000 * 0.5 / 3600)
    assert pt["slice_hours"] == pytest.approx(pt["wall_hours"] * 6)
    assert (pt["seed_first"], pt["seed_last"]) == (600000, 600099)
    sp.write_plan(plan, tmp_path / "out")
    assert len(list(csv.DictReader((tmp_path / "out" / "cells.csv").open()))) == 4
    assert "4 cells x 100 episodes" in (tmp_path / "out" / "summary.md").read_text()


@pytest.mark.parametrize("change,message", [
    ({"episodes_per_cell": 99}, "below the R2P bar"),
    ({"training_seeds": [600010]}, "overlap training seeds"),
    ({"dimensions": {"policy": ["scripted"], "render": ["rasterized"]}}, "paired conditions"),
    ({"dimensions": {"policy": ["bc", "bc"], "render": ["rasterized", "path_traced"]}}, "distinct levels"),
    ({"gpu_slices": 0}, "gpu_slices"),
])
def test_invalid_matrices_are_refused(change, message):
    assert any(message in p for p in sp.validate_config({**CONFIG, **change}))


def test_bar_is_a_knob_that_only_raises_the_floor(monkeypatch):
    monkeypatch.setenv("R2P_EVAL_EPISODES", "150")
    assert any("below the R2P bar 150" in p for p in sp.validate_config(CONFIG))


def test_shipped_pilot_proposal_is_valid():
    path = Path(sp.__file__).with_name("sweeps") / "r2p_pilot_v1.json"
    assert sp.validate_config(json.loads(path.read_text())) == []


def test_cli(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps(CONFIG))
    assert sp.main(["--config", str(tmp_path / "c.json"), "--attempt", str(_attempt(tmp_path)),
                    "--out", str(tmp_path / "o")]) == 0
    (tmp_path / "bad.json").write_text(json.dumps({**CONFIG, "episodes_per_cell": 10}))
    assert sp.main(["--config", str(tmp_path / "bad.json"), "--attempt", str(tmp_path / "attempt"),
                    "--out", str(tmp_path / "o2")]) == 2
