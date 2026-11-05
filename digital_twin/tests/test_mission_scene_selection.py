"""The mission scene's scenario rule: the largest drawn damage per family among single scenes, the combined scene with the most drawn damages, one variant per labeled root."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location("assemble_mission_scene_v2", Path(__file__).resolve().parents[1] / "tools" / "assemble_mission_scene_v2.py")
assemble = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assemble)


def _release(tmp_path: Path) -> dict:
    rows = [
        ("crater_small", "single", "micrometeoroid_crater", True, 0.001),
        ("crater_large", "single", "micrometeoroid_crater", True, 0.004),
        ("crater_hidden", "single", "micrometeoroid_crater", False, 0.009),
        ("tear_a", "single", "sunshield_tear", True, 0.3),
        ("combo_small", "combined", "micrometeoroid_crater", True, 0.002),
        ("combo_big", "combined", "micrometeoroid_crater", True, 0.002),
        ("combo_big", "combined", "sunshield_tear", True, 0.3),
    ]
    pd.DataFrame(rows, columns=["scene", "scene_kind", "family_class", "drawn", "characteristic_size_m"]).to_csv(tmp_path / "ANOMALIES.csv", index=False)
    scenes = sorted({(r[0], r[1]) for r in rows})
    pd.DataFrame([{"scene": s, "kind": k, "path": f"{k}/{s}"} for s, k in scenes]).to_csv(tmp_path / "SCENES.csv", index=False)
    for scene, kind in scenes:
        folder = tmp_path / kind / scene
        folder.mkdir(parents=True)
        names = ["anomaly_scene_arrested_labeled.usda", "anomaly_scene_recorded_labeled.usda"] if scene == "tear_a" else ["anomaly_scene_labeled.usda"]
        for name in names:
            (folder / name).write_text("#usda 1.0\n", encoding="utf-8")
    return {"release": str(tmp_path), "table": "ANOMALIES.csv", "labeled_root_glob": "anomaly_scene*_labeled.usda"}


def test_rule_picks_largest_drawn_single_per_family_and_the_fullest_combined(tmp_path: Path) -> None:
    picks = assemble.select_scenarios(_release(tmp_path))
    assert [p["variant"] for p in picks] == ["crater_large", "tear_a__arrested", "tear_a__recorded", "combo_big"]


def test_undrawn_damage_never_selects_a_scene(tmp_path: Path) -> None:
    picks = assemble.select_scenarios(_release(tmp_path))
    assert "crater_hidden" not in {p["scene"] for p in picks}
