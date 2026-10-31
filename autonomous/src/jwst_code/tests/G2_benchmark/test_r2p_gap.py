"""The perception R2P gap: renderer gaps, arm means, paired comparisons and their intervals on synthetic per-frame
tables whose pooled IoUs are known exactly."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from G2_benchmark.eval import r2p_gap as G
from G2_benchmark.eval import summary as S
from G2_benchmark.eval.score import read_per_frame


NAMES = ["background", "mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli",
         "inspector"]


def _matrix(correct: int, wrong: int) -> np.ndarray:
    """A confusion with mirror (1) and bus (4) truth: correct pixels on the diagonal, wrong ones called background."""
    matrix = np.zeros((10, 10), dtype=np.int64)
    matrix[0, 0] = 500
    for c in (1, 4):
        matrix[c, c], matrix[c, 0] = correct, wrong
    return matrix


def _write(path, eval_set, models: dict, views=12, renderers=("rt", "pt", "raster")):
    """per_frame.csv with one row per model x view x renderer; models {id: {renderer: (correct, wrong)}}."""
    fields = ["model_id", "eval_set", "mask_scope", "duplicate_of", "seen", "row_id", "physical_view_id",
              "renderer", "view_cluster", *[f"gt_px_{name}" for name in NAMES], "confusion"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for model, by_renderer in models.items():
            for view in range(views):
                for renderer in renderers:
                    matrix = _matrix(*by_renderer[renderer])
                    for scope in ("own", "consensus"):
                        writer.writerow({"model_id": model, "eval_set": eval_set, "mask_scope": scope,
                                         "duplicate_of": "", "seen": "true", "row_id": f"c:{view}:{renderer}",
                                         "physical_view_id": f"c:{view}", "renderer": renderer,
                                         "view_cluster": f"k{view // 2}",
                                         **{f"gt_px_{name}": int(matrix[c].sum()) for c, name in enumerate(NAMES)},
                                         "confusion": " ".join(str(v) for v in matrix.reshape(-1))})
    return path


# IoU of a class here is correct / (correct + wrong): 90/100 = 0.9, 60/100 = 0.6 and so on.
BASE = {"rt": (80, 20), "pt": (60, 40), "raster": (90, 10)}           # gap pt - raster = -0.3
RANDOMIZED = {"rt": (85, 15), "pt": (80, 20), "raster": (88, 12)}     # gap pt - raster = -0.08


def _rows(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def _find(rows, **match):
    found = [row for row in rows if all(row[key] == value for key, value in match.items())]
    assert len(found) == 1, (match, len(found))
    return found[0]


def test_gaps_arm_means_and_paired_differences_are_exact_on_known_tables(tmp_path):
    models = {"unet_ft/base_s1": BASE, "unet_ft/base_s2": BASE, "unet_ft/dr_s1": RANDOMIZED,
              "unet_ft/dr_s2": RANDOMIZED}
    per_frame = _write(tmp_path / "test.csv", "test", models)
    arms = {"baseline": ["unet_ft/base_s1", "unet_ft/base_s2"], "randomized": ["unet_ft/dr_s1", "unet_ft/dr_s2"]}
    paths = G.write_gaps([per_frame], arms, "baseline", tmp_path / "out", n_boot=200)
    rows = _rows(paths["csv"])
    base = _find(rows, row_kind="arm", arm="baseline", metric="mIoU_8class", quantity="gap_pt_minus_raster")
    assert float(base["value"]) == pytest.approx(-0.3) and base["n_models"] == "2" and base["n_views"] == "12"
    # every view is the same, so every resample equals the point value
    assert float(base["ci_lo"]) == pytest.approx(-0.3) and float(base["ci_hi"]) == pytest.approx(-0.3)
    randomized = _find(rows, row_kind="arm", arm="randomized", metric="mIoU_8class", quantity="gap_pt_minus_raster")
    assert float(randomized["value"]) == pytest.approx(-0.08)
    difference = _find(rows, row_kind="difference", arm="randomized", metric="mIoU_8class",
                       quantity="gap_pt_minus_raster")
    assert float(difference["value"]) == pytest.approx(0.22) and difference["reference_arm"] == "baseline"
    assert float(difference["pair_min"]) == pytest.approx(0.22) and difference["pairs_same_sign"] == "true"
    score = _find(rows, row_kind="difference", arm="randomized", metric="mIoU_core", quantity="score_pt")
    assert float(score["value"]) == pytest.approx(0.2)                  # 0.8 - 0.6 on mirror and bus
    assert float(_find(rows, row_kind="model", model_id="unet_ft/dr_s2", metric="IoU_bus",
                       quantity="score_raster")["value"]) == pytest.approx(0.88)
    assert {row["quantity"] for row in rows} == {"score_rt", "score_pt", "score_raster", "gap_pt_minus_raster",
                                                 "gap_rt_minus_raster", "gap_pt_minus_rt"}
    sidecar = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert sidecar["arms"] == arms and sidecar["inputs"][0]["path"] == str(per_frame)
    assert len(sidecar["inputs"][0]["sha256"]) == 64 and len(sidecar["rows"]) == len(rows)


def test_intervals_resample_view_clusters_with_the_same_draws_for_every_model(tmp_path):
    rng = np.random.default_rng(3)
    path = tmp_path / "val.csv"
    base = {(view, renderer): int(rng.integers(50, 95)) for view in range(40) for renderer in ("pt", "raster")}
    rows = []
    for model, boost in (("a", 0), ("b", 5)):
        for view in range(40):
            for renderer in ("pt", "raster"):
                correct = base[(view, renderer)] + (boost if renderer == "pt" else 0)
                matrix = _matrix(correct, 100 - min(correct, 100))
                rows.append({"model_id": model, "eval_set": "val", "mask_scope": "own", "duplicate_of": "",
                             "seen": "true", "row_id": f"c:{view}:{renderer}", "physical_view_id": f"c:{view}",
                             "renderer": renderer, "view_cluster": f"k{view // 4}",
                             **{f"gt_px_{name}": int(matrix[c].sum()) for c, name in enumerate(NAMES)},
                             "confusion": " ".join(str(v) for v in matrix.reshape(-1))})
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    out = G.write_gaps([path], {"a": ["a"], "b": ["b"]}, "a", tmp_path / "out", n_boot=500, seed=7)
    result = _rows(out["csv"])
    gap = _find(result, row_kind="arm", arm="a", metric="mIoU_8class", quantity="gap_pt_minus_raster")
    assert float(gap["ci_lo"]) < float(gap["value"]) < float(gap["ci_hi"]) and gap["n_clusters"] == "10"
    # recompute model a's pt draws by hand with summary's bootstrap: the same seed and clusters give the same draws
    frames = [row for row in read_per_frame(path) if row["model_id"] == "a"]
    clusters = sorted({row["view_cluster"] for row in frames})
    boot = S.bootstrap_sums(S.cluster_matrices(frames, clusters, ["pt", "raster"]), 500, 7)
    draws = S.mean_iou(boot[:, 0], G.metric_ids(NAMES)["mIoU_8class"]) - S.mean_iou(boot[:, 1],
                                                                                     G.metric_ids(NAMES)["mIoU_8class"])
    assert (float(gap["ci_lo"]), float(gap["ci_hi"])) == pytest.approx(S.percentile_ci(draws))
    difference = _find(result, row_kind="difference", arm="b", metric="mIoU_8class", quantity="score_pt")
    assert float(difference["ci_lo"]) > 0                                     # b sees 5 more pixels right on every view


def test_inputs_must_pair_and_outputs_must_be_new(tmp_path):
    per_frame = _write(tmp_path / "test.csv", "test", {"m1": BASE, "m2": RANDOMIZED})
    short = _write(tmp_path / "short.csv", "test", {"m3": BASE}, views=11)
    with pytest.raises(ValueError, match="same frames"):
        G.write_gaps([per_frame, short], {"x": ["m1", "m3"]}, None, tmp_path / "a", n_boot=10)
    with pytest.raises(ValueError, match="no per-frame rows"):
        G.write_gaps([per_frame], {"x": ["m1", "missing"]}, None, tmp_path / "b", n_boot=10)
    with pytest.raises(ValueError, match="pair them by position"):
        G.write_gaps([per_frame], {"x": ["m1"], "y": ["m1", "m2"]}, "x", tmp_path / "c", n_boot=10)
    with pytest.raises(ValueError, match="reference arm"):
        G.write_gaps([per_frame], {"x": ["m1"]}, "z", tmp_path / "d", n_boot=10)
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "file").write_text("x")
    with pytest.raises(FileExistsError):
        G.write_gaps([per_frame], {"x": ["m1"]}, None, tmp_path / "used", n_boot=10)


def test_two_renderer_eval_sets_write_only_their_own_gap(tmp_path):
    per_frame = _write(tmp_path / "optionb.csv", "optionb", {"m1": BASE, "m2": RANDOMIZED}, renderers=("rt", "pt"))
    rows = _rows(G.write_gaps([per_frame], {"x": ["m1"], "y": ["m2"]}, "x", tmp_path / "out", n_boot=20)["csv"])
    assert {row["quantity"] for row in rows} == {"score_rt", "score_pt", "gap_pt_minus_rt"}
    assert float(_find(rows, row_kind="arm", arm="x", metric="mIoU_8class",
                       quantity="gap_pt_minus_rt")["value"]) == pytest.approx(-0.2)


def test_cli_writes_both_files(tmp_path):
    per_frame = _write(tmp_path / "test.csv", "test", {"m1": BASE, "m2": RANDOMIZED})
    assert G.main(["--per-frame", str(per_frame), "--arm", "x=m1", "--arm", "y=m2", "--reference", "x", "--out",
                   str(tmp_path / "out"), "--n-boot", "20"]) == 0
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [G.CSV_NAME, G.JSON_NAME]
    with pytest.raises(SystemExit):
        G.main(["--per-frame", str(per_frame), "--arm", "x=m1,m1", "--out", str(tmp_path / "bad")])
