"""Scoring: confusions with metrics.py's rule, per-frame and pooled values through metrics.summarize, the cluster
bootstrap, the eval folder, model names and the training-set check, comparison.csv gains and before rules, the 22900
check and the delivered Segmenter."""
import csv
import json

import numpy as np
import pytest
import torch

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import decode_mask
from G2_benchmark.dataset.tables import read_dataset, write_csv
from G2_benchmark.eval import compare, score, summary as S
from G2_benchmark.eval.check_22900 import compare_stats, pooled_mean_iou, tp_fp_fn
from G2_benchmark.models import infer, metrics as M
from G2_benchmark.models.checkpoints import save_checkpoint
from G2_benchmark.models.group2_nets import UNet
from G2_benchmark.models.taxonomy import class_table, metric_target
from tests.G2_benchmark.dataset_fixtures import FAMILY_IDS, write_g2_root


TABLE = class_table(FAMILY_IDS)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("eval_score")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    write_dataset(root / "datasets" / "tiny", rows, meta)
    return root / "datasets" / "tiny"


def _checkpoint(path, seed, dataset=None, *, fingerprint=None, train_seeds=(1001, 1002), init_seed=3):
    """A random UNet in our format, trained (by its provenance) on dataset's training split unless fingerprint."""
    torch.manual_seed(seed)
    if fingerprint is None and dataset is not None:
        fingerprint = read_dataset(dataset)[1]["train_fingerprint"]
    save_checkpoint(path, "unet_ft", UNet(10).state_dict(), classes=FAMILY_IDS,
                    provenance={"test": seed, "init_seed": init_seed, "train_fingerprint": fingerprint,
                                "train_seeds": list(train_seeds)})
    return path


def test_confusion_matrix_matches_metrics_confusion():
    rng = np.random.default_rng(0)
    target = rng.choice([0, 1, 3, 7, 8, 9, 255], size=(40, 50)).astype(np.uint8)
    pred = rng.integers(0, 10, size=(40, 50)).astype(np.uint8)
    ours = score.confusion_matrix(torch.from_numpy(pred), torch.from_numpy(target))
    assert np.array_equal(ours, np.array(M.Confusion(10).update(pred, target).m))
    stats = S.pooled([ours])
    confusion = M.Confusion(10).update(pred, target)
    assert all(stats[c]["iou"] == confusion.iou(c) and stats[c]["recall"] == confusion.recall(c) for c in range(10))


def test_score_writes_per_frame_summary_pred_and_overlays(dataset, tmp_path):
    spec = score.contender_spec("unet_ft", _checkpoint(tmp_path / "best.pt", 1, dataset))
    folders = score.score(dataset, "val", [spec], tmp_path / "eval", "cpu", workers=0, n_boot=200)
    folder = folders["unet_ft"]
    assert folder == tmp_path / "eval" / "unet_ft" / "val"
    assert not list(folder.parent.glob(".val.partial-*"))
    frames = score.read_per_frame(folder / score.PER_FRAME_NAME)
    # 4 val views x 3 renderers, each with own and (all three renderers present) consensus masks.
    assert len(frames) == 24 and {row["mask_scope"] for row in frames} == {"own", "consensus"}
    own = [row for row in frames if row["mask_scope"] == "own"]
    first = own[0]
    assert first["pred_path"] == f"pred/{first['flight_id']}/{int(first['step']):08d}/{first['renderer']}.png"
    pred = decode_mask(folder / first["pred_path"])
    gt = metric_target(decode_mask(first["gt_path"]))
    assert np.array_equal(first["matrix"], np.array(M.Confusion(10).update(pred, gt).m))
    assert float(first["mIoU_8class"]) == pytest.approx(
        M.summarize(S.as_confusion(first["matrix"]), TABLE["id2name"], TABLE["scored_names"])["mIoU_core"])
    assert first["seen"] is True and first["view_cluster"].startswith("val/")
    assert first["train_match"] == "true" and first["init_seed"] == "3"
    assert first["train_fingerprint"] == first["dataset_train_fingerprint"]

    with (folder / score.SUMMARY_NAME).open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    pick = {(row["renderer"], row["mask_scope"], row["subset"], row["metric_row"]): row for row in summary}
    pooled = S.as_confusion(np.sum([row["matrix"] for row in own], axis=0))
    head = pick[("all", "own", "all", "mIoU_8class")]
    expected = M.summarize(pooled, TABLE["id2name"], TABLE["scored_names"])["mIoU_core"]
    assert float(head["iou"]) == pytest.approx(expected)
    assert float(pick[("all", "own", "all", "mIoU_all_g2")]["iou"]) == pytest.approx(
        M.summarize(pooled, TABLE["id2name"], TABLE["core_names"])["mIoU_all"])
    sunshield = pick[("all", "own", "all", "sunshield")]
    assert int(sunshield["tp"]) == pooled.m[3][3] and float(sunshield["iou"]) == pytest.approx(pooled.iou(3))
    assert float(head["iou_ci_lo"]) <= float(head["iou"]) <= float(head["iou_ci_hi"])
    assert head["n_clusters"] == "4" and head["reliable"] == "false" and head["renderers"] == "rt|pt|raster"
    assert ("all", "own", "all", "macro_8xR") in pick and ("rt", "own", "all", "macro_8xR") not in pick
    assert ("rt", "own", "gt_ge256", "sunshield") in pick and ("rt", "own", "unseen", "sunshield") not in pick
    assert (folder / "overlays" / "rt" / "sunshield_median.png").is_file()
    assert head["train_match"] == "true" and head["init_seed"] == "3"
    with pytest.raises(FileExistsError):
        score.score(dataset, "val", [spec], tmp_path / "eval", "cpu", workers=0)


def test_score_names_each_model_once_and_checks_its_training_set(dataset, tmp_path):
    first = _checkpoint(tmp_path / "a.pt", 1, dataset)
    second = _checkpoint(tmp_path / "b.pt", 2, dataset, init_seed=1)
    with pytest.raises(ValueError, match="more than once"):
        score.score(dataset, "val", [score.contender_spec("unet_ft", first), score.contender_spec("unet_ft", second)],
                    tmp_path / "eval", "cpu", workers=0)
    tagged = score.contender_spec("unet_ft", second, "seed1")
    assert (tagged.model_id, tagged.variant, tagged.pred_subdir, tagged.init_seed) == (
        "unet_ft/seed1", "seed1", "seed1", 1)
    with pytest.raises(ValueError, match="letters"):
        score.contender_spec("unet_ft", second, "../x")
    folder = score.score(dataset, "val", [score.contender_spec("unet_ft", first), tagged], tmp_path / "eval", "cpu",
                         workers=0, n_boot=50, write_overlays=False)["unet_ft"]
    frames = score.read_per_frame(folder / score.PER_FRAME_NAME)
    paths = {row["model_id"]: row["pred_path"] for row in frames}
    assert sorted(paths) == ["unet_ft", "unet_ft/seed1"]
    assert paths["unet_ft/seed1"].startswith("pred/seed1/") and not paths["unet_ft"].startswith("pred/seed1/")
    assert (folder / paths["unet_ft/seed1"]).is_file() and (folder / paths["unet_ft"]).is_file()

    # Another training split: refused, or scored with train_match false (and left out of comparison.csv); a seed
    # shared with the eval rows is a leak and always refused (the val flight flies seed 2001).
    other = _checkpoint(tmp_path / "c.pt", 3, fingerprint="0" * 64, train_seeds=(3001,))
    with pytest.raises(ValueError, match="allow-train-mismatch"):
        score.score(dataset, "val", [score.contender_spec("unet_ft", other)], tmp_path / "other", "cpu", workers=0)
    leak = _checkpoint(tmp_path / "d.pt", 4, fingerprint="0" * 64, train_seeds=(2001,))
    with pytest.raises(ValueError, match="share seeds"):
        score.score(dataset, "val", [score.contender_spec("unet_ft", leak)], tmp_path / "other", "cpu", workers=0,
                    allow_train_mismatch=True)
    folder = score.score(dataset, "val", [score.contender_spec("unet_ft", other)], tmp_path / "other", "cpu",
                         workers=0, n_boot=50, write_pred=False, allow_train_mismatch=True)["unet_ft"]
    assert {row["train_match"] for row in score.read_per_frame(folder / score.PER_FRAME_NAME)} == {"false"}
    assert {row["train_match"] for row in compare.load_summaries(tmp_path / "other")} == {"false"}
    with compare.write_comparison(tmp_path / "other", n_boot=50).open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == []


def _frames(model_id, model, variant, mode, matrices, clusters):
    return [{"model_id": model_id, "model": model, "variant": variant, "input_mode": mode, "eval_set": "test",
             "split_status": "final", "renderer": renderer, "mask_scope": "own", "seen": k % 2 == 0,
             "view_cluster": f"test/c{clusters[k]:04d}", "duplicate_of": None, "row_id": f"v{k}:{renderer}",
             "matrix": matrices[k][r]} for k in range(len(matrices)) for r, renderer in enumerate(("rt", "pt"))]


def _matrices(seed, n=12):
    rng = np.random.default_rng(seed)
    weight = np.eye(10, dtype=np.int64) * 5 + 1
    return [[rng.integers(0, 50, size=(10, 10)) * weight for _ in range(2)] for _ in range(n)]


def test_block_bootstrap_is_deterministic_and_paired():
    clusters = [k // 2 for k in range(12)]
    frames = _frames("m", "m", "v", "native", _matrices(1), clusters)
    first, second = S.summary_rows(frames, TABLE, n_boot=300), S.summary_rows(frames, TABLE, n_boot=300)
    assert first == second
    names = sorted({frame["view_cluster"] for frame in frames})
    stack = S.cluster_matrices(frames, names, ["rt", "pt"])
    assert stack.shape == (6, 2, 10, 10) and stack.sum() == sum(frame["matrix"].sum() for frame in frames)
    boot = S.bootstrap_sums(stack, 300, 0)
    again = S.bootstrap_sums(stack * 2, 300, 0)
    assert np.array_equal(again, boot * 2)                             # the same draws for the same clusters
    point = S.macro_8xr(stack.sum(0), TABLE["scored_ids"])
    renderers = S.renderer_scores({"rt": [m[0] for m in _matrices(1)], "pt": [m[1] for m in _matrices(1)]}, TABLE)
    assert float(point) == pytest.approx(renderers["macro_8xR"])


def test_macro_cells_follow_gt_support_so_paired_models_share_them():
    truth = np.zeros((2, 10, 10), dtype=np.int64)                  # renderers x truth x prediction
    truth[:, 3, 3], truth[:, 7, 7], truth[:, 0, 0] = 900, 80, 5000
    stray = truth.copy()
    stray[:, 3, 3], stray[:, 3, 5] = 870, 30                        # 30 sunshield px called solar_array (no such GT)
    for model in (truth, stray):
        cells = np.isfinite(S.support_iou(model)[:, TABLE["scored_ids"]])
        assert cells.sum() == 4                                     # sunshield and sensor on two renderers only
    assert float(S.macro_8xr(truth, TABLE["scored_ids"])) == 1.0
    assert float(S.macro_8xr(stray, TABLE["scored_ids"])) == pytest.approx((870 / 900 + 1.0) / 2)
    scores = S.renderer_scores({"rt": [stray[0]], "pt": [stray[1]]}, TABLE)
    assert scores["macro_8xR"] == pytest.approx(float(S.macro_8xr(stray, TABLE["scored_ids"])))
    # metrics.summarize keeps its own rule for mIoU_8class: the antenna's zero-IoU cell counts there.
    assert scores["by_renderer"]["rt"]["mIoU_8class"] == pytest.approx((870 / 900 + 1.0 + 0.0) / 3)


def _write_eval(eval_root, model, frames):
    folder = eval_root / model / "test"
    folder.mkdir(parents=True)
    rows = [{**frame, "confusion": " ".join(map(str, frame["matrix"].reshape(-1).astype(int)))} for frame in frames]
    write_csv(folder / score.PER_FRAME_NAME, rows, [*rows[0].keys() - {"matrix"}])
    write_csv(folder / score.SUMMARY_NAME, S.summary_rows(frames, TABLE, n_boot=200), S.SUMMARY_FIELDS)


def test_comparison_gains_before_rule_and_paired_interval(tmp_path):
    clusters = [k // 2 for k in range(12)]
    before = _matrices(2)
    a0 = []
    for variant in ("unet_s3", "unet_s1"):
        for mode in ("g2_squash", "native"):
            a0 += _frames(f"a0_original/{variant}/{mode}", "a0_original", variant, mode, before, clusters)
    _write_eval(tmp_path, "a0_original", a0)
    after = [[matrix + np.eye(10, dtype=np.int64) * 400 for matrix in pair] for pair in before]
    _write_eval(tmp_path, "unet_ft", _frames("unet_ft", "unet_ft", "best", "native", after, clusters))
    a0_val = compare.a0_val_rows(compare.load_summaries(tmp_path))
    assert compare.before_ref(a0_val, "unet_ft") == {"ref": "a0_original/unet_s3/g2_squash", "rule": "default_no_val"}
    assert compare.before_ref(a0_val, "unet_ft", "1")["ref"] == "a0_original/unet_s1/g2_squash"
    assert compare.before_ref(a0_val, "deeplab_ft")["ref"] == "a0_original/deeplabv3_r50_s1/g2_squash"
    assert compare.before_ref(a0_val, "a0_original") is None
    path = compare.write_comparison(tmp_path, n_boot=200)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {(row["model_id"], row["renderer"], row["subset"]): row for row in csv.DictReader(stream)}
    head = rows[("unet_ft", "all", "all")]
    ref = rows[("a0_original/unet_s3/g2_squash", "all", "all")]
    assert head["primary"] == "true" and head["before_rule"] == "default_no_val" and head["selection_split"] == "val"
    assert float(head["gain_mIoU_8class"]) == pytest.approx(float(head["mIoU_8class"]) - float(ref["mIoU_8class"]))
    assert float(head["gain_macro_8xR"]) > 0 and float(head["gain_macro_ci_lo"]) > 0
    assert float(head["gain_macro_ci_lo"]) <= float(head["gain_macro_8xR"]) <= float(head["gain_macro_ci_hi"])
    assert rows[("unet_ft", "rt", "seen")]["gain_macro_ci_lo"] == ""
    assert compare.paired_gain_ci(tmp_path, "a0_original/unet_s3/g2_squash", "a0_original/unet_s1/native",
                                  "test", n_boot=200) == (0.0, 0.0)


def test_compare_stats_matches_22900_rows():
    matrix = np.array(M.Confusion(10).update(np.array([1, 1, 2, 3, 3]), np.array([1, 2, 2, 3, 0])).m)
    tp = np.diag(matrix)
    stats = np.stack([tp, matrix.sum(0) - tp, matrix.sum(1) - tp], axis=1)
    assert np.array_equal(tp_fp_fn(matrix), stats)
    assert compare_stats(matrix, stats) == {"exact": True, "count_delta": 0, "valid_px": 5, "max_abs_iou_delta": 0.0}
    stats[1] = [1, 0, 0]                                          # IoU 1.0 against our 0.5: one FP pixel apart
    assert compare_stats(matrix, stats) == {"exact": False, "count_delta": 1, "valid_px": 5, "max_abs_iou_delta": 0.5}
    # Pooled 8-class mean IoU: classes 1, 2, 3 have a union (class 0 is background, not scored).
    assert pooled_mean_iou(np.stack([tp_fp_fn(matrix)] * 2), TABLE["scored_ids"]) == pytest.approx(0.5)


def test_g2_squash_uses_pillows_default_resize_and_segmenter_reports_areas(tmp_path):
    from PIL import Image

    rgb = np.random.default_rng(3).integers(0, 255, size=(64, 80, 3), dtype=np.uint8)
    squashed = infer.prepare(rgb, "g2_squash")
    assert squashed.shape == (1080, 1920, 3)
    assert np.array_equal(squashed, np.asarray(Image.fromarray(rgb).resize((1920, 1080))))
    assert infer.prepare(rgb, "native") is rgb
    x = infer.to_tensor(rgb, "cpu")
    assert x.shape == (1, 3, 64, 80) and x.is_contiguous(memory_format=torch.channels_last)
    assert torch.allclose(x[0, :, 5, 7], torch.from_numpy(rgb[5, 7].astype(np.float32) / 255))
    torch.manual_seed(0)
    meta = {"classes": FAMILY_IDS, "input": infer.input_contract("native") | {"resolution": [80, 64]},
            "logit_bias": [0.0] * 10}
    segmenter = infer.Segmenter(UNet(10), meta, device="cpu")
    out = segmenter(rgb)
    assert out["mask"].shape == (64, 80) and sum(out["area_px"].values()) == 64 * 80
    assert all((value is None) == (out["area_px"][name] == 0) for name, value in out["confidence"].items())
    with pytest.raises(ValueError, match="80x64"):
        segmenter(rgb[:32])
