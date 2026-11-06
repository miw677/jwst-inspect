"""Flip-averaged ensembles scored through eval.score (G2_benchmark.eval.ensembles): the candidates' arithmetic, one
run of each member per frame, the scoring on the tiny dataset and the AWS plan."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import decode_mask, decode_rgb
from G2_benchmark.dataset.tables import read_dataset, roots
from G2_benchmark.eval import ensembles as E, score
from G2_benchmark.models import infer
from G2_benchmark.models.checkpoints import load_checkpoint, save_checkpoint
from G2_benchmark.models.group2_nets import UNet
from G2_benchmark.models.taxonomy import metric_target
from tests.G2_benchmark.dataset_fixtures import FAMILY_IDS, write_g2_root

BIAS = 2.0                    # the members' stored logit bias on background, which an ensemble does not apply


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("eval_ensembles")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    write_dataset(root / "datasets" / "tiny", rows, meta)
    return root / "datasets" / "tiny"


def _checkpoint(path, seed, dataset, fingerprint=None):
    """A random UNet in our format with sharp, pixel-dependent logits (so members and candidates disagree), trained
    (by its provenance) on the dataset's training split unless fingerprint."""
    torch.manual_seed(seed)
    state = UNet(10).state_dict()
    state["out.weight"] *= 20.0
    state["out.bias"].zero_()
    save_checkpoint(path, "unet_ft", state, classes=FAMILY_IDS, logit_bias=[BIAS] + [0.0] * 9,
                    provenance={"init_seed": 3, "train_seeds": [1001, 1002],
                                "train_fingerprint": fingerprint or read_dataset(dataset)[1]["train_fingerprint"]})
    return path


class Counting(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net, self.calls = net, 0

    def forward(self, x):
        self.calls += 1
        return self.net(x)


def test_a_candidate_is_the_mean_softmax_over_its_members_and_their_flips():
    torch.manual_seed(0)
    nets = [torch.nn.Conv2d(3, 5, 3, padding=1).eval() for _ in range(3)]
    members = E.Members(nets)
    x = torch.randn(1, 3, 12, 16)
    with torch.no_grad():
        for indices in ((0,), (0, 2), (0, 1, 2)):
            probs = []
            for k in indices:
                for dims in E.FLIPS:
                    p = torch.softmax(nets[k](torch.flip(x, dims) if dims else x), 1)
                    probs.append(torch.flip(p, dims) if dims else p)
            assert torch.allclose(E.Candidate(members, indices)(x), torch.log(torch.stack(probs).mean(0)), atol=1e-6)
        one = torch.nn.Conv2d(3, 5, 1).eval()                       # 1x1: commutes with every flip
        assert torch.allclose(E.Candidate(E.Members([one]), (0,))(x), torch.log_softmax(one(x), 1), atol=1e-5)


def test_every_candidate_shares_one_run_of_each_member_per_frame():
    torch.manual_seed(1)
    nets = [Counting(torch.nn.Conv2d(3, 5, 3, padding=1).eval()) for _ in range(3)]
    members = E.Members(nets)
    x = torch.randn(1, 3, 12, 16)
    with torch.no_grad():
        outputs = [E.Candidate(members, indices)(x) for _, indices in E.candidates(["A", "B", "C"])]
        assert [net.calls for net in nets] == [4, 4, 4]               # one run per flip, for all seven candidates
        again = E.Candidate(members, (0, 1, 2))(x.clone())             # another frame: run again
        assert [net.calls for net in nets] == [8, 8, 8]
    assert torch.allclose(again, outputs[-1])


def test_the_candidates_are_each_member_and_every_combination():
    assert [tag for tag, _ in E.candidates(["S", "C", "K"])] == [
        "tta_S", "tta_C", "tta_K", "enstta_S_C", "enstta_S_K", "enstta_C_K", "enstta_S_C_K"]
    assert [tag for tag, _ in E.candidates(["S", "C", "K"], min_members=3)] == [
        "tta_S", "tta_C", "tta_K", "enstta_S_C_K"]
    assert list(E.parse_members(["S=/a.pt", "C=/b.pt"])) == ["S", "C"]
    with pytest.raises(ValueError, match="alphanumeric"):
        E.parse_members(["s-1=/a.pt"])
    with pytest.raises(ValueError, match="twice"):
        E.parse_members(["S=/a.pt", "S=/b.pt"])


def test_score_writes_every_candidate_from_the_members_without_their_bias(dataset, tmp_path):
    members = {"A": _checkpoint(tmp_path / "a.pt", 1, dataset), "B": _checkpoint(tmp_path / "b.pt", 2, dataset)}
    folder = E.score(dataset, "val", members, tmp_path / "eval", "cpu", workers=0, n_boot=50)
    assert folder == tmp_path / "eval" / "ensemble" / "val"
    frames = score.read_per_frame(folder / score.PER_FRAME_NAME)
    tags = ["ensemble/tta_A", "ensemble/tta_B", "ensemble/enstta_A_B"]
    assert sorted({row["model_id"] for row in frames}) == sorted(tags)
    assert {row["train_match"] for row in frames} == {"true"}
    record = json.loads((folder / E.CANDIDATES_NAME).read_text(encoding="utf-8"))
    assert [c["model_id"] for c in record["candidates"]] == tags
    assert [m["name"] for m in record["candidates"][2]["members"]] == ["A", "B"]
    assert record["candidates"][2]["logit_bias"] is None

    # Every own-mask frame of the pair, recomputed here: each member as eval.score loads it (channels last), the
    # flip-averaged softmax of each, their mean; the members' stored bias would change the prediction.
    nets = [load_checkpoint(path)[0].to(memory_format=torch.channels_last).eval() for path in members.values()]
    own = [row for row in frames if row["model_id"] == tags[2] and row["mask_scope"] == "own"]
    assert len(own) == 12
    changed = 0
    for row in own:
        x = infer.to_tensor(decode_rgb(row["rgb_path"]), "cpu")
        with infer.eval_precision():
            means = []
            for net in nets:
                total = None
                for dims in E.FLIPS:
                    p = torch.softmax(net(torch.flip(x, dims) if dims else x).float(), 1)
                    p = torch.flip(p, dims) if dims else p
                    total = p if total is None else total + p
                means.append(total / len(E.FLIPS))
            mean = (means[0] + means[1]) / 2
            pred = mean.argmax(1)[0]
            biased = (torch.log(mean) + BIAS * (torch.arange(10) == 0).view(1, -1, 1, 1)).argmax(1)[0]
        gt = torch.from_numpy(metric_target(decode_mask(row["gt_path"])))
        assert np.array_equal(row["matrix"], score.confusion_matrix(pred, gt))
        changed += int(not torch.equal(pred, biased))
    assert changed > 0
    with pytest.raises(FileExistsError):
        E.score(dataset, "val", members, tmp_path / "eval", "cpu", workers=0)


def test_members_from_another_training_split_are_refused(dataset, tmp_path):
    members = {"A": _checkpoint(tmp_path / "a.pt", 1, dataset),
               "B": _checkpoint(tmp_path / "b.pt", 2, dataset, fingerprint="0" * 64)}
    with pytest.raises(ValueError, match="training splits"):
        E.candidate_specs(members)


def test_the_plan_stages_the_tables_every_scored_row_and_the_members(dataset, tmp_path):
    members = {"A": _checkpoint(tmp_path / "a.pt", 1, dataset)}
    checkout = tmp_path / "checkout"
    result = E.plan(dataset, "val", members, tmp_path / "out", checkout=checkout)
    rows, meta = read_dataset(dataset)
    data_roots = roots(meta)
    val = [row for row in rows if row["eval_set"] == "val"]
    expected = {os.path.normpath(dataset.resolve() / name) for name in ("rows.csv", "dataset.json")}
    expected |= {os.path.normpath((tmp_path / "a.pt").resolve())}
    for row in val:
        root = data_roots[row["image_root"]]
        expected |= {os.path.normpath(root / row[key]) for key in ("image_path", "gt_path", "gt_rt_path")
                     if row.get(key)}
    assert set(result["aws_inputs"]) == expected and result["aws_inputs"] == sorted(result["aws_inputs"])
    assert result["aws_outputs"] == [str((tmp_path / "out").resolve())]
    assert result["totals"]["frames"]["files"] == len(val) and result["totals"]["members"]["files"] == 1
    with pytest.raises(ValueError, match="inside the checkout"):
        E.plan(dataset, "val", members, checkout / "eval", checkout=checkout)
    with pytest.raises(FileNotFoundError):
        E.plan(dataset, "val", {"A": tmp_path / "missing.pt"}, tmp_path / "out", checkout=checkout)
