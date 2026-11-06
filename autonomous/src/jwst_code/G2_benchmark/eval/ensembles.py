"""Flip-averaged ensembles of finished checkpoints, scored through eval.score on one eval set: each member alone
(with its flips) and every combination of at least two members, from one run of each member per frame.

A member's prediction is its softmax averaged over the image and its horizontal, vertical and both flips, each flipped
back, with no logit bias. A candidate's prediction is the mean of its members' predictions, returned as its log, so
the argmax is the class with the highest mean probability (the flights' segmenters.FlipEnsemble computes the same).
The candidates share their members' predictions of a frame (Members keeps them for the input it last saw), so scoring
every combination costs about what scoring the largest one does. eval.score checks that every member was trained on
the dataset's training split.

Usage from the package root:
    python -m G2_benchmark.eval.ensembles score --dataset <dir> --eval-set val --eval-root <out> NAME=CKPT ...
    python -m G2_benchmark.eval.ensembles plan --dataset <dir> --eval-set val --eval-root <out> --out <plan.json> \
        NAME=CKPT ...
NAME is a short alphanumeric member name (tags join them: enstta_<A>_<B>). score writes <out>/ensemble/<set>/
(eval.score's per_frame.csv and summary.csv, one model_id per candidate) and candidates.json there. plan writes what
the AWS lane stages: aws_inputs (the dataset's tables, every scored row's image and labels, the members) and
aws_outputs (<out>).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import torch

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.dataset.tables import read_dataset, roots, write_json
from G2_benchmark.eval import score as S
from G2_benchmark.models import checkpoints

FLIPS = ((), (3,), (2,), (2, 3))
MODEL = "ensemble"
PLAN_SCHEMA = "g3-seg-ensemble-plan-v1"
CANDIDATES_NAME = "candidates.json"
LABEL_KEYS = ("gt_path", "gt_rt_path")


class Members(torch.nn.Module):
    """The member networks and, for the last input seen, each member's flip-averaged softmax."""

    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)
        self._input, self._probs = None, None

    def probabilities(self, x) -> list[torch.Tensor]:
        if x is not self._input:
            self._input, self._probs = None, None          # release the last frame's before computing this one's
            self._probs, self._input = [flip_mean(net, x) for net in self.nets], x
        return self._probs


def flip_mean(net, x) -> torch.Tensor:
    """Mean softmax over x and its flips, each prediction flipped back."""
    total = None
    for dims in FLIPS:
        probs = torch.softmax(net(torch.flip(x, dims) if dims else x).float(), dim=1)
        probs = torch.flip(probs, dims) if dims else probs
        total = probs if total is None else total + probs
    return total / len(FLIPS)


class Candidate(torch.nn.Module):
    """log of the mean of some members' flip-averaged softmax."""

    def __init__(self, members: Members, indices):
        super().__init__()
        self.members, self.indices = members, tuple(int(i) for i in indices)

    def forward(self, x):
        probs = self.members.probabilities(x)
        total = probs[self.indices[0]]
        for i in self.indices[1:]:
            total = total + probs[i]
        return torch.log(total / len(self.indices))


def candidates(names: list[str], min_members: int = 2) -> list[tuple[str, tuple[int, ...]]]:
    """(tag, member indices): each member alone (tta_<name>), then every combination of at least min_members
    (enstta_<names joined by _>), by size and then in the members' order."""
    out = [(f"tta_{name}", (k,)) for k, name in enumerate(names)]
    for size in range(max(2, int(min_members)), len(names) + 1):
        out += [("enstta_" + "_".join(names[i] for i in combo), combo)
                for combo in itertools.combinations(range(len(names)), size)]
    return out


def parse_members(tokens: list[str]) -> dict[str, Path]:
    members = {}
    for token in tokens:
        name, _, path = token.partition("=")
        if not name.isalnum() or not path:
            raise ValueError(f"A member is NAME=CHECKPOINT with an alphanumeric NAME, not {token!r}")
        if name in members:
            raise ValueError(f"Member {name} named twice")
        members[name] = Path(path)
    if len(members) < 1:
        raise ValueError("No members")
    return members


def candidate_specs(members: dict[str, Path], min_members: int = 2) -> tuple[list[S.ModelSpec], list[dict]]:
    """One eval.score ModelSpec per candidate, all sharing one Members, and the candidates' record."""
    names = list(members)
    blobs = {name: torch.load(path, map_location="cpu", weights_only=True) for name, path in members.items()}
    for name, blob in blobs.items():
        if blob.get("schema") != checkpoints.CHECKPOINT_SCHEMA:
            raise ValueError(f"{members[name]}: not a {checkpoints.CHECKPOINT_SCHEMA} checkpoint")
    provenance = {name: blob.get("provenance") or {} for name, blob in blobs.items()}
    fingerprints = {p.get("train_fingerprint") for p in provenance.values()}
    if len(fingerprints) != 1:
        raise ValueError(f"The members were trained on different training splits: {sorted(map(str, fingerprints))}")
    modes = {blob["input"]["input_mode"] for blob in blobs.values()}
    tables = {json.dumps(blob["classes"], sort_keys=True) for blob in blobs.values()}
    if len(modes) != 1 or len(tables) != 1:
        raise ValueError("The members differ in their input mode or classes")
    mode, fingerprint = modes.pop(), fingerprints.pop()
    seeds = [p.get("train_seeds") for p in provenance.values()]
    train_seeds = None if any(s is None for s in seeds) else tuple(sorted({int(v) for s in seeds for v in s}))
    digests = {name: file_sha256(path) for name, path in members.items()}
    shared = Members([checkpoints.load_checkpoint(path)[0] for path in members.values()])
    specs, record = [], []
    for tag, indices in candidates(names, min_members):
        chosen = [names[i] for i in indices]
        digest = hashlib.sha256(json.dumps([[n, digests[n]] for n in chosen]).encode()).hexdigest()
        specs.append(S.ModelSpec(f"{MODEL}/{tag}", MODEL, tag, mode, None, f"enstta:{digest}",
                                 net=Candidate(shared, indices), pred_subdir=tag, train_fingerprint=fingerprint,
                                 train_seeds=train_seeds))
        record.append({"model_id": f"{MODEL}/{tag}", "members": [{"name": n, "checkpoint": str(members[n]),
                                                                   "sha256": digests[n]} for n in chosen],
                       "flips": [list(f) for f in FLIPS], "logit_bias": None})
    return specs, record


def score(dataset_dir, eval_set: str, members: dict[str, Path], eval_root, device, *, min_members: int = 2,
          workers: int = 8, n_boot: int | None = None) -> Path:
    """Score every candidate; return the folder (<eval_root>/ensemble/<eval_set>) holding them and candidates.json."""
    specs, record = candidate_specs(members, min_members)
    options = {} if n_boot is None else {"n_boot": n_boot}
    folder = S.score(dataset_dir, eval_set, specs, eval_root, device, workers=workers, write_pred=False,
                     **options)[MODEL]
    write_json(folder / CANDIDATES_NAME, {"members": {n: str(p) for n, p in members.items()}, "candidates": record})
    return folder


def plan(dataset_dir, eval_set: str, members: dict[str, Path], eval_root, checkout=None) -> dict:
    """The AWS lane's plan: the dataset's tables, every row of eval_set (image and labels), the members; eval_root
    comes back (it must lie outside the checkout, which the lane refuses to overwrite)."""
    dataset_dir, eval_root = Path(dataset_dir).resolve(), Path(eval_root).resolve()
    checkout = Path(checkout or Path(__file__).resolve().parents[2]).resolve()
    if eval_root == checkout or checkout in eval_root.parents:
        raise ValueError(f"The eval root {eval_root} lies inside the checkout {checkout}")
    rows, meta = read_dataset(dataset_dir)
    data_roots = roots(meta)
    scored = [row for row in rows if row["eval_set"] == eval_set]
    if not scored:
        raise ValueError(f"Dataset {dataset_dir} has no rows in eval set {eval_set!r}")
    groups = {"tables": {dataset_dir / "rows.csv", dataset_dir / "dataset.json"}, "frames": set(), "labels": set(),
              "members": {Path(p).resolve() for p in members.values()}}
    for row in scored:
        root = data_roots[row["image_root"]]
        groups["frames"].add(root / row["image_path"])
        groups["labels"] |= {root / row[key] for key in LABEL_KEYS if row.get(key)}
    totals, missing = {}, []
    for name, paths in groups.items():
        size = 0
        for path in paths:
            if not path.is_file():
                missing.append(str(path))
            else:
                size += path.stat().st_size
        totals[name] = {"files": len(paths), "bytes": size}
    if missing:
        raise FileNotFoundError(f"{len(missing)} inputs are missing, e.g. {missing[:3]}")
    every = sorted({str(Path(os.path.normpath(p))) for paths in groups.values() for p in paths})
    return {"schema": PLAN_SCHEMA, "dataset": str(dataset_dir), "eval_set": eval_set,
            "members": {n: str(p) for n, p in members.items()}, "aws_inputs": every,
            "aws_outputs": [str(eval_root)], "totals": totals}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("score", "plan"))
    parser.add_argument("members", nargs="+", metavar="NAME=CHECKPOINT")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--eval-set", required=True, choices=("val", "test", "optionb"))
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--min-members", type=int, default=2, help="smallest combination scored (default 2)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, help="plan: the plan JSON")
    args = parser.parse_args(argv)
    members = parse_members(args.members)
    if args.command == "plan":
        if args.out is None:
            parser.error("plan needs --out")
        result = plan(args.dataset, args.eval_set, members, args.eval_root)
        write_json(args.out, result)
        print(json.dumps({"plan": str(args.out), "totals": result["totals"]}), flush=True)
        return 0
    folder = score(args.dataset, args.eval_set, members, args.eval_root, args.device, min_members=args.min_members,
                   workers=args.workers)
    print(json.dumps({"folder": str(folder)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
