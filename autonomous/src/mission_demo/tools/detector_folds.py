"""Leave-sites-out fold models of the Stage 2 detector, so every shown score comes from a model that never saw that site.

  python tools/detector_folds.py <patches.npz> <out_dir> [--folds 5] [--epochs 40] [--seed 0]

Same data, folds, seeds and training as damage_revisit/tools/detector.py, which keeps only the all-site model. Writes
fold-<i>.pt, fold_of.json (site -> fold) and platt.json, and checks the held-out AUC against the recorded metrics.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()


def load_detector(path='/root/dmg/tools/detector.py'):
    spec = importlib.util.spec_from_file_location('dmg_detector_tool', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('patches'); ap.add_argument('out')
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--detector-tool', default='/root/dmg/tools/detector.py')
    a = ap.parse_args(); D = load_detector(a.detector_tool)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.patches); meta = json.loads(str(z['meta'])); X = D.prep(z['X'])
    kind = np.array([m['kind'] for m in meta]); obs = np.array([m['observable'] for m in meta]); key = np.array([m['key'] for m in meta])
    train = (kind != 'site_d') | obs; y = torch.tensor(((kind == 'site_d') & obs).astype(np.float32))
    keys = sorted(set(key)); np.random.default_rng(a.seed).shuffle(keys)
    fold = {k: i % a.folds for i, k in enumerate(keys)}; f = np.array([fold[k] for k in key])
    logit = np.zeros(len(X), np.float32)
    for i in range(a.folds):
        tr = train & (f != i); net = D.fit(X[tr], y[tr], a.epochs, a.seed + i); logit[f == i] = D.score(net, X[f == i])
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f'fold-{i}.pt')
        print('fold', i, 'held out', sorted(set(key[f == i])), flush=True)
    A, B = D.platt(logit[train], y.numpy()[train]); p = 1 / (1 + np.exp(-(A * logit + B)))
    c0 = np.array([m['copy'] == 0 for m in meta]); dist = np.array([m['distance'] for m in meta])
    m = (c0 & (dist == 'site'))
    auc = D.auc(p[m & (kind == 'site_d') & obs], p[m & (kind != 'site_d')])
    (out / 'fold_of.json').write_text(json.dumps(fold, indent=1)); (out / 'platt.json').write_text(json.dumps(dict(a=A, b=B, auc_observable_site=auc), indent=1))
    print('held-out AUC, visible damage at site range', round(auc, 4), flush=True)


if __name__ == '__main__':
    main()
