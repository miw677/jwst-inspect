"""Stage 2 damage detector: a small CNN on telephoto patches (tools/patches.py), trained leave-sites-out.

  python tools/detector.py <patches.npz> <out_dir> [--folds 5] [--epochs 40] [--seed 0]

Training rows: positives are damaged-frame patches at a site Group 1 judged visible in that frame; negatives are the
healthy frame at the same pixel and healthy structure patches elsewhere. Damaged-frame patches of sites below
resolution or unresolved are neither (Group 1's guide: present but not an image positive); they are only scored.
Folds hold out whole sites, so every site's score comes from a model that never saw that site.

Writes: detector.pt (all-site model, for the record), oof.json (calibrated out-of-fold score per patch row),
cue_table.json (per site and range bin: damaged-frame scores; per host region and range bin: healthy scores; the
mission and the revisit environment draw cues from it), metrics.json (AUC per range bin and family), montage.png.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
REGION = {'micrometeoroid_crater': 'mirror', 'film_perforation': 'sunshield', 'membrane_or_panel_tear': 'sunshield'}


def prep(X):
    """Linear HDR patch -> exposure-free input: log radiance relative to the patch median, per channel, clipped."""
    X = np.asarray(X, np.float32).clip(0)
    lum = X.mean(-1)
    s = np.median(lum.reshape(len(X), -1), 1)[:, None, None, None] + 1e-6
    Z = np.log1p(X / s) - np.log1p(1.0)
    return torch.from_numpy(np.clip(Z, -4, 4).astype(np.float32).transpose(0, 3, 1, 2).copy())


class Net(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        self.f = nn.Sequential(*c(3, w), *c(w, w), nn.MaxPool2d(2), *c(w, 2 * w), *c(2 * w, 2 * w), nn.MaxPool2d(2), *c(2 * w, 2 * w))
        self.head = nn.Linear(4 * w, 1)

    def forward(self, x):
        z = self.f(x)
        mid = z[:, :, z.shape[2] // 2 - 2:z.shape[2] // 2 + 2, z.shape[3] // 2 - 2:z.shape[3] // 2 + 2]   # the candidate's own pixels
        return self.head(torch.cat([mid.amax((2, 3)), z.mean((2, 3))], 1)).squeeze(1)


def augment(x, g):
    k = int(torch.randint(4, (1,), generator=g)); x = torch.rot90(x, k, (2, 3))
    if torch.rand(1, generator=g) < .5:
        x = torch.flip(x, (3,))
    return x + .05 * torch.randn(x.shape[0], 1, 1, 1, generator=g) + .02 * torch.randn(x.shape, generator=g)


def fit(X, y, epochs, seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    pw = torch.tensor(float((y == 0).sum()) / max(1.0, float((y == 1).sum())))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw.to(DEV)); n = len(X)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * math.ceil(n / 256))
    for _ in range(epochs):
        net.train(); perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            loss = lossf(net(augment(X[b], g).to(DEV)), y[b].to(DEV)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def score(net, X):
    return torch.cat([net(X[i:i + 1024].to(DEV)).cpu() for i in range(0, len(X), 1024)]).numpy()


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def platt(z, y):
    a, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True); z = torch.tensor(z); y = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.LBFGS([a, b], max_iter=200)
    def cl():
        opt.zero_grad(); l = nn.functional.binary_cross_entropy_with_logits(a * z + b, y); l.backward(); return l
    opt.step(cl)
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('patches'); ap.add_argument('out')
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.patches); meta = json.loads(str(z['meta'])); X = prep(z['X'])
    kind = np.array([m['kind'] for m in meta]); obs = np.array([m['observable'] for m in meta]); key = np.array([m['key'] for m in meta])
    train = (kind != 'site_d') | obs
    y = torch.tensor(((kind == 'site_d') & obs).astype(np.float32))
    keys = sorted(set(key)); rs = np.random.default_rng(a.seed); rs.shuffle(keys)
    fold = {k: i % a.folds for i, k in enumerate(keys)}; f = np.array([fold[k] for k in key])
    logit = np.zeros(len(X), np.float32)
    for i in range(a.folds):
        tr = train & (f != i)
        net = fit(X[tr], y[tr], a.epochs, a.seed + i)
        logit[f == i] = score(net, X[f == i])
        print('fold', i, 'held out', sorted(set(key[f == i])), 'train pos', int(y[tr].sum()), 'n', int(tr.sum()), flush=True)
    A, B = platt(logit[train], y.numpy()[train])
    p = 1 / (1 + np.exp(-(A * logit + B)))
    net = fit(X[train], y[train], a.epochs, a.seed + 99)
    torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, platt=[A, B], prep='log1p(hdr/median)-log(2), clip 4', size=int(X.shape[-1])), out / 'detector.pt')

    # metrics: does the score separate damaged sites from healthy surface? (copy 0 only; jitter copies are augmentation)
    c0 = np.array([m['copy'] == 0 for m in meta]); dist = np.array([m['distance'] for m in meta]); fam = np.array([m['family'] for m in meta])
    met = {}
    for dbin in ('site', 'survey'):
        neg = p[c0 & (dist == dbin) & (kind != 'site_d')]
        met[dbin] = dict(auc_all_damage=auc(p[c0 & (dist == dbin) & (kind == 'site_d')], neg),
                         auc_observable=auc(p[c0 & (dist == dbin) & (kind == 'site_d') & obs], neg),
                         auc_vs_same_pixel=auc(p[c0 & (dist == dbin) & (kind == 'site_d')], p[c0 & (dist == dbin) & (kind == 'site_h')]),
                         by_family={fm: auc(p[c0 & (dist == dbin) & (kind == 'site_d') & (fam == fm)], neg) for fm in REGION},
                         healthy_p95=float(np.quantile(neg, .95)), n_damaged=int((c0 & (dist == dbin) & (kind == 'site_d')).sum()), n_healthy=len(neg))
    met['platt'] = [A, B]
    (out / 'metrics.json').write_text(json.dumps(met, indent=1)); print(json.dumps(met, indent=1))

    # cue table: per site & range bin the damaged-frame scores (all copies: pointing jitter is part of the cue);
    # per host region & bin the healthy scores (same-pixel healthy frames + random structure)
    table = dict(site={}, healthy={}, note='calibrated out-of-fold detector scores; draw one per candidate look')
    for i, m in enumerate(meta):
        if m['kind'] == 'site_d':
            table['site'].setdefault(m['key'], {}).setdefault(m['distance'], []).append(round(float(p[i]), 4))
        else:
            table['healthy'].setdefault(REGION[m['family']], {}).setdefault(m['distance'], []).append(round(float(p[i]), 4))
    (out / 'cue_table.json').write_text(json.dumps(table))
    (out / 'oof.json').write_text(json.dumps([dict(m, p=round(float(p[i]), 4)) for i, m in enumerate(meta)]))

    # montage for a visual check: top row visible damage, middle the same pixel healthy, bottom highest-scoring healthy
    try:
        from PIL import Image
        show = lambda i: (np.clip((X[i].numpy().transpose(1, 2, 0) + 1.5) / 4, 0, 1) * 255).astype(np.uint8)
        vis = [i for i in np.flatnonzero(c0 & (kind == 'site_d') & obs & (dist == 'site'))][:12]
        same = [next((j for j in range(len(meta)) if kind[j] == 'site_h' and c0[j] and meta[j]['key'] == meta[i]['key']
                      and meta[j]['distance'] == 'site' and meta[j]['condition'] == meta[i]['condition'] and meta[j]['preset'] == meta[i]['preset']), i) for i in vis]
        fp = list(np.argsort(-np.where(kind == 'bg_h', p, -1))[:12])
        s = X.shape[-1]; img = np.zeros((3 * (s + 4), 12 * (s + 4), 3), np.uint8)
        for r, idx in enumerate((vis, same, fp)):
            for c, i in enumerate(idx):
                img[r * (s + 4):r * (s + 4) + s, c * (s + 4):c * (s + 4) + s] = show(i)
        Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(out / 'montage.png')
    except Exception as e:      # the figure is optional
        print('montage skipped:', e)


if __name__ == '__main__':
    main()
