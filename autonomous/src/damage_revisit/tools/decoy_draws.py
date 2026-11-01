"""Pre-registered decoy draws (prereg/PREREG-v1.md section 2): fresh healthy decoys, reference draws, start points
and the leg matrix the draw evaluation needs.

  python tools/decoy_draws.py draws <tris.npz> <targets.json> <out_dir> [--k 1 2 3 4 5] [--n 18] [--seed0 700]
  python tools/decoy_draws.py refs <out_dir> W=<decoys.json> R=<decoys.json> [--cut 0.7]
  python tools/decoy_draws.py merge <out_dir>
  python tools/decoy_draws.py starts <out starts-named.json> <run_dir>... [--list <starts.json> <prefix>] [--alias new=old ...]
  python tools/decoy_draws.py legs <targets.json> <out_dir> <starts-named.json>

draws: draw k = tools/candidates.py decoys with n decoys (half mirror, half sunshield) and seed seed0 + k, keys
  K<k>-D<nn>; every decoy of a draw is a test decoy. -> out_dir/draw-K<k>.json
refs: the test split (index >= cut x n) of existing decoy files, keys <name>-<key>, original key kept as orig_key.
merge: all draws in out_dir -> out_dir/all-decoys.json (input to tools/looks.py for the draws' coverage looks).
starts: revisit start position of each flown mission (true position at the revisit_start event), the points of a
  starts.json list as <prefix><i>, and aliases (e.g. truthA=t1-dev000).
legs: shell-route path length between every pair of nodes (targets, all draw decoys, HOME) and from every start
  -> out_dir/legs-draws.npz with D (rows: nodes then starts; columns: nodes), node keys and start names.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def draws(a):
    import candidates as C
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for k in a.k:
        if (out / f'draw-K{k}.json').exists():         # a requeued job keeps finished draws
            print(f'draw K{k}: kept'); continue
        tmp = out / f'.draw-K{k}.raw.json'
        C.decoys(a.tris, a.targets, tmp, n=a.n, seed=a.seed0 + k)
        rows = json.loads(tmp.read_text())
        for i, r in enumerate(rows):
            r['key'] = f'K{k}-D{i:02d}'; r['draw'] = f'K{k}'
        (out / f'draw-K{k}.json').write_text(json.dumps(rows, indent=1)); tmp.unlink()
        print(f'draw K{k}: {len(rows)} decoys', {g: sum(r["region"] == g for r in rows) for g in ("mirror", "sunshield")}, flush=True)


def refs(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for spec in a.files:
        name, path = spec.split('=', 1)
        rows = json.loads(Path(path).read_text()); cut = int(a.cut * len(rows)); test = []
        for r in rows[cut:]:
            r = dict(r, orig_key=r['key'], key=f'{name}-{r["key"]}', draw=name); test.append(r)
        (out / f'draw-{name}.json').write_text(json.dumps(test, indent=1))
        print(f'draw {name}: {len(test)} test decoys from {path} ({test[0]["orig_key"]}..{test[-1]["orig_key"]})')


def merge(a):
    out = Path(a.out_dir); rows = []
    for f in sorted(out.glob('draw-*.json')):
        rows += json.loads(f.read_text())
    (out / 'all-decoys.json').write_text(json.dumps(rows, indent=1)); print(len(rows), 'decoys in', out / 'all-decoys.json')


def starts(a):
    named = {}
    if a.list:
        for i, p in enumerate(json.loads(Path(a.list[0]).read_text())):
            named[f'{a.list[1]}{i}'] = p
    for rd in map(Path, a.runs):
        if not (rd / 'trajectory.jsonl').exists():
            continue
        ev = [json.loads(x) for x in open(rd / 'events.jsonl') if x.strip()]
        t0 = next((e['t'] for e in ev if e.get('event') == 'revisit_start'), None)
        if t0 is None:
            continue
        traj = [json.loads(x) for x in open(rd / 'trajectory.jsonl')]
        named[rd.name] = min(traj, key=lambda r: abs(r['t'] - t0))['p']
    for spec in a.alias or []:
        new, old = spec.split('='); named[new] = named[old]
    Path(a.out).write_text(json.dumps(named, indent=1)); print(len(named), 'start points ->', a.out)


def legs(a):
    from oa import oldstack as S
    S.setup_paths()
    from control import shell_route
    from navigation.full_ppo_public_adapter_v1 import HOME
    from dmg.observe import SAFE_RADIUS, TARGET_CENTER
    out = Path(a.out_dir)
    targets = json.loads(Path(a.targets).read_text()); decoys = json.loads((out / 'all-decoys.json').read_text())
    named = json.loads(Path(a.starts).read_text())
    keys = [t['key'] for t in targets] + [d['key'] for d in decoys] + ['HOME']
    nodes = [t['goal'] for t in targets] + [d['goal'] for d in decoys] + [list(HOME)]
    pts = np.array(nodes + list(named.values()), float)

    def length(p, q):
        w = [np.asarray(x, float) for x in shell_route(tuple(p), tuple(q), tuple(TARGET_CENTER), SAFE_RADIUS)]
        path = [p] + w + [q]
        return float(sum(np.linalg.norm(np.subtract(path[i + 1], path[i])) for i in range(len(path) - 1)))
    D = np.zeros((len(pts), len(nodes)))
    for i in range(len(pts)):
        for j in range(len(nodes)):
            D[i, j] = 0.0 if i == j else length(pts[i], pts[j])
    np.savez(out / 'legs-draws.npz', D=D, keys=np.array(keys), start_names=np.array(list(named)), starts=pts[len(nodes):],
             n_targets=len(targets))
    print('legs', D.shape, '->', out / 'legs-draws.npz')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('draws'); p.add_argument('tris'); p.add_argument('targets'); p.add_argument('out_dir')
    p.add_argument('--k', type=int, nargs='+', default=[1, 2, 3, 4, 5]); p.add_argument('--n', type=int, default=18)
    p.add_argument('--seed0', type=int, default=700)
    p = sp.add_parser('refs'); p.add_argument('out_dir'); p.add_argument('files', nargs='+'); p.add_argument('--cut', type=float, default=.7)
    p = sp.add_parser('merge'); p.add_argument('out_dir')
    p = sp.add_parser('starts'); p.add_argument('out'); p.add_argument('runs', nargs='*'); p.add_argument('--list', nargs=2)
    p.add_argument('--alias', nargs='*')
    p = sp.add_parser('legs'); p.add_argument('targets'); p.add_argument('out_dir'); p.add_argument('starts')
    a = ap.parse_args()
    dict(draws=draws, refs=refs, merge=merge, starts=starts, legs=legs)[a.cmd](a)
