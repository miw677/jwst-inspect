"""FINAL registry for the damage-revisit study (prereg/PREREG-v1.md section 5): candidate files, queue lines and a
registry with the sha256 of every frozen input.

  python tools/final_registry.py build <work_dir> <pkg_dir> [--n 100]
  python tools/final_registry.py check <work_dir> <pkg_dir>

build (host paths): work_dir is DMG_WORK, pkg_dir this package. Reads work_dir/draws/draw-K{1..5}.json,
stage1/targets.json, the frozen policies and the cue table; writes
  pkg_dir/configs/final/candidates/cand-dfinNNN.json   15 targets + 15 decoys of draw 1 + (i mod 5), rng 10000 + i
  pkg_dir/configs/final/queue-final-truth.txt          300 truth missions (S1, S2 on all starts; PPO seed 50+j on 20j..20j+19)
  pkg_dir/configs/final/queue-final-camera.txt         the same 300 on the camera arm
  pkg_dir/configs/final/registry.json                  every mission and the sha256 of every input it reads
check: recomputes every hash in registry.json; exits non-zero on any difference (the launchers run it first).
Candidate rows carry key, goal, aim, a placeholder cue (replaced by the Stage 2 cue at RETURN), and for the scorer
and the Stage 2 stand-in: family, damaged, region (host region of a decoy, which picks its healthy score pool).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (50, 51, 52, 53, 54)
FROZEN = ('policies/policy-seed50.pt', 'policies/policy-seed51.pt', 'policies/policy-seed52.pt', 'policies/policy-seed53.pt',
          'policies/policy-seed54.pt', 'detector/v1/cue_table.json', 'stage1/targets.json', 'stage1/tris.npz',
          'draws/draw-K1.json', 'draws/draw-K2.json', 'draws/draw-K3.json', 'draws/draw-K4.json', 'draws/draw-K5.json')
COMMON = '--targets /work/stage1/targets.json --revisit-window-s 1800 --cue-table /work/detector/v1/cue_table.json --cue-seed 0'
CAMERA = '--floods 3e6'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(a):
    W, P = Path(a.work_dir), Path(a.pkg_dir); F = P / 'configs' / 'final'; (F / 'candidates').mkdir(parents=True, exist_ok=True)
    targets = json.loads((W / 'stage1/targets.json').read_text())
    draws = {k: json.loads((W / f'draws/draw-K{k}.json').read_text()) for k in range(1, 6)}
    missions, lines = [], dict(truth=[], camera=[])
    for i in range(a.n):
        start = f'dfin{i:03d}'; k = 1 + i % 5; rng = np.random.default_rng(10000 + i)
        pick = [draws[k][j] for j in sorted(rng.choice(len(draws[k]), 15, replace=False))]
        rows = [dict(key=t['key'], goal=t['goal'], aim=t['aim'], cue=0.5, family=t['family'], damaged=True) for t in targets]
        rows += [dict(key=d['key'], goal=d['goal'], aim=d['aim'], cue=0.5, family='healthy', damaged=False, region=d['region']) for d in pick]
        cf = F / 'candidates' / f'cand-{start}.json'; cf.write_text(json.dumps(rows, indent=1) + '\n')
        choosers = [('s1', 'nearest'), ('s2', 'threshold:0.2')] + [(f'ppo{s}', f'learned:/work/policies/policy-seed{s}.pt') for s in SEEDS if i // 20 == s - 50]
        for arm, tag in (('truth', 'ft'), ('camera', 'fc')):
            for cname, ch in choosers:
                name = f'{tag}-{cname}-{start}'
                args = (f'--arm {arm} --start /root/dmg/configs/final/starts/start-{start}-private-environment.json --chooser {ch} '
                        f'--candidates /root/dmg/configs/final/candidates/cand-{start}.json {COMMON}' + (f' {CAMERA}' if arm == 'camera' else ''))
                lines[arm].append(f'{name} {args}')
                missions.append(dict(name=name, arm=arm, start=start, chooser=cname, draw=f'K{k}', decoys=[d['key'] for d in pick]))
    for arm in lines:
        (F / f'queue-final-{arm}.txt').write_text(
            f'# FINAL {arm} arm (prereg/PREREG-v1.md section 5; registry.json). name then dmg.mission arguments.\n' + '\n'.join(lines[arm]) + '\n')
    inputs = {f'/work/{p}': sha(W / p) for p in FROZEN}
    pkg = {str(p.relative_to(P)): sha(p) for p in sorted(F.rglob('*')) if p.is_file() and p.name != 'registry.json'}
    reg = dict(prereg='prereg/PREREG-v1.md', starts=a.n, missions=missions, n_missions={arm: len(v) for arm, v in lines.items()},
               work_inputs=inputs, package_files=pkg,
               metric='confirmed targets by revisit per mission (tools/pairs.py confirmed); pairs (PPO,S1), (PPO,S2) per start',
               decision_rule='PPO vs matched scripted policy >= +10 % with paired bootstrap 95 % CI lower bound > 0 (10,000 resamples)')
    (F / 'registry.json').write_text(json.dumps(reg, indent=1) + '\n')
    print(len(missions), 'missions,', len(inputs), 'work inputs,', len(pkg), 'package files ->', F / 'registry.json')


def check(a):
    W, P = Path(a.work_dir), Path(a.pkg_dir); reg = json.loads((P / 'configs/final/registry.json').read_text()); bad = []
    for p, h in reg['work_inputs'].items():
        f = W / p[len('/work/'):]
        if not f.exists() or sha(f) != h:
            bad.append(p)
    for p, h in reg['package_files'].items():
        if not (P / p).exists() or sha(P / p) != h:
            bad.append(p)
    print('registry check:', 'OK' if not bad else f'{len(bad)} differ: {bad[:5]}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    for c in ('build', 'check'):
        p = sp.add_parser(c); p.add_argument('work_dir'); p.add_argument('pkg_dir'); p.add_argument('--n', type=int, default=100)
    a = ap.parse_args()
    dict(build=build, check=check)[a.cmd](a)
