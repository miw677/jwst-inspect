"""FINAL start configs for the damage-revisit study (prereg/PREREG-v1.md section 5): dfin000-dfin099.

  /isaac-sim/python.sh tools/final_starts.py <base start-final000 json> <out_dir> [--n 100]

The option-a scenario stream registers only 10 FINAL cases, all flown before. These 100 starts use the same stream
functions and bounds (evaluation.scenarios.vector: offset 0.2 m, attitude 0.00872664626 rad) and the same physical
reset math as camera_nav/tools/make_start.py (HOME + offset, atlas-139 aim, then the body rotation), under their own
family names dmg-final-mission-NNN, so their disturbance and IMU streams are new too. Check: the generator applied to
the family final-mission-000 reproduces the stored final000 start.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/root/o2')
from evaluation.scenarios import ROOT, VERSION, digest, vector  # noqa: E402
from navigation.estimate import exp_rotation  # noqa: E402
from navigation.execution import matrix_quaternion, pointing, rotation  # noqa: E402

R_B_CGL = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])


def case(family, split, index):
    """Same fields and hashing as evaluation.scenarios.scenario, for any family name."""
    streams = {"version": VERSION, "root": ROOT, "family": family,
               "physics_dt_s": 0.1, "disturbance_function": "evaluation.scenarios.disturbance"}
    item = {"id": family, "family": family, "split": split, "index": index,
            "start_offset_world_m": vector(family, "start_position", 0, 0.2),
            "start_rotation_vector_body_rad": vector(family, "start_attitude", 0, 0.00872664626),
            "initial_velocity_world_mps": [0.0, 0.0, 0.0],
            "stream_sha256": digest(streams), "streams": streams,
            "arm_execution_order": ["truth", "fast", "pt"][index % 3:] + ["truth", "fast", "pt"][:index % 3],
            "scope": "fresh independent mission family on fixed known scene; base home/aim supplied by frozen navigation mission"}
    item["scenario_sha256"] = digest(item)
    return item


def make(base, reg, role):
    home = np.asarray(base['nominal_source']['HOME_J_m']); aim = np.asarray(base['native_constructor_kwargs']['initial_aim'])
    p = home + np.asarray(reg['start_offset_world_m'])
    R = rotation(pointing(p, aim, R_B_CGL)) @ exp_rotation(np.asarray(reg['start_rotation_vector_body_rad']))
    env = copy.deepcopy(base)
    env['native_constructor_kwargs']['initial_position'] = p.tolist()
    env['native_constructor_kwargs']['initial_quaternion_wxyz'] = np.asarray(matrix_quaternion(R)).tolist()
    env['original_IMU_seed'] = int(reg['scenario_sha256'][:8], 16)
    env['original_indexed_noise_seed'] = reg['family']
    env['indexed_noise_provenance']['family'] = reg['family']
    env['registered_case'] = reg; env['registered_case_sha256'] = reg['scenario_sha256']; env['role'] = role
    env['derivation'] = 'damage_revisit tools/final_starts.py: physical_reset math (home + offset/attitude, atlas-139 aim)'
    return env


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('out_dir'); ap.add_argument('--n', type=int, default=100)
    a = ap.parse_args()
    base = json.loads(Path(a.base).read_text())
    again = make(base, case('final-mission-000', 'FINAL', 0), 'FINAL')
    for k in ('initial_position', 'initial_quaternion_wxyz'):
        d = np.abs(np.subtract(again['native_constructor_kwargs'][k], base['native_constructor_kwargs'][k])).max()
        assert d < 1e-12, (k, d)
    assert again['original_IMU_seed'] == base['original_IMU_seed']
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        env = make(base, case(f'dmg-final-mission-{i:03d}', 'DMG_FINAL', i), 'DMG_FINAL')
        (out / f'start-dfin{i:03d}-private-environment.json').write_text(json.dumps(env, indent=2) + '\n')
    print(a.n, 'starts ->', out, 'e.g. dfin000', np.round(make(base, case('dmg-final-mission-000', 'DMG_FINAL', 0), 'x')['native_constructor_kwargs']['initial_position'], 3))


if __name__ == '__main__':
    main()
