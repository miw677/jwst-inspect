"""Write start configs (configs/start-<split><NNN>-private-environment.json) for registered DEV/FINAL cases.

Same math as flights.scenario_adapter.physical_reset (home + registered offset; nominal pointing at the
atlas-139 aim, then the registered body rotation vector), applied to any split; HOME, aim and the camera
mount come from the existing final000 config. IMU seed = int(scenario_sha256[:8], 16) and indexed noise
family = scenario family, as the original runner. Check: regenerating final000 reproduces the stored file.

Usage (inside the container): /root/isaacpy.sh tools/make_start.py DEV 0 1 2 ... | FINAL 1 2 ...
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/root/o2')
from evaluation.scenarios import scenario  # noqa: E402
from navigation.estimate import exp_rotation  # noqa: E402
from navigation.execution import matrix_quaternion, pointing, rotation  # noqa: E402

CFG = Path(__file__).resolve().parents[1] / 'configs'
R_B_CGL = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])


def make(base, split, index):
    reg = scenario(split, index)
    home = np.asarray(base['nominal_source']['HOME_J_m']); aim = np.asarray(base['native_constructor_kwargs']['initial_aim'])
    p = home + np.asarray(reg['start_offset_world_m'])
    R = rotation(pointing(p, aim, R_B_CGL)) @ exp_rotation(np.asarray(reg['start_rotation_vector_body_rad']))
    env = copy.deepcopy(base)
    env['native_constructor_kwargs']['initial_position'] = p.tolist()
    env['native_constructor_kwargs']['initial_quaternion_wxyz'] = np.asarray(matrix_quaternion(R)).tolist()
    env['original_IMU_seed'] = int(reg['scenario_sha256'][:8], 16)
    env['original_indexed_noise_seed'] = reg['family']
    env['indexed_noise_provenance']['family'] = reg['family']
    env['registered_case'] = reg; env['registered_case_sha256'] = reg['scenario_sha256']; env['role'] = split
    env['derivation'] = 'oa-v3 tools/make_start.py: physical_reset math (home + registered offset/attitude, atlas-139 aim)'
    return env


def main():
    base = json.loads((CFG / 'start-final000-private-environment.json').read_text())
    again = make(base, 'FINAL', 0)
    for k in ('initial_position', 'initial_quaternion_wxyz'):
        d = np.abs(np.subtract(again['native_constructor_kwargs'][k], base['native_constructor_kwargs'][k])).max()
        assert d < 1e-12, (k, d)
    assert again['original_IMU_seed'] == base['original_IMU_seed']
    split = sys.argv[1]
    for i in map(int, sys.argv[2:]):
        env = make(base, split, i)
        out = CFG / f'start-{split.lower()}{i:03d}-private-environment.json'
        out.write_text(json.dumps(env, indent=2) + '\n')
        print(out.name, np.round(env['native_constructor_kwargs']['initial_position'], 3).tolist(), env['original_IMU_seed'])


if __name__ == '__main__':
    main()
