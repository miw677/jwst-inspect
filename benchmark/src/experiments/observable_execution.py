"""Keep scheduler checks on the host and CUDA work in the pinned container."""
import json
import os
from pathlib import Path
import subprocess


def command(repo, invocation, native_path, libraries, plugins, allocation):
    repo = Path(repo).resolve()
    pin = json.loads((repo/'benchmark/configs/g2_native_projection_environment.json').read_bytes())
    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    with Path(allocation).open('x') as stream:
        stream.write(raw)
    home = Path.home().resolve()
    target = invocation[2:] if invocation[1] == '-B' else invocation[1:]
    native = [invocation[0], '-B', str(repo/'benchmark/src/experiments/observable_native_entry.py'), *target]
    return ['srun', '--ntasks=1', f'--container-image={pin["container"]}', '--no-container-entrypoint', '--container-writable',
            f'--container-mounts=/data:/data,{home}:{home}', f'--container-workdir={repo}', 'env',
            'PATH=/data/shared/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
            'PYTHONDONTWRITEBYTECODE=1', f'PYTHONPATH={native_path}', f'LD_LIBRARY_PATH={libraries}',
            f'PXR_PLUGINPATH_NAME={plugins}', f'G2_OBSERVABLE_ALLOCATION={allocation}',
            f'G2_OBSERVABLE_USD_ROOT={Path(libraries).parent}', f'G2_OBSERVABLE_ISAACLAB_SITE={pin["isaaclab_site_packages"]}', *native]
