"""Build full-arm notebooks and retain capture completion without scientific acceptance."""
from pathlib import Path
import shutil
import subprocess

from full_flight_launch import digest, load, write


def runtime_bindings(repo, measured_repo):
    """Bind unchanged configuration and generation sources when relocating the launcher."""
    repo, measured_repo = map(Path, (repo, measured_repo))
    names = [{path.relative_to(root) for path in (root/'benchmark/src/generation').rglob('*.py')}
             for root in (repo, measured_repo)]
    if names[0] != names[1]:
        raise ValueError('Full capture generation source census differs from measurement')
    names[0].add(Path('benchmark/configs/g2_native_projection_environment.json'))
    files = {}
    for name in sorted(names[0]):
        current, measured = repo/name, measured_repo/name
        checksum = digest(measured)
        if digest(current) != checksum:
            raise ValueError(f'Full capture runtime dependency differs from measurement: {name}')
        files.update({str(current): checksum, str(measured): checksum})
    return files


def build(attempt):
    """Build the dedicated full-capture template independently of probe diagnostics."""
    repo = Path(__file__).resolve().parents[3]
    attempt = Path(attempt)
    source = repo/'benchmark/notebooks/g2_separate_arm_capture.py'
    target = attempt/'evidence.py'
    if target.exists() or target.with_suffix('.ipynb').exists():
        raise ValueError('Full-capture notebook output already exists')
    shutil.copy2(source, target)
    subprocess.run(['jwst-nb', 'check', str(target)], check=True)
    subprocess.run(['jwst-nb', 'build', str(target)], check=True)
    return source


def finalize(native, role, output):
    """Require the complete enrolled arm and clean monitoring before retaining its receipt."""
    native, output = Path(native), Path(output)
    if output.exists():
        raise ValueError('Capture completion receipt already exists')
    arm = load(native/'arm-result.json')
    sampler = load(native/'process-activity/receipt.json')
    admission = load(native/'admission.json')
    operating = load(native/'operating-admission.json')
    outcome = arm['native_outcome']
    enrollment = operating['temporal_enrollment']
    paths = [native/'arm-result.json', native/'admission.json', native/'operating-admission.json',
             native/'process-activity/receipt.json', Path(enrollment['path'])]
    checks = {
        'selected_role': arm['role'] == role and set(outcome['arms']) == {role},
        'full_horizon': arm['full_horizon'] is True and outcome['probe_steps'] is None
                        and arm['decisions'] == outcome['full_episode_steps'] == admission['settings']['max_steps'],
        'runtime_executed': outcome['runtime_executed'] is True,
        'enrollment_bound': digest(enrollment['path']) == enrollment['sha256'] == arm['enrollment_sha256'],
        'sampler_cleanup': sampler['completed'] is True and sampler['failure'] is None,
        'separate_capture': not (native/'result.json').exists() and arm['paired_acceptance'] is False,
    }
    receipt = {'schema': 'g2_full_arm_capture_v1', 'arm': arm, 'checks': checks,
               'capture_complete': all(checks.values()), 'sampler_sha256': digest(paths[3]),
               'files': {str(path): digest(path) for path in paths},
               'paired_acceptance': False, 'long_run_admission': False, 'full_mission_accepted': False,
               'terminal_validation_required': True, 'implementation_sha256': digest(__file__)}
    write(output, receipt)
    failed = [key for key, passed in checks.items() if not passed]
    print(f'Full-arm capture role={role} decisions={arm["decisions"]} failed={failed} receipt={output} terminal_validation_required={True}', flush=True)
    if failed:
        raise ValueError(f'Full-arm capture refused checks={failed}; retained evidence={output}')
    return receipt
