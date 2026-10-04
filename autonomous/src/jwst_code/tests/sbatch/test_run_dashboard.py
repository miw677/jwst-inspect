"""Tests corresponding to sbatch/test_run_dashboard.py."""

from pathlib import Path
import json
import os
import pytest
import shutil
import subprocess
import sys


def test_shell_locates_moved_project_without_hardcoded_home(tmp_path):
    bash = os.environ.get("JWST_TEST_BASH") or shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    project = tmp_path / "moved checkout with spaces"
    (project / "sbatch").mkdir(parents=True)
    (project / "interface/dashboard").mkdir(parents=True)
    script = project / "sbatch/run_dashboard.sh"
    script.write_bytes((Path(__file__).resolve().parents[2] / "sbatch/run_dashboard.sh").read_bytes())
    (project / "interface/dashboard/dashboard_workstation.py").write_text(
        "import json, os, pathlib\nprint(json.dumps({'root':str(pathlib.Path(os.environ['INSPECTION_ROOT']).resolve())}))\n")
    (project / "launchers").mkdir()
    (project / "launchers/run_dashboard.py").write_text(
        "import json, os, pathlib, sys\n"
        "print(json.dumps({'root':str(pathlib.Path(os.environ['INSPECTION_ROOT']).resolve()), 'args':sys.argv[1:]}))\n")
    (project / "interface/workstation_backend.py").write_text(
        "import json, os, pathlib, sys\n"
        "print(json.dumps({'root':str(pathlib.Path(os.environ['INSPECTION_ROOT']).resolve()), 'args':sys.argv[1:]}))\n")
    env = os.environ.copy()
    env.update(JWST_DASHBOARD_PYTHON=Path(sys.executable).as_posix(), ISAACLAB_ROOT=str(tmp_path / "no activation"),
               INSPECTION_ROOT="/wrong/old/checkout")
    result = subprocess.run([bash, str(script)], env=env, text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(json.loads(result.stdout)["root"]) == project.resolve()
    # Slurm runs a spool copy. Only submitted worker modes use the exported
    # original root, so relocating the temporary batch script is harmless.
    spool = tmp_path / "slurm spool"
    spool.mkdir()
    spooled_script = spool / "slurm_script"
    spooled_script.write_bytes(script.read_bytes())
    env['INSPECTION_ROOT'] = project.as_posix()
    result = subprocess.run([bash, str(spooled_script), '--serve', 'session.json'], env=env,
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(json.loads(result.stdout)['root']) == project.resolve()
    assert json.loads(result.stdout)['args'] == ['--serve', 'session.json']
    streamed = subprocess.run([bash, str(spooled_script), '--stream-worker'], env=env,
                              text=True, capture_output=True, timeout=20)
    assert streamed.returncode == 0, streamed.stderr
    assert Path(json.loads(streamed.stdout)['root']) == project.resolve()
    assert json.loads(streamed.stdout)['args'] == ['--stream-worker']
