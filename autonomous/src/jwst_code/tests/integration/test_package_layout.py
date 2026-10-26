"""Tests corresponding to integration/test_package_layout.py."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def test_launchers_keep_scene_observation_and_controller_independent():
    launcher_paths = (
        ROOT / "sbatch" / "run_batch.sbatch",
        ROOT / "sbatch" / "run_webrtc.sh",
    )

    for launcher_path in launcher_paths:
        launcher = launcher_path.read_text(encoding="utf-8")
        assert 'SCENE_SOURCE="${SCENE_SOURCE:-group1}"' in launcher
        assert (
            'OBSERVATION_SOURCE="${OBSERVATION_SOURCE:-truth}"'
            in launcher
        )
        assert 'CONTROLLER="${CONTROLLER:-scripted}"' in launcher
        assert '--scene-source "${SCENE_SOURCE}"' in launcher
        assert '--observation-source "${OBSERVATION_SOURCE}"' in launcher
        assert '--controller "${CONTROLLER}"' in launcher
        assert "group2_rt|group2_pt" in launcher
        assert "not runnable" in launcher
        assert 'if [[ "${SCENE_SOURCE}" == "simple" && ! -r "${SCENE_USD}" ]]' in launcher
        assert 'if [[ "${SCENE_SOURCE}" == "group1" && -n "${GROUP1_SCENE_USD}" && ! -r ' in launcher

    batch_launcher = launcher_paths[0].read_text(encoding="utf-8")
    webrtc_launcher = launcher_paths[1].read_text(encoding="utf-8")
    assert "#SBATCH --partition=batch" in batch_launcher
    assert "--headless" not in batch_launcher
    assert 'STREAM_PARTITION="${STREAM_PARTITION:-interactive}"' in (
        webrtc_launcher
    )
    assert 'GPU_SHARDS="${GPU_SHARDS:-}"' in webrtc_launcher
    assert 'if [[ -z "${GPU_SHARDS}" ]]' in webrtc_launcher
    assert "GPU_SHARDS=4" in webrtc_launcher
    assert 'DISPLAY_SPEED="${DISPLAY_SPEED:-4}"' in webrtc_launcher
    assert '--display-speed "${DISPLAY_SPEED}"' in webrtc_launcher
    assert (
        "\n            --livestream 2"
        "\n            --viz kit"
        '\n            --kit_args "${kit_args}"'
    ) in webrtc_launcher
    assert "\n            --enable_cameras" not in webrtc_launcher
    assert "primaryStream/allowDynamicResize=false" in webrtc_launcher
    assert 'VALIDATION_FRAME="${VALIDATION_FRAME:-}"' in webrtc_launcher
    assert '--capture-frame "${VALIDATION_FRAME}"' in webrtc_launcher
    assert '[[ -n "${VALIDATION_FRAME}" && ! -s ' in webrtc_launcher


def test_core_imports_without_any_platform_or_dashboard():
    # Executed in a fresh interpreter so cached modules cannot hide a coupling.
    code = '''
import importlib.abc, sys
class NoPlatform(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'interface', 'launchers', 'isaaclab', 'isaaclab_rl', 'isaacsim', 'omni', 'pxr'}:
            raise RuntimeError('Core imported a platform module: ' + fullname)
sys.meta_path.insert(0, NoPlatform())
import autonomous.environment.inspection_environment
import autonomous.environment.task_rules
import autonomous.controllers.scripted_controller
import autonomous.controllers.ppo_controller
import autonomous.controllers.guided_scripted_controller
'''
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
