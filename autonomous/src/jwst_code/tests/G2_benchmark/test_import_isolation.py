"""G2_benchmark.models, training and eval import no platform or interface module (the family table reaches them
only through a dataset manifest), checked in a fresh interpreter so cached modules cannot hide a coupling.

This is the check the plan puts in tests/integration/test_package_layout.py; it lives here until that file may change.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MODULES = [f"G2_benchmark.{package}.{path.stem}" for package in ("models", "training", "eval", "dataset")
           for path in sorted((ROOT / "G2_benchmark" / package).glob("*.py"))
           if path.stem != "__init__" and f"{package}.{path.stem}" != "dataset.build"]


def test_g2_models_training_eval_import_without_platform():
    code = '''
import importlib, importlib.abc, sys
class NoPlatform(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'interface', 'launchers', 'isaaclab', 'isaaclab_rl', 'isaacsim', 'omni', 'pxr'}:
            raise RuntimeError('G2 model/training/eval code imported a platform module: ' + fullname)
sys.meta_path.insert(0, NoPlatform())
for name in sys.argv[1:]:
    importlib.import_module(name)
'''
    assert "G2_benchmark.training.train" in MODULES and "G2_benchmark.dataset.images" in MODULES
    result = subprocess.run([sys.executable, "-B", "-c", code, *MODULES], cwd=ROOT, capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
