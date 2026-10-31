"""Every G2_benchmark command-line module runs its main() under python -m (a missing entry point exits 0 silently)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CLI_MODULES = (
    "G2_benchmark.capture.check_source", "G2_benchmark.capture.collect_flight", "G2_benchmark.capture.material_stage",
    "G2_benchmark.dataset.build", "G2_benchmark.dataset.images", "G2_benchmark.eval.check_22900",
    "G2_benchmark.eval.compare", "G2_benchmark.eval.r2p_gap", "G2_benchmark.eval.score",
    "G2_benchmark.models.checkpoints", "G2_benchmark.raster.compare_renders", "G2_benchmark.raster.fit_light_calibration",
    "G2_benchmark.raster.randomize", "G2_benchmark.raster.render_flight", "G2_benchmark.training.select",
    "G2_benchmark.training.train",
)


@pytest.mark.parametrize("module", CLI_MODULES)
def test_module_prints_its_usage_under_python_m(module):
    pytest.importorskip("torch")
    env = {**os.environ, "PYTHONPATH": str(PACKAGE_ROOT)}
    shown = subprocess.run([sys.executable, "-m", module, "--help"], cwd=PACKAGE_ROOT, env=env, capture_output=True,
                           text=True, timeout=300)
    assert shown.returncode == 0, shown.stderr[-2000:]
    assert "usage:" in shown.stdout, f"{module} printed no usage; is its __main__ entry point missing?"
