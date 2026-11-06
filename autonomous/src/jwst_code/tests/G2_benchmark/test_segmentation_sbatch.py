"""The segmentation job scripts and modules: no account paths, the trainer's requeue/signal contract, shell syntax."""
from pathlib import Path
import re
import shutil
import subprocess

import pytest

G2 = Path(__file__).resolve().parents[2] / "G2_benchmark"
SCRIPTS = [G2 / "sbatch" / name for name in ("build_dataset.sbatch", "train_segmentation.sbatch",
                                             "eval_segmentation.sbatch", "render_randomized.sbatch",
                                             "train_campaign_aws.sbatch")]
SOURCES = [*SCRIPTS, *(path for package in ("models", "dataset", "training", "eval")
                       for path in sorted((G2 / package).glob("*.py")) if path.name != "metrics.py")]
# A home folder, a scratch folder named other than by $USER, ${USER}, %u, a placeholder or a format field, or a
# personal Raster interpreter.
ACCOUNT_PATHS = (re.compile(rb"/home/[A-Za-z]"), re.compile(rb"/data/scratch/(?!\$USER|\$\{USER\}|%u|<|\{)"),
                 re.compile(rb"/envs/raster-nvdiffrast"))


def test_no_account_paths_and_lf_line_ends():
    for path in SOURCES:
        text = path.read_bytes()
        assert b"\r" not in text, path
        assert not any(pattern.search(text) for pattern in ACCOUNT_PATHS), path


def test_train_script_keeps_its_requeue_contract():
    text = SCRIPTS[1].read_text(encoding="utf-8")
    for line in ("#SBATCH --requeue", "#SBATCH --signal=TERM@180", "#SBATCH --partition=interactive",
                 "#SBATCH --time=03:00:00", 'OUT="${OUT:-${G2_ROOT}/models/${MODEL}/run_${SLURM_JOB_ID}}"',
                 "--resume auto", "OMP_NUM_THREADS=2"):
        assert line in text
    assert "SLURM_RESTART_COUNT}" not in text.split("\nOUT=")[1].splitlines()[0]
    assert " -S " not in text and "-u -B -m G2_benchmark.training.train" in text


def test_eval_script_gives_the_cpu_check_its_cores_and_passes_the_mismatch_flag():
    text = SCRIPTS[2].read_text(encoding="utf-8")
    check = text.split("    check22900)")[1].split(";;")[0]
    assert 'OMP_NUM_THREADS="${threads}" srun' in check and "SLURM_CPUS_PER_TASK" in check
    assert text.count("--allow-train-mismatch") == 2


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_scripts_parse():
    for path in SCRIPTS:
        result = subprocess.run(["bash", "-n", path.as_posix()], capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, (path, result.stderr)
