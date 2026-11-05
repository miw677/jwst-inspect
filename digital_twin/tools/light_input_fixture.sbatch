#!/bin/bash
#SBATCH --job-name=dt-light-inputs
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Run phases of tools/light_input_fixture.py inside this allocation: LIF_ATTEMPT names the authored attempt, LIF_PHASES the phases in order.
set -euo pipefail
: "${LIF_ATTEMPT:?set LIF_ATTEMPT to the authored attempt root}"
: "${LIF_PHASES:=rtx raster compare}"
PACKAGE_ROOT="${LIF_PACKAGE_ROOT:-$HOME/jwst_inspect/digital_twin}"
PYTHON="${DT_RASTER_ENV_PYTHON:-/data/scratch/$USER/envs/raster-nvdiffrast/bin/python}"
cd "$PACKAGE_ROOT"
echo "[LIF job] job_id=$SLURM_JOB_ID attempt=$LIF_ATTEMPT phases=$LIF_PHASES python=$PYTHON visible=${CUDA_VISIBLE_DEVICES:-unset} commit=$(git rev-parse HEAD)"
jwst-gpu-budget || true
nvidia-smi --query-gpu=uuid,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
FIGURE_PYTHON="${LIF_FIGURE_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
# the torch soft-shadow backend renders the fixture under its own tag first, so the backends phase can hold the default against it
if [ -n "${LIF_TORCH_REFERENCE:-}" ]; then
  DT_NVDR_PCSS_BACKEND=torch DT_LIF_RASTER_TAG=torch PYTHONPATH=src PYTHONUNBUFFERED=1 "$PYTHON" tools/light_input_fixture.py raster --attempt "$LIF_ATTEMPT"
fi
for phase in $LIF_PHASES; do
  echo "[LIF job] phase=$phase start=$(date -u +%FT%TZ)"
  # the figure only lays out arrays the compare phase computed on the device, in the kernel that carries matplotlib
  runner="$PYTHON"; [ "$phase" = figure ] && runner="$FIGURE_PYTHON"
  PYTHONPATH=src PYTHONUNBUFFERED=1 "$runner" tools/light_input_fixture.py "$phase" --attempt "$LIF_ATTEMPT"
  echo "[LIF job] phase=$phase done=$(date -u +%FT%TZ)"
done
# a ladder of the raster arm's lobe constant, each rendered and compared under its own tag against the same RTX frames
for k in ${LIF_LOBE_K_LADDER:-}; do
  echo "[LIF job] ladder lobe_k=$k start=$(date -u +%FT%TZ)"
  for phase in raster compare; do
    DT_NVDR_DISC_LOBE_K="$k" DT_LIF_RASTER_TAG="lobe_k_$k" PYTHONPATH=src PYTHONUNBUFFERED=1 "$PYTHON" tools/light_input_fixture.py "$phase" --attempt "$LIF_ATTEMPT"
  done
done
