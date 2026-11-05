#!/bin/bash
# Build the pinned Tesseract prefix that re-reads scanned shock tables (sph_materials_v1). Pure package install, so the cpu partition:
#   srun -p cpu --cpus-per-task=2 --mem=4G bash tools/build_ocr_env.sh
set -euo pipefail
ENV_ROOT="${DT_OCR_ENV:-/data/scratch/$USER/envs/ocr}"
CONDA="${DT_CONDA:-/data/shared/env/miniforge3/bin/mamba}"
PINS="tesseract=5.5.3=h7618cdf_0 leptonica=1.87.0=h12c84f9_1"
echo "[OCR start] env=$ENV_ROOT pins=$PINS job=${SLURM_JOB_ID:-none}"
if [ ! -x "$ENV_ROOT/bin/tesseract" ]; then
  "$CONDA" create -y -q -p "$ENV_ROOT" -c conda-forge --override-channels $PINS
fi
"$CONDA" list -p "$ENV_ROOT" --explicit --md5 > "$ENV_ROOT/ocr.lock"
echo "[OCR done] $("$ENV_ROOT/bin/tesseract" --version 2>&1 | head -1) lock=$ENV_ROOT/ocr.lock"
