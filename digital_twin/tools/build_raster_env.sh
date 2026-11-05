#!/bin/bash
# Build the pinned nvdiffrast environment the rasterization study's CUDA raster lane runs in. A venv over the jwst-rl
# interpreter reuses its PyTorch build; usd-core and nvdiffrast are added at the versions environment/raster-nvdiffrast.requirements.lock
# pins, the nvdiffrast source verified by its sha256 before it is compiled. Pure compilation, so the cpu partition:
#   sbatch -p cpu --cpus-per-task=16 --mem=32G --time=01:00:00 tools/build_raster_env.sh, submitted from the package root or a published bundle root
set -euo pipefail
BASE="${DT_RASTER_ENV_BASE:-/data/shared/env/miniforge3/envs/jwst-rl}"
ENV_ROOT="${DT_RASTER_ENV:-/data/scratch/$USER/envs/raster-nvdiffrast}"
SRC_ROOT="${DT_RASTER_ENV_SRC:-/data/scratch/$USER/envs/src}"
CUDA_HOME="${DT_RASTER_CUDA_HOME:-/usr/local/cuda}"
ARCH_LIST="${DT_RASTER_TORCH_CUDA_ARCH_LIST:-12.0}"
NVDIFFRAST_COMMIT="253ac4fcea7de5f396371124af597e6cc957bfae"
NVDIFFRAST_SHA256="351a15c952448fdc24c069eeedb2f7836071ff87ab30792265cd0f43cc5fb0f8"
USD_CORE="usd-core==26.5"
NINJA="ninja==1.13.2"
TARBALL="$SRC_ROOT/nvdiffrast-${NVDIFFRAST_COMMIT:0:8}.tar.gz"
echo "[ENV start] base=$BASE env=$ENV_ROOT cuda_home=$CUDA_HOME arch=$ARCH_LIST nvdiffrast=$NVDIFFRAST_COMMIT job=${SLURM_JOB_ID:-none}"
if [ -e "$ENV_ROOT" ]; then echo "[ENV refuse] $ENV_ROOT exists; remove it or set DT_RASTER_ENV to a new path"; exit 2; fi
mkdir -p "$SRC_ROOT"
if [ ! -f "$TARBALL" ]; then
  echo "[ENV fetch] https://codeload.github.com/NVlabs/nvdiffrast/tar.gz/$NVDIFFRAST_COMMIT retrieved_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  curl -sL -o "$TARBALL" "https://codeload.github.com/NVlabs/nvdiffrast/tar.gz/$NVDIFFRAST_COMMIT"
fi
echo "$NVDIFFRAST_SHA256  $TARBALL" | sha256sum -c -
"$BASE/bin/python" -m venv --system-site-packages "$ENV_ROOT"
"$ENV_ROOT/bin/python" -m pip install --no-input "$USD_CORE" "$NINJA"
export CUDA_HOME PATH="$CUDA_HOME/bin:$ENV_ROOT/bin:$PATH" TORCH_CUDA_ARCH_LIST="$ARCH_LIST" MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}"
"$ENV_ROOT/bin/python" -m pip install --no-input --no-build-isolation --no-deps "$TARBALL"
"$ENV_ROOT/bin/python" "${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/tools/raster_env_freeze.py" --source "nvdiffrast=https://codeload.github.com/NVlabs/nvdiffrast/tar.gz/$NVDIFFRAST_COMMIT#sha256=$NVDIFFRAST_SHA256" > "$ENV_ROOT/freeze.txt"
"$ENV_ROOT/bin/python" - <<'PY'
import importlib.metadata as md, torch, pxr, nvdiffrast, sys
from pxr import Usd
print(f"[ENV check] python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda} usd={Usd.GetVersion()} nvdiffrast={md.version('nvdiffrast')} module={nvdiffrast.__file__}")
PY
echo "[ENV done] env=$ENV_ROOT freeze=$ENV_ROOT/freeze.txt"
