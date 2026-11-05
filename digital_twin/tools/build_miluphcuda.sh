#!/bin/bash
# Build the pinned miluphcuda SPH code (GPL-3.0) for each compile-time variant under config/damage/miluphcuda. The source
# tarball is verified by sha256, libconfig and HDF5 come from a pinned conda-forge prefix, and parameter.h is the upstream
# header with the variant's define overrides applied, so every binary is reproducible from this file and the variant list.
# Pure compilation, so the cpu partition:
#   srun -p cpu --cpus-per-task=16 --mem=16G bash tools/build_miluphcuda.sh nakamura [variant ...], from the package root
set -euo pipefail
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ROOT="${DT_MILUPH_ROOT:-/data/scratch/$USER/g1_24_fault_pack_v2/codes/miluphcuda-build}"
ENV_ROOT="${DT_MILUPH_ENV:-/data/scratch/$USER/envs/miluphcuda-deps}"
SRC_ROOT="${DT_MILUPH_SRC:-/data/scratch/$USER/envs/src}"
CONDA="${DT_CONDA:-/data/shared/env/miniforge3/bin/mamba}"
CUDA_HOME="${DT_MILUPH_CUDA_HOME:-/usr/local/cuda-13.0}"
ARCH="${DT_MILUPH_ARCH:-sm_120}"
CXX="${DT_MILUPH_CXX:-/usr/bin/g++}"
JOBS="${SLURM_CPUS_PER_TASK:-8}"
MILUPH_COMMIT="2bb081c2168108ff82ab12ae859c4375b610b0e9"
MILUPH_SHA256="c29a49e48bb02ec259e0b9250e5902fe47732d096f784f8b50f2df6a3e694458"
DEPS="libconfig=1.7.3=h59595ed_0 hdf5=1.14.4=nompi_h2d575fe_105"
TARBALL="$SRC_ROOT/miluphcuda-${MILUPH_COMMIT:0:8}.tar.gz"
[ "$#" -ge 1 ] || { echo "[BUILD refuse] name at least one variant from $PKG/config/damage/miluphcuda"; exit 2; }
echo "[BUILD start] commit=$MILUPH_COMMIT cuda=$CUDA_HOME arch=$ARCH cxx=$CXX jobs=$JOBS variants=$* root=$ROOT job=${SLURM_JOB_ID:-none}"
mkdir -p "$SRC_ROOT" "$ROOT"
if [ ! -f "$TARBALL" ]; then
  echo "[BUILD fetch] https://codeload.github.com/christophmschaefer/miluphcuda/tar.gz/$MILUPH_COMMIT retrieved_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  curl -sL -o "$TARBALL" "https://codeload.github.com/christophmschaefer/miluphcuda/tar.gz/$MILUPH_COMMIT"
fi
echo "$MILUPH_SHA256  $TARBALL" | sha256sum -c -
if [ ! -f "$ENV_ROOT/include/libconfig.h" ]; then
  echo "[BUILD deps] creating $ENV_ROOT with $DEPS from conda-forge"
  "$CONDA" create -y -q -p "$ENV_ROOT" -c conda-forge --override-channels $DEPS
fi
"$CONDA" list -p "$ENV_ROOT" --explicit --md5 > "$ROOT/deps.lock"
echo "[BUILD deps] lock=$ROOT/deps.lock packages=$(grep -c '^https' "$ROOT/deps.lock")"
for VARIANT in "$@"; do
  DEFINES="$PKG/config/damage/miluphcuda/$VARIANT.defines"
  [ -f "$DEFINES" ] || { echo "[BUILD refuse] missing $DEFINES"; exit 2; }
  WORK="$ROOT/$VARIANT"
  rm -rf "$WORK" && mkdir -p "$WORK"
  tar -xzf "$TARBALL" -C "$WORK" --strip-components=1
  for PATCHFILE in $(awk '$1 == "patch" {print $2}' "$DEFINES"); do
    echo "[BUILD patch] $PATCHFILE sha256=$(sha256sum "$PKG/config/damage/miluphcuda/$PATCHFILE" | cut -c1-16)"
    ( cd "$WORK" && patch -p1 --forward < "$PKG/config/damage/miluphcuda/$PATCHFILE" )
  done
  python3 - "$WORK/include" "$DEFINES" <<'PY'
import re, sys
from pathlib import Path
include, defines = Path(sys.argv[1]), sys.argv[2]
wanted = []
for line in open(defines):
    line = line.split("#", 1)[0].strip()
    if line and not line.startswith("patch "):
        parts = line.split()
        wanted.append(("parameter.h", *parts) if len(parts) == 2 else tuple(parts))
for header, name, value in wanted:
    path = include / header
    text, hits = re.subn(rf"^(#define\s+{name}\s+)\S+", rf"\g<1>{value}", path.read_text(), flags=re.M)
    if hits != 1:
        sys.exit(f"[BUILD refuse] {name} matched {hits} defines in {header}")
    path.write_text(text)
print(f"[BUILD defines] {len(wanted)} overrides applied from {defines} to {sorted({w[0] for w in wanted})}")
PY
  cp "$DEFINES" "$WORK/variant.defines"
  ( cd "$WORK" && make -j "$JOBS" CC="$CXX" CUDA_DIR="$CUDA_HOME" GPU_ARCH="-arch=$ARCH" GIT_VERSION="${MILUPH_COMMIT:0:12}" \
      INCLUDE_DIRS="-Iinclude -I$CUDA_HOME/include -I$ENV_ROOT/include" \
      LDFLAGS="-lm -ccbin $CXX -L$CUDA_HOME/lib64 -L$ENV_ROOT/lib -lcudart -lpthread -lconfig -lhdf5 -Xlinker -rpath=$ENV_ROOT/lib" \
      > "$WORK/build.log" 2>&1 ) || { tail -30 "$WORK/build.log"; echo "[BUILD fail] variant=$VARIANT log=$WORK/build.log"; exit 1; }
  BIN="$WORK/build/miluphcuda"
  echo "[BUILD done] variant=$VARIANT binary=$BIN bytes=$(stat -c %s "$BIN") sha256=$(sha256sum "$BIN" | cut -c1-16) sm=$("$CUDA_HOME/bin/cuobjdump" --list-elf "$BIN" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')"
done
