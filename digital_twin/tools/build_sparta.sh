#!/bin/bash
# Build the pinned SPARTA DSMC code (GPL-2.0, release tag 24Sep2025) with its bundled Kokkos CUDA backend. The source tarball
# is verified by sha256, the patches under config/damage/sparta are applied, and MPI is SPARTA's serial stub library because
# one process drives one GPU.
# Pure compilation, so the cpu partition:
#   srun -p cpu --cpus-per-task=16 --mem=32G bash tools/build_sparta.sh, from the package root
set -euo pipefail
ROOT="${DT_SPARTA_ROOT:-/data/scratch/$USER/g1_24_fault_pack_v2/codes/sparta-build}"
SRC_ROOT="${DT_SPARTA_SRC:-/data/scratch/$USER/envs/src}"
CUDA_HOME="${DT_SPARTA_CUDA_HOME:-/usr/local/cuda-13.0}"
KOKKOS_ARCH="${DT_SPARTA_KOKKOS_ARCH:-BLACKWELL120}"
SM="${DT_SPARTA_SM:-sm_120}"
HOST_CXX="${DT_SPARTA_CXX:-/usr/bin/g++}"
HOST_CC="${DT_SPARTA_CC:-/usr/bin/gcc}"
CMAKE="${DT_CMAKE:-$(command -v cmake)}"
JOBS="${SLURM_CPUS_PER_TASK:-8}"
SPARTA_TAG="24Sep2025"
SPARTA_COMMIT="4e6b30b005ad4ebc0802cf419a556bb0a07818dd"
SPARTA_SHA256="6a77ec8210ac9d0c46666539717ee780bf713e969126a0f11ad633912ca08c8a"
TARBALL="$SRC_ROOT/sparta-${SPARTA_COMMIT:0:8}.tar.gz"
WORK="$ROOT/kokkos_cuda"
echo "[BUILD start] sparta=$SPARTA_TAG commit=$SPARTA_COMMIT cuda=$CUDA_HOME kokkos_arch=$KOKKOS_ARCH cxx=$HOST_CXX cmake=$CMAKE ($("$CMAKE" --version | head -1)) jobs=$JOBS root=$ROOT job=${SLURM_JOB_ID:-none}"
mkdir -p "$SRC_ROOT" "$ROOT"
if [ ! -f "$TARBALL" ]; then
  echo "[BUILD fetch] https://codeload.github.com/sparta/sparta/tar.gz/$SPARTA_COMMIT retrieved_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  curl -sL -o "$TARBALL" "https://codeload.github.com/sparta/sparta/tar.gz/$SPARTA_COMMIT"
fi
echo "$SPARTA_SHA256  $TARBALL" | sha256sum -c -
rm -rf "$WORK" && mkdir -p "$WORK"
tar -xzf "$TARBALL" -C "$WORK" --strip-components=1
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
for PATCHFILE in "$PKG"/config/damage/sparta/*.patch; do
  echo "[BUILD patch] $(basename "$PATCHFILE") sha256=$(sha256sum "$PATCHFILE" | cut -c1-16)"
  ( cd "$WORK" && patch -p1 --forward < "$PATCHFILE" )
done
echo "[BUILD kokkos] bundled $(grep -oP 'Kokkos_VERSION_(MAJOR|MINOR|PATCH) \K[0-9]+' "$WORK/lib/kokkos/CMakeLists.txt" | paste -sd.)"
export PATH="$CUDA_HOME/bin:$PATH" CUDA_ROOT="$CUDA_HOME" NVCC_WRAPPER_DEFAULT_COMPILER="$HOST_CXX"
# nvcc_wrapper falls back to sm_70 when no architecture is given, which CUDA 13 no longer compiles, so the compiler probe needs the target
"$CMAKE" -S "$WORK/cmake" -B "$WORK/build" -C "$WORK/cmake/presets/kokkos_cuda.cmake" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-g -O3 -arch=$SM" \
    -DCMAKE_C_COMPILER="$HOST_CC" -DBUILD_MPI=OFF -DPKG_MPI_STUBS=ON -DKokkos_ARCH_KEPLER35=OFF -DKokkos_ARCH_"$KOKKOS_ARCH"=ON \
    > "$WORK/configure.log" 2>&1 || { tail -40 "$WORK/configure.log"; echo "[BUILD fail] configure log=$WORK/configure.log"; exit 1; }
"$CMAKE" --build "$WORK/build" -j "$JOBS" > "$WORK/build.log" 2>&1 || { grep -m 20 -B2 -A6 "error" "$WORK/build.log"; echo "[BUILD fail] log=$WORK/build.log"; exit 1; }
BIN="$(find "$WORK/build" -maxdepth 2 -type f -name 'spa_*' -perm -u+x | head -1)"
[ -n "$BIN" ] || { echo "[BUILD fail] no spa_* executable under $WORK/build"; exit 1; }
echo "[BUILD done] binary=$BIN bytes=$(stat -c %s "$BIN") sha256=$(sha256sum "$BIN" | cut -c1-16) sm=$("$CUDA_HOME/bin/cuobjdump" --list-elf "$BIN" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')"
