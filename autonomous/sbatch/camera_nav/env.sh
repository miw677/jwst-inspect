# Shared settings for the camera-navigation launchers, sourced by cnav.sh and by every job script.
# Override any variable in the environment before calling cnav.sh.
#   CNAV_KIT   read-only input kit: iteration-2 scene and code (o2), Python extras (pydeps), detectors, recorded flights
#   CNAV_ROOT  per-member runtime root, mounted at /root inside the container (built by setup_runtime.sh)
#   CNAV_WORK  per-attempt work folder, mounted at /work (missions, frames, video, logs)
#   CNAV_STUDY the archived R2P study (31 Oct 2026), read-only: missions, L1/L2 replays, analysis
CNAV_HERE="${CNAV_HERE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CNAV_CODE="${CNAV_CODE:-$(cd "$CNAV_HERE/../../src/camera_nav" && pwd)}"
CNAV_KIT="${CNAV_KIT:-/data/groups/autonomous/runs/camera-nav-kit/v2}"
CNAV_ROOT="${CNAV_ROOT:-$HOME/camera-nav-runtime}"
CNAV_WORK="${CNAV_WORK:-/data/groups/autonomous/runs/camera-nav-$USER}"
CNAV_IMAGE="${CNAV_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
CNAV_STUDY="${CNAV_STUDY:-/data/groups/autonomous/runs/r2p-study-20261031}"
export CNAV_HERE CNAV_CODE CNAV_KIT CNAV_ROOT CNAV_WORK CNAV_IMAGE CNAV_STUDY
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES

# Kit cache, data and logs are host folders because the image is read-only and RTX needs a shader cache.
# The host's OptiX denoiser weights are mounted because the PT profile uses the OptiX denoiser.
CNAV_MOUNTS="$CNAV_ROOT:/root,$CNAV_CODE:/root/v3,$CNAV_WORK:/work"
CNAV_MOUNTS="$CNAV_MOUNTS,$CNAV_ROOT/kit/cache:/isaac-sim/kit/cache,$CNAV_ROOT/kit/data:/isaac-sim/kit/data"
CNAV_MOUNTS="$CNAV_MOUNTS,$CNAV_ROOT/kit/logs:/isaac-sim/kit/logs,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin"

cnav_check() {
  local ok=1 p
  for p in "$CNAV_ROOT/o2" "$CNAV_ROOT/pydeps" "$CNAV_ROOT/isaacpy.sh" "$CNAV_CODE/oa" "$CNAV_CODE/data/detector-dr-v2.ts" "$CNAV_IMAGE"; do
    [ -e "$p" ] || { echo "missing $p (run sbatch/camera_nav/cnav.sh setup first)"; ok=0; }
  done
  mkdir -p "$CNAV_WORK/mission/runs" "$CNAV_WORK/frames" "$CNAV_WORK/out" "$CNAV_WORK/logs"
  [ $ok = 1 ]
}

# Run a command inside the Isaac Sim container from /root/v3 with HOME=/root; prints the granted GPU and its ECC counters first.
cnav_srun() {
  srun --container-image="$CNAV_IMAGE" --container-mounts="$CNAV_MOUNTS" \
    bash -c 'export HOME=/root; cd /root/v3 || exit 1
      nvidia-smi --query-gpu=name,uuid,memory.total,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv
      "$@"; rc=$?
      nvidia-smi --query-gpu=uuid,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv
      exit $rc' _ "$@"
}
