# Shared settings for the damage-revisit launchers, sourced by dmg.sh and every job script. Builds on the camera
# navigation runtime (sbatch/camera_nav/env.sh): same container, same runtime root, same mission code at /root/v3.
#   DMG_CODE   this package, mounted at /root/dmg
#   DMG_WORK   per-attempt work folder, mounted at /work (Stage 1 tables, targets, missions, policies, logs)
#   DMG_PACK   Group 1's fault pack (published, read-only), mounted at /pack
DMG_HERE="${DMG_HERE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
DMG_CODE="${DMG_CODE:-$(cd "$DMG_HERE/../../src/damage_revisit" && pwd)}"
DMG_PACK="${DMG_PACK:-/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3}"
DMG_WORK="${DMG_WORK:-/data/groups/autonomous/runs/damage-revisit-$USER}"
# Group 1's damage-detection run of record (job 26085): paired telephoto renders and verdicts, the Stage 2 training data
DMG_G1_RUN="${DMG_G1_RUN:-/data/groups/digital_twin/records/runs/inspector_physics/damage_detection_v2__20261025T170400Z__apmc5__d2ca5d/attempt/outputs/runs/20261025T170408Z_damage_detection_v2_full/tables}"
DMG_G1_FRAMES="${DMG_G1_FRAMES:-/data/groups/digital_twin/records/runs/inspector_physics/snapshots_20261025/damage_detection_v2__20261025T170400Z__apmc5__d2ca5d__frames/directory}"   # pairs/ links into renders/, so mount the whole directory
CNAV_WORK="$DMG_WORK"
source "$DMG_HERE/../camera_nav/env.sh"
export DMG_HERE DMG_CODE DMG_PACK DMG_WORK DMG_G1_RUN DMG_G1_FRAMES
DMG_MOUNTS="$CNAV_MOUNTS,$DMG_CODE:/root/dmg,$DMG_PACK:/pack,$DMG_G1_RUN:/g1/tables:ro,$DMG_G1_FRAMES:/g1/frames:ro"

dmg_check() {
  [ "${DMG_RUNNER:-srun}" = direct ] && return 0      # already inside the container (no Slurm): nothing to check
  cnav_check || return 1
  [ -e "$DMG_PACK/labels/damage_labels.csv" ] || { echo "missing $DMG_PACK/labels/damage_labels.csv"; return 1; }
  mkdir -p "$DMG_WORK/stage1" "$DMG_WORK/missions" "$DMG_WORK/policies" "$DMG_WORK/cues" "$DMG_WORK/detector" "$DMG_WORK/logs"
}

# Run python inside the Isaac Sim container from /root/v3 with the mission code and this package on the path.
# DMG_RUNNER=direct: run in this shell, for a machine without Slurm where this script already runs inside the container
# with the mounts above (DMG_WORK=/work, DMG_CODE=/root/dmg).
dmg_py() {
  if [ "${DMG_RUNNER:-srun}" = direct ]; then
    (export HOME=/root; cd /root/v3 || exit 1
     export PYTHONPATH=/root/o2/native-raster-deps:/root/o2:/isaac-sim/exts/isaacsim.pip.nv/pip_prebundle:/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle:/root/pydeps:/root/v3:/root/dmg
     nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader; /isaac-sim/python.sh "$@")
    return
  fi
  # shellcheck disable=SC2086
  srun ${DMG_SRUN_OPTS:-} --container-image="$CNAV_IMAGE" --container-mounts="$DMG_MOUNTS" \
    bash -c 'export HOME=/root; cd /root/v3 || exit 1
      export PYTHONPATH=/root/o2/native-raster-deps:/root/o2:/isaac-sim/exts/isaacsim.pip.nv/pip_prebundle:/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle:/root/pydeps:/root/v3:/root/dmg
      nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
      /isaac-sim/python.sh "$@"' _ "$@"
}

# Mission claims, so several packs, chains or workers can share one queue. dmg_claim <name> succeeds when this worker
# now owns the mission; a claim whose job has ended (or was requeued, or whose process is gone) is taken over.
# dmg_release <name> drops it. Owner: <job id>:<restart count>:<worker>@<host>, or pid<pid> without Slurm.
dmg_owner() { echo "${SLURM_JOB_ID:-pid$$}:${SLURM_RESTART_COUNT:-0}:${DMG_WORKER:-0}@$(hostname)"; }
dmg_alive() {
  local o=$1 id rs
  [ -n "$o" ] || return 1
  id=${o%%:*}; rs=${o#*:}; rs=${rs%%:*}
  case $id in
    pid*) [ "${o#*@}" = "$(hostname)" ] && kill -0 "${id#pid}" 2>/dev/null ;;
    *) [ -n "$(squeue -h -j "$id" -o %i 2>/dev/null)" ] || return 1
       [ "$id" != "${SLURM_JOB_ID:-}" ] || [ "$rs" = "${SLURM_RESTART_COUNT:-0}" ] ;;
  esac
}
dmg_claim() {
  local c="$DMG_WORK/claims/$1" o
  mkdir -p "$DMG_WORK/claims"
  if ! mkdir "$c" 2>/dev/null; then
    o=$(cat "$c/owner" 2>/dev/null || true)
    [ -z "$o" ] && [ $(( $(date +%s) - $(stat -c %Y "$c" 2>/dev/null || echo 0) )) -lt 60 ] && return 1   # being claimed
    dmg_alive "$o" && return 1
    rm -rf "$c"; mkdir "$c" 2>/dev/null || return 1
  fi
  dmg_owner > "$c/owner"
}
dmg_release() { rm -rf "${DMG_WORK:?}/claims/$1"; }

# dmg_mid_line <queue.txt>: queue line (1-based, comments skipped) in the middle of the missions with neither a
# score.json nor a claim, so a second chain started there splits what is left with the running one. Empty when none.
dmg_mid_line() {
  local left
  mapfile -t left < <(grep -v -E '^\s*(#|$)' "$1" | awk '{print NR, $1}' | while read -r i name; do
    [ -e "$DMG_WORK/missions/$name/score.json" ] || [ -d "$DMG_WORK/claims/$name" ] || echo "$i"; done)
  [ ${#left[@]} -gt 0 ] && echo "${left[$(( ${#left[@]} / 2 ))]}"
}
