#!/bin/bash
#SBATCH --job-name=cnav-score
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# Clearance between the inspector and the telescope mesh over a whole flight: score.sbatch <name>... (finished runs in
# /work/mission/runs). Writes <run>/mesh_clearance.json. The mesh geometry is built once from the kit scene inside the
# container (CPU only) and kept in the code data folder; scoring itself is host python3 with scipy.
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
G="$CNAV_CODE/data/mesh_clearance_geom.npz"
if [ ! -e "$G" ]; then
  srun --container-image="$CNAV_IMAGE" --container-mounts="$CNAV_MOUNTS" \
    bash -c "export HOME=/root; cd /root/v3 && /root/isaacpy.sh tools/mesh_clearance.py build /root/o2 /root/v3/data/mesh_clearance_geom.npz" || exit 1
fi
runs=(); for n in "$@"; do runs+=("$CNAV_WORK/mission/runs/$n"); done
python3 "$CNAV_CODE/tools/mesh_clearance.py" score "$G" "${runs[@]}" --workers "${SLURM_CPUS_PER_TASK:-16}"
