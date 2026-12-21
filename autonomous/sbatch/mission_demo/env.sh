# Shared settings for the mission demo launchers, sourced by demo.sh and every job script. Builds on the damage-revisit
# and camera-navigation runtime (sbatch/damage_revisit/env.sh, sbatch/camera_nav/env.sh).
#   MD_WORK   work folder of the demo, mounted at /work (missions, frames, third-person frames, telephoto frames, video)
#   MD_CODE   this package, mounted at /root/demo
MD_HERE="${MD_HERE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MD_CODE="${MD_CODE:-$(cd "$MD_HERE/../../src/mission_demo" && pwd)}"
MD_WORK="${MD_WORK:-/data/groups/autonomous/runs/mission-demo-$USER}"
MD_INPUTS="${MD_INPUTS:-/data/groups/autonomous/runs/damage-revisit-ccoffrant}"     # stage 1 tables, policies, detector data
DMG_WORK="$MD_WORK"
source "$MD_HERE/../damage_revisit/env.sh"
export MD_HERE MD_CODE MD_WORK MD_INPUTS
# Group 1's render stage references published assets and a build record by absolute path, so they keep their paths.
DMG_MOUNTS="$DMG_MOUNTS,$MD_CODE:/root/demo,/data/shared/assets:/data/shared/assets:ro,/data/shared/raw:/data/shared/raw:ro"
DMG_MOUNTS="$DMG_MOUNTS,/data/groups/digital_twin/records:/data/groups/digital_twin/records:ro"
export DMG_MOUNTS
# Group 1's stage with the damaged and healthy scenes as variants, the v3 inspector and its spots.
MD_G1_STAGE="/data/groups/digital_twin/records/runs/inspector_physics/damage_detection_v2__20261025T170400Z__apmc5__d2ca5d/attempt/outputs/runs/20261025T170408Z_damage_detection_v2_full/stages/mission_scene_v3_v3_candidate.usda"
MD_G1_PAIRS="/data/groups/digital_twin/records/runs/inspector_physics/snapshots_20261025/damage_detection_v2__20261025T170400Z__apmc5__d2ca5d__frames/directory/pairs"
# Group 1's environment, for the thermal frames.
MD_G1_PY="/data/shared/env/miniforge3/envs/jwst-dt/bin/python"
export MD_G1_STAGE MD_G1_PAIRS MD_G1_PY
