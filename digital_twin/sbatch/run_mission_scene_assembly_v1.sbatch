#!/bin/bash
#SBATCH -J dt-mission-assembly
#SBATCH -p batch
#SBATCH --gres=shard:admin:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_mission_assembly_%j.log

# G1-09 mission scene assembly: writes the mission root from the release configuration DT_MISSION_CONFIG and checks every target and scenario combination, normal maps included.
# Texture decode for the normal-map audit runs inside this grant; nothing renders.
set -euo pipefail
PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
test -f "$ATTEMPT/attempt.json" || { echo "mission-assembly refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
CONFIG="${DT_MISSION_CONFIG:-config/releases/mission_scene_v3.yaml}"
NAME="$("$PY/python" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["root_name"].removesuffix(".usda"))' "$CONFIG")"
mkdir -p "$ATTEMPT/logs" "$ATTEMPT/outputs/reports"
scontrol show job "$SLURM_JOB_ID" > "$ATTEMPT/outputs/reports/allocation_${SLURM_JOB_ID}.txt"
echo "mission-assembly start $(date -u +%FT%TZ) job=$SLURM_JOB_ID attempt=$ATTEMPT commit=$(git -C "$PKG" rev-parse HEAD) config=$CONFIG release=$NAME"
"$PY/python" tools/assemble_mission_scene_v2.py --config "$CONFIG" --out "$ATTEMPT/outputs/$NAME" 2>&1 | tee "$ATTEMPT/logs/mission_scene_assembly_${SLURM_JOB_ID}.log"
# OI-16 evidence: the normal-map verdicts on the published target releases the configuration composes.
"$PY/python" tools/normal_map_audit.py --out "$ATTEMPT/outputs/normal_map_audit" $(for s in ${DT_NORMAL_AUDIT_STAGES:-$("$PY/python" -c 'import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print(" ".join(t["release"] + "/" + t["root"] for t in c["targets"].values()))' "$CONFIG")}; do printf -- "--stage %s " "$s"; done) 2>&1 | tee "$ATTEMPT/logs/normal_map_audit_${SLURM_JOB_ID}.log"
echo "mission-assembly PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ)"
