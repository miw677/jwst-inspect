#!/bin/bash
#SBATCH -J dt-g1-28-checks
#SBATCH -p cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH -o /data/scratch2/%u/logs/dt_g1_28_checks_%j.log

# G1-28 listing and licence rows of the provenance check on the current published releases: through the named-checks
# entry GATE-09 calls, through the provenance check alone, again with the release-clearance knob that refuses pending
# licences, and on a copy of the JWST release with one defect of each refused kind injected. cpu partition: every step
# reads CSV, JSON and YAML, walks a package tree, copies one package and reads USD layer metadata; nothing renders or
# computes on images, meshes or tensors. Submit from the personal clone's digital_twin package after allocating:
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment listing_licence_checks_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_g1_28_listing_licence_checks.sbatch
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin/python
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
A="${DT_G128_ASSETS:-/data/shared/assets/digital_twin}"
JWST="${DT_G128_JWST_RELEASE:-$A/jwst_inspect_scene/versions/v4}"
ROMAN="${DT_G128_ROMAN_RELEASE:-$A/roman_inspect_scene/versions/v5}"
FG="${DT_G128_FRAME_GRAPH:-$A/frame_reference/versions/v1/interface/frame_graph.json}"
ANOMALY="${DT_G128_JWST_ANOMALY_SCENES:-$A/jwst_anomaly_scenes/versions/v3}"

test -f "$ATTEMPT/attempt.json" || { echo "g1-28 checks refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
cd "$PKG"; export PYTHONPATH="$PKG/src"
OUT="$ATTEMPT/outputs/reports"; LOGS="$ATTEMPT/logs"; mkdir -p "$OUT" "$LOGS" "$ATTEMPT/outputs/work"
scontrol show job "${SLURM_JOB_ID:-0}" > "$OUT/allocation_${SLURM_JOB_ID:-none}.txt" 2>&1
echo "g1-28 checks start $(date -u +%FT%TZ) job=${SLURM_JOB_ID:-none} commit=$(git rev-parse HEAD) dirty=$(git status --short | wc -l) package=$PKG attempt=$ATTEMPT jwst=$JWST roman=$ROMAN anomaly=$ANOMALY frame_graph=$FG"
step() { local name=$1; shift; "$@" > "$LOGS/$name.log" 2>&1; local code=$?; echo "$name exit=$code $(date -u +%FT%TZ)"; echo "$name,$code" >> "$OUT/exit_codes.csv"; }
echo "step,exit" > "$OUT/exit_codes.csv"
step named_jwst $PY -m programs.named_checks --target jwst --package "$JWST" --root "$PKG" --frame-graph "$FG" --anomaly-scenes "$ANOMALY" --published-as "$JWST" --out "$OUT/named_jwst.json"
step named_roman $PY -m programs.named_checks --target roman --package "$ROMAN" --root "$PKG" --frame-graph "$FG" --published-as "$ROMAN" --out "$OUT/named_roman.json"
step provenance_jwst $PY -m programs.provenance_check --package "$JWST" --provenance config/targets/jwst/release_provenance.yaml --out "$OUT/provenance_jwst.json"
step provenance_roman $PY -m programs.provenance_check --package "$ROMAN" --provenance config/targets/roman/release_provenance.yaml --out "$OUT/provenance_roman.json"
step clearance_jwst env DT_GATE_ALLOW_PENDING_LICENCE=0 $PY -m programs.provenance_check --package "$JWST" --provenance config/targets/jwst/release_provenance.yaml --out "$OUT/clearance_jwst.json"
step clearance_roman env DT_GATE_ALLOW_PENDING_LICENCE=0 $PY -m programs.provenance_check --package "$ROMAN" --provenance config/targets/roman/release_provenance.yaml --out "$OUT/clearance_roman.json"
step controls_jwst $PY tools/g1_28_listing_controls.py --package "$JWST" --provenance config/targets/jwst/release_provenance.yaml --work "$ATTEMPT/outputs/work" --out "$OUT/controls_jwst.json"
rmdir "$ATTEMPT/outputs/work" 2>/dev/null
echo "g1-28 checks done $(date -u +%FT%TZ)"
