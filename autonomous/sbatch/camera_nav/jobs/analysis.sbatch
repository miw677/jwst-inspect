#!/bin/bash
#SBATCH --job-name=cnav-analysis
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# R2P study statistics (L3 missions) and the L1/L2 tables: analysis.sbatch [study_dir] [out_dir]. Defaults: the archived
# study (CNAV_STUDY) into $CNAV_WORK/analysis. Host python3 with numpy; no GPU. When the study folder carries its own
# analysis/ (the archive does), each output is compared with it byte for byte.
source "$CNAV_HERE/env.sh"
D="${1:-$CNAV_STUDY}"; O="${2:-$CNAV_WORK/analysis}"; T="$CNAV_CODE/tools"; mkdir -p "$O"
python3 "$T/study_stats.py" "$D/runs" --out "$O/stats.json" > "$O/stats.txt" || exit 1
python3 "$T/l1_l2_tables.py" --eval "$D/l1/eval" --pt2048 "$D/l1/pt2048-src" --l1r "$D/l1r" --l2 "$D/l2" --out "$O/tables.json" > "$O/tables.txt" || exit 1
for f in stats.json stats.txt tables.json tables.txt; do
  [ -e "$D/analysis/$f" ] || continue
  if cmp -s "$O/$f" "$D/analysis/$f"; then echo "$f: identical to the archived analysis"; else echo "$f: DIFFERS from the archived analysis"; fi
done
echo "outputs in $O"
