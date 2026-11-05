#!/usr/bin/env bash
# Restore the notebook to the state before a set of workstreams and re-apply them, so a module can be iterated on
# without stacking partial edits. The restore point is the newest backup whose tag is the requested id list or a
# leading part of it: adding w04 to an already-applied w02 w03 restores the pre-w02_w03 snapshot, which is the
# last state that contained none of the three. Usage: reapply.sh w02 w03 w04
set -euo pipefail
cd /data/groups/digital_twin/phase_1_week_1_2
ids=("$@")
backup=""
for ((n = ${#ids[@]}; n > 0; n--)); do
  tag="$(IFS=_; echo "${ids[*]:0:n}")"
  candidate="$(ls -t backup/phase1_weeks1_2.pre_${tag}_*.ipynb 2>/dev/null | head -1 || true)"
  if [[ -n "${candidate}" ]]; then backup="${candidate}"; break; fi
done
if [[ -z "${backup}" ]]; then
  echo "no backup exists for ${ids[*]} or any leading part of it; nothing to restore from" >&2
  exit 1
fi
echo "restoring from ${backup}"
cp "${backup}" phase1_weeks1_2.ipynb
/data/shared/env/miniforge3/envs/jwst-dt/bin/python assets/rework/apply_rework.py "$@"
