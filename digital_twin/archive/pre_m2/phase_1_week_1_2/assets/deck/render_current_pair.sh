#!/bin/bash
# Re-render the material-layer pair against the current run, so the findings document can show the delivered asset
# beside everything this phase authored from one camera. The August 6 pair behind the existing cover figure is left
# alone: this writes into its own work directory, stages, job files, logs and frames included.
#
#   ./assets/deck/render_current_pair.sh [run-id]
#
# It needs Slurm, because every render in this project goes through srun with the pinned container. When the
# controller is unreachable it says so and stops rather than starting an ungoverned launch.
set -uo pipefail
cd "$(dirname "$0")/../.."
P1="$(pwd)"
RUN_ID="${1:-20260812T162233Z_full_scientific}"
PY="${DT_P1_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
WORK="$P1/assets/deck/paired_render_${RUN_ID}"

for input in "runs/$RUN_ID/usd_files/model_a_textured.usdc" \
             "runs/$RUN_ID/usd_files/semantics_model_a.usda" \
             "runs/$RUN_ID/src/capture_suite.py" \
             "runs/$RUN_ID/outputs/capture/capture_jobs_lane0.json" \
             "runs/$RUN_ID/interface/kit_contract.json" \
             "runs/$RUN_ID/outputs/capture/class_view_primary_mirror_segment/frames_sidecar.json"; do
  [ -f "$input" ] || { echo "missing $input; run $RUN_ID cannot drive a paired render" >&2; exit 2; }
done
echo "inputs present for $RUN_ID"

if ! sinfo -h -o "%P" > /dev/null 2>&1; then
  echo "the Slurm controller is unreachable, so the render cannot be scheduled; nothing has been changed" >&2
  echo "rerun this script when 'sinfo' answers, then rebuild the figures and the PDF with the two commands below" >&2
  echo "  DECK_RUN_ID=$RUN_ID DECK_OUT_DIR=$P1/docs/assets/v2 $PY assets/deck/build_figures.py" >&2
  echo "  $PY assets/pdf/build_review_pdf.py docs/phase1_findings_v2.md docs/phase1_findings_v2.pdf" >&2
  exit 3
fi

mkdir -p "$WORK"
echo "rendering the pair for $RUN_ID into $WORK (the August 6 pair and the cover figure are untouched)"
DT_P1_PAIRED_RUN_ID="$RUN_ID" DT_P1_PAIRED_WORK="$WORK" "$PY" assets/deck/paired_render.py
code=$?
[ "$code" -eq 0 ] || { echo "paired render failed with exit $code" >&2; exit "$code"; }

echo "rebuilding the deck figures, which now pick up $WORK/out as the current pair"
DECK_RUN_ID="$RUN_ID" DECK_OUT_DIR="$P1/docs/assets/v2" DECK_CURRENT_PAIR_DIR="$WORK" \
  "$PY" assets/deck/build_figures.py
echo "embedding the pair in the findings document, under the cover figure it updates"
"$PY" - <<'EMBED'
from pathlib import Path
doc = Path("docs/phase1_findings_v2.md")
figure = Path("docs/assets/v2/current_pair_dark.png")
assert figure.exists(), f"{figure} was not built, so nothing is embedded"
text = doc.read_text()
if "current_pair_dark.png" in text:
    print("the document already embeds the pair; left as it is")
else:
    anchor = "![](assets/v2/material_pair.png)\n"
    assert text.count(anchor) == 1, "the cover figure is not where this expected to find it"
    text = text.replace(anchor, anchor + (
        "\nThe pair above is the reconstruction as it stood when the colour tier landed. Below it is the same "
        "comparison from the same camera against everything this phase has authored since: the recorded roughness "
        "and specular on every applied material, and the bump chains driving derived tangent normals.\n\n"
        "![](assets/v2/current_pair_dark.png)\n"))
    doc.write_text(text)
    print("embedded current_pair_dark.png under the cover figure")
EMBED

echo "rebuilding the findings PDF"
"$PY" assets/pdf/build_review_pdf.py docs/phase1_findings_v2.md docs/phase1_findings_v2.pdf
echo "done: docs/assets/v2/current_pair_dark.png and the PDF now carry the delivered-against-authored pair for $RUN_ID"
