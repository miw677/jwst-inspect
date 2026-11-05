#!/bin/bash
#SBATCH -J p1-full-run
#SBATCH -p batch
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH -o /data/scratch/%u/logs/p1_full_%j.log

# Thin wrapper around the same steps a member runs interactively: execute the notebook (single-GPU
# member-reproducible profile by default), then run the packaging script, which exports HTML and both
# thin-margin PDFs, builds the final manifest, SHA256SUMS, and bundle, verifies by re-extraction, writes
# the reviewer's slim bundle beside it, and closes the MLflow parent. The dual profile requires an explicit resubmission with
# --gres=gpu:admin:1,shard:user:8 plus DT_P1_GPU_PROFILE=dual and a recorded DT_P1_DUAL_GPU_GRANT.
# Sized so one inner render step (8 cpu, 64G) fits beside the kernel. Six hours rather than four: the sample-count
# study now carries a denoiser-off arm, a 256-sample rung and a multi-launch reference, and the level-of-detail
# noise-floor pilot renders two arms three times each. The previous full run finished its notebook in about 3h20m,
# which left no room for those.
#
# The GPU request is four of the thirty-two slices of the shared team card, never a whole card. Per
# gres.conf the user-typed shards are /dev/nvidia0, which is the Max-Q at PCI F1:00.0, CUDA index 1;
# the administrative card (Workstation Edition, CUDA index 0) is left alone, so this run cannot
# displace whoever holds it. Inner steps take no GRES of their own; they overlap this allocation.
#
# What a slice is worth is a site knob, not a property of this script: on 2026-08-10T18:50Z the same
# card was republished from 16 slices to 32, and every slice count written down here went from meaning
# 5,861 MiB apiece to meaning 2,930 without being edited. So the amount is exported below as
# DT_P1_RUN_GPU_MEM_MIB and the directive is checked against it at startup rather than trusted.
#
# Four slices is 11.4 GiB against a job-scoped measured peak of 7.55 GiB: the cold launch of
# scene_check_model_a in run 20260809T191423Z, the largest single consumer this run has. The 27.1 GiB
# this used to be sized from was a device reading that included the desktop session and every
# co-tenant, which is the conflation the per-phase accounting split into job, device and co-tenant
# columns. Four is also the site per-job ceiling, so this run needs no grant and no elevated qos and
# any member can reproduce it unchanged, which a run that holds half the shared card cannot be.
#
# If the job-scoped peak does exceed this, the run says so at the per-phase accounting near the end
# rather than failing a render: slices are scheduling-only here, with no MPS and no MIG, so nothing
# enforces the budget on the hardware. Everything upstream is checkpointed, so the answer is to resume
# with a larger DT_P1_RUN_GPU_MEM_MIB and a matching directive, not to rerun the science.
set -euo pipefail

# Slurm writes CUDA_VISIBLE_DEVICES=0 for a shard allocation, and that zero is the CUDA ordinal of the
# administrative card, not of the shared one the shards belong to. The two cards give this workstation two
# conflicting enumerations (NVML minor 0 and CUDA ordinal 1 are both the Max-Q), and the previous full run
# recorded the consequence in its own banner: "gres/shard:user=8 visible 0", after which every kernel-side
# measurement landed on the card the job was meant to leave alone. A UUID means the same card to Slurm, CUDA,
# NVML, Warp and DCGM, so that is what is exported here. The notebook reads this same variable in section 3.1
# before any CUDA context exists and freezes it as the RUN_GPU_UUID knob, which asserts the two agree.
export DT_P1_RUN_GPU_UUID="${DT_P1_RUN_GPU_UUID:-GPU-0663d34b-8e26-1cbf-1839-95829593d38c}"
export CUDA_VISIBLE_DEVICES="$DT_P1_RUN_GPU_UUID"
PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
P1="${DT_P1_P1_ROOT:-/data/groups/digital_twin/phase_1_week_1_2}"
export DT_P1_P1_ROOT="$P1"

# Resume re-enters an existing run directory: the notebook derives RUN_ID from RESUME_RUN_ID, so this
# script must not hand it a fresh identity, and the mode must be the one the checkpoints were written
# under (step checkpoints bind to the frozen config hash, which carries the mode). Both come from the
# resumed run id itself, whose second field is the mode, rather than from whatever the caller exported.
export DT_P1_RESUME_RUN_ID="${DT_P1_RESUME_RUN_ID:-}"
if [ -n "$DT_P1_RESUME_RUN_ID" ]; then
  [ -d "$P1/runs/$DT_P1_RESUME_RUN_ID" ] || { echo "resume requested for $DT_P1_RESUME_RUN_ID but $P1/runs/$DT_P1_RESUME_RUN_ID does not exist" >&2; exit 2; }
  export DT_P1_RUN_ID="$DT_P1_RESUME_RUN_ID"
  export DT_P1_RUN_MODE="${DT_P1_RESUME_RUN_ID#*_}"
  echo "resuming run $DT_P1_RUN_ID in ${DT_P1_RUN_MODE} mode: $(ls "$P1/runs/$DT_P1_RUN_ID/checkpoints" 2>/dev/null | grep -c '^step_.*\.json$') committed step checkpoint(s) to skip"
else
  export DT_P1_RUN_MODE="${DT_P1_RUN_MODE:-full_scientific}"
  export DT_P1_RUN_ID="${DT_P1_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${DT_P1_RUN_MODE}}"
fi

# The notebook decides which scientific run an execution is, by comparing its frozen configuration against the
# runs already on disk, and continues the one that matches. A submission cannot leave that decision open, because
# it needs the run id before the notebook starts: the banner below, the log file this writes into, and the terminal
# accounting job launched beside it all name the run, and the gate refuses a bundle whose accounting record
# describes a different one. Naming the id above settles it, and the notebook honours a named id.
#
# So a submission is a new run unless it names the one it continues. Continuing in batch is DT_P1_RESUME_RUN_ID,
# which names the run and keeps every record above pointing at it. Asking for discovery here instead would have
# the notebook choose an id this script has already printed something else for.
export DT_P1_RUN_CONTINUE="${DT_P1_RUN_CONTINUE:-new}"
if [ -n "$DT_P1_RESUME_RUN_ID" ]; then
  export DT_P1_RUN_CONTINUE="$DT_P1_RESUME_RUN_ID"
elif [ "$DT_P1_RUN_CONTINUE" != "new" ]; then
  echo "DT_P1_RUN_CONTINUE=$DT_P1_RUN_CONTINUE asks this submission to find the run it continues, and a submission has to know that before the notebook starts: this script's banner, its log file and its terminal accounting job all name the run, and the release gate refuses a bundle whose accounting names a different one. Name the run instead with DT_P1_RESUME_RUN_ID=<run id>, or leave this at new. Interactive execution is where discovery belongs, and there it is the default." >&2
  exit 2
fi

# A variable this script does not read is a five-hour run of the wrong thing. `DT_P1_PROFILE=test` was exported
# at submission twice in the belief that it selected the reduced-cost traversal; nothing reads that name, the
# mode fell through to its default, and both jobs were full runs that nobody had asked for. So the mode is
# checked against the modes that exist, and any other DT_P1_ variable in the environment is refused by name
# rather than ignored. Add a name here when the script learns to read it.
case "$DT_P1_RUN_MODE" in
  test|full|full_scientific|extended_visuals) ;;
  *) echo "DT_P1_RUN_MODE=$DT_P1_RUN_MODE is not a run mode; it is one of test, full_scientific (alias full) or extended_visuals" >&2; exit 2 ;;
esac
DT_P1_HONOURED="DT_P1_ACCOUNTING_JOB DT_P1_DUAL_GPU_GRANT DT_P1_GPU_PROFILE DT_P1_HONOURED DT_P1_P1_ROOT
  DT_P1_RESUME_RUN_ID DT_P1_RUN_CONTINUE DT_P1_RUN_GPU_MEM_MIB DT_P1_RUN_GPU_UUID DT_P1_RUN_ID DT_P1_RUN_MODE
  DT_P1_SHARD_CEILING_GRANT DT_P1_SHARD_ENV DT_P1_SLURM_STEP_PARTITION"
for name in $(compgen -v | grep '^DT_P1_'); do
  case " $(echo $DT_P1_HONOURED) " in
    *" $name "*) ;;
    *) echo "$name is set but this script reads no such variable, so it would have no effect on the run it is being asked to configure. The variables it reads are: $(echo $DT_P1_HONOURED)" >&2; exit 2 ;;
  esac
done

# Allocation knobs the notebook freezes into its config, set here so every submission agrees on them.
# The amount is stated; the slice count is derived from it by the notebook against the site's current
# per-slice budget, and STANDALONE_GRES follows from that count, so a step that requests its own
# resources asks for the same memory this job holds however the card is sliced on the day.
export DT_P1_RUN_GPU_MEM_MIB="${DT_P1_RUN_GPU_MEM_MIB:-11720}"
export DT_P1_SHARD_CEILING_GRANT="${DT_P1_SHARD_CEILING_GRANT:-}"
export DT_P1_SLURM_STEP_PARTITION="${DT_P1_SLURM_STEP_PARTITION:-batch}"

# The directive at the top of this file is a literal and the site's slice size is not, so they are
# compared here rather than assumed to agree. This is the check that tonight's re-slicing would have
# needed: the directive kept saying eight and what eight bought halved underneath it.
SHARD_ENV="${DT_P1_SHARD_ENV:-/data/shared/project/gpu-shard.env}"
if [ -r "$SHARD_ENV" ]; then
  SLICE_MIB=$(sed -n 's/^GPU_SHARD_BUDGET_MIB=//p' "$SHARD_ENV")
  WANT_SLICES=$(( (DT_P1_RUN_GPU_MEM_MIB + SLICE_MIB - 1) / SLICE_MIB ))
  HAVE_SLICES=$(sed -n 's/.*--gres=shard:user:\([0-9]*\).*/\1/p' "$0" | head -1)
  if [ "$WANT_SLICES" != "$HAVE_SLICES" ]; then
    echo "this script asks the scheduler for ${HAVE_SLICES} slice(s) and the notebook will derive ${WANT_SLICES} from" >&2
    echo "DT_P1_RUN_GPU_MEM_MIB=${DT_P1_RUN_GPU_MEM_MIB} against the site's current ${SLICE_MIB} MiB slice. The two came" >&2
    echo "apart because a slice is a fraction of a card and its size is a site knob: edit the --gres directive to" >&2
    echo "shard:user:${WANT_SLICES}, or state a different amount. Holding fewer slices than the run is configured for" >&2
    echo "is not a smaller measurement of the same thing, it is a render that cannot allocate its textures." >&2
    exit 2
  fi
fi
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$HOME/.cache/numba}"
mkdir -p "$NUMBA_CACHE_DIR" "/data/scratch/$USER/logs"

# MLflow credentials come from the environment only: members export their own login before sbatch;
# the operator may point MLFLOW_CRED_FILE at a private env file (never stored inside this folder).
if [ -z "${MLFLOW_TRACKING_USERNAME:-}" ] && [ -r "${MLFLOW_CRED_FILE:-/etc/jwst/mlflow-admin.env}" ]; then
  set -a; . "${MLFLOW_CRED_FILE:-/etc/jwst/mlflow-admin.env}"; set +a
fi

cd "$P1"

# Terminal accounting for this job, submitted now and run after this job has exited. Nothing inside this script
# can record its own exit code, its own peak RSS, or the fact that the time limit or the out-of-memory handler
# ended it, and those are exactly the outcomes a reviewer needs the record for: every sacct call made from inside
# the allocation reads RUNNING. The dependent job below waits for the accounting database to report a terminal
# state and writes bundles/phase1_<run>.slurm_accounting.json, which promote.sh reads before releasing anything.
# afterany, not afterok, because a failed parent is the case worth recording. A site without a scheduler (an
# interactive member run) has no parent job and no dependent job; the notebook records that plainly.
export DT_P1_ACCOUNTING_JOB=""
if [ -n "${SLURM_JOB_ID:-}" ] && command -v sbatch >/dev/null 2>&1; then
  DT_P1_ACCOUNTING_JOB=$(sbatch --parsable \
    --dependency="afterany:${SLURM_JOB_ID}" --kill-on-invalid-dep=yes \
    -J "p1-acct-${SLURM_JOB_ID}" -p "${SLURM_JOB_PARTITION:-batch}" --cpus-per-task=1 --mem=2G --time=00:30:00 \
    -o "/data/scratch/$USER/logs/p1_acct_%j.log" \
    --wrap "$PY/python '$P1/assets/slurm_terminal_accounting.py' --job-id ${SLURM_JOB_ID} --run-id '${DT_P1_RUN_ID}' --p1-root '$P1'") || DT_P1_ACCOUNTING_JOB=""
  export DT_P1_ACCOUNTING_JOB
  echo "terminal accounting job ${DT_P1_ACCOUNTING_JOB:-submission failed} queued behind ${SLURM_JOB_ID}; it writes bundles/phase1_${DT_P1_RUN_ID}.slurm_accounting.json after this job leaves the queue"
fi

# Slurm leaves SLURM_JOB_GRES empty for a shard request, so the banner asks the controller what this job actually
# holds. A start line that reads "gres unset" on an allocation that holds eight slices is the kind of provenance a
# reviewer has to go behind, and going behind it means reading sacct for a job that has already left the queue.
ALLOC_TRES="unknown"
if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
  ALLOC_TRES=$(scontrol show job "${SLURM_JOB_ID}" -o 2>/dev/null | tr ' ' '\n' | sed -n 's/^AllocTRES=//p') || ALLOC_TRES="unknown"
fi
echo "p1 run start $(date -u +%FT%TZ) job ${SLURM_JOB_ID} run ${DT_P1_RUN_ID} mode ${DT_P1_RUN_MODE} ${DT_P1_RESUME_RUN_ID:+(resumed) }profile ${DT_P1_GPU_PROFILE:-single} alloc ${ALLOC_TRES:-unknown} visible ${CUDA_VISIBLE_DEVICES:-unset} user ${USER} accounting job ${DT_P1_ACCOUNTING_JOB:-none}"
"$PY/python" - <<'EOF'
import nbformat
nb = nbformat.read("phase1_weeks1_2.ipynb", as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
nbformat.write(nb, "phase1_weeks1_2.ipynb")
print("outputs cleared before execution")
EOF
echo "executing notebook in ${DT_P1_RUN_MODE} mode with the shared jwst-dt kernel into runs/${DT_P1_RUN_ID}"
"$PY/jupyter" nbconvert --to notebook --execute --inplace phase1_weeks1_2.ipynb --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=jwst-dt
echo "execution finished $(date -u +%FT%TZ); packaging in the required order (exports, manifest, SHA256SUMS, bundle, extract-verify, MLflow close)"
"$PY/python" "runs/${DT_P1_RUN_ID}/src/package_run.py" --run-id "${DT_P1_RUN_ID}"
echo "p1 run done $(date -u +%FT%TZ); terminal accounting lands in bundles/phase1_${DT_P1_RUN_ID}.slurm_accounting.json from job ${DT_P1_ACCOUNTING_JOB:-none} once this job leaves the queue; promotion: runs/${DT_P1_RUN_ID}/promote.sh after review"
