# G2-04.1: choose the workflow

Use workstation **jwst-dt**. Preserve local notebook changes before pulling.

| Purpose | Entry point |
|---|---|
| Present completed evidence to the team | [acceptance walkthrough](g2_04_1_acceptance_walkthrough.ipynb): rechecks job 5595 adapter rules and ingestion snapshots, then displays class table and saved masks; no job submission |
| Run a fresh live ingestion check | [ingestion procedure](../docs/semantic_integration.md#ingestion-verification): prepare a new shared bundle with `--ingestion-only`, then submit the printed command |
| Generate a new nominal sample | [pipeline walkthrough](pipeline_walkthrough.ipynb): prepare with a fresh attempt name, submit once, then inspect reports and views |
| Inspect source material assignments | [material review](diagnostics/g2_04_1_material_review.ipynb): optional diagnostic, not the live-ingestion gate |
| Read historical executed evidence | [three-frame notebook](archive/g2_04_1/g2_04_1_simple_workstation.ipynb): preserved outputs/private attempt paths; do not use its preparation cells for new runs |

New-layout bundles use `benchmark/sbatch/group1_review.sbatch`, copied as `run_shared.sbatch`. Earlier evidence used the original Factory launcher. The existing general `scripts/slurm_generate_dataset.sh` is unchanged from main and is not used by this workflow.

Current results and limits: [integration report](../docs/semantic_integration.md). Team-facing artifact: [progress PDF](../docs/G2-04_1_Semantic_Adapter_Progress_Update.pdf). All new run inputs/outputs use shared `/data` locations. A saved-evidence walkthrough is not a fresh Isaac execution.

New-layout execution evidence: [source-relocation smoke](../docs/evidence/a1_layout_smoke_5595.md).
Notebook roles and archives: [index](README.md).

G2-15 inventory, source decision and open tests: [recovery index](../docs/recovery_ledger.md).
