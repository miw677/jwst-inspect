# Group 2 notebooks

Use one execution walkthrough plus milestone-specific evidence or diagnostic
walkthroughs. A milestone notebook is not automatically an accepted release.

## File structure

New notebooks should follow this layout — one "runs the whole thing" notebook,
one walkthrough per milestone, diagnostics and exploratory work kept separate
from the two active execution notebooks:
```
├── notebooks/
│ ├── pipeline_walkthrough.ipynb # the single "runs the whole thing" notebook
│ ├── <milestone>walkthrough.ipynb # e.g. g2_04_1_acceptance_walkthrough.ipynb
│ ├── diagnostics/
│ │ └── <milestone><topic>.ipynb # optional audits/diagnostics, not required for acceptance
│ └── archive/
│ ├── README.md
│ └── <retired_notebook>.ipynb # superseded notebooks; saved outputs preserved
```
Naming stays descriptive and milestone-scoped (`g2_04_1_acceptance_walkthrough.ipynb`,
not `walkthrough_v2.ipynb`) so existing evidence links keep working even after
a notebook is superseded and moved to `archive/`. A new milestone gets its own
`<milestone>_walkthrough.ipynb` rather than growing `pipeline_walkthrough.ipynb`
into a catch-all — that notebook stays scoped to preparing, submitting and
inspecting the shared pipeline run.


The schema-v2 integration check is [group1_generation_walkthrough.ipynb](group1_generation_walkthrough.ipynb). It uses canonical `src/generation`, reuses the existing material-to-class audit, and retains all gate results. The older executed walkthroughs remain historical evidence.

| Notebook | Purpose |
|---|---|
| [pipeline_walkthrough.ipynb](pipeline_walkthrough.ipynb) | Prepare, submit and inspect the copied Factory nominal pipeline. Contains the executed job 5595 smoke evidence. This is not yet a full dataset-release workflow. |
| [g2_04_1_acceptance_walkthrough.ipynb](g2_04_1_acceptance_walkthrough.ipynb) | Read-only proof of adapter rules, live component labels and saved masks using job 5595; no job submission. |
| [lighting_experiment_controller.ipynb](lighting_experiment_controller.ipynb) | Exploratory lighting experiments; separate diagnostic workflow, not required to rerun the A1 smoke. |
| [diagnostics/g2_04_1_material_review.ipynb](diagnostics/g2_04_1_material_review.ipynb) | Optional material-source audit. Its saved results retain their original scope. |
| [b1_pilot_evidence.ipynb](b1_pilot_evidence.ipynb) | Recompute the CPA B1 two-pilot repeatability evidence from the sealed records under `/data/groups/benchmark/records/b1_pilots/`: seal verification, provenance, resume history, validators, artifact-by-artifact comparison over 1,000 frames and a GPU pixel diff. Source `b1_pilot_evidence.py`, built with `jwst-nb build`, executed in a one-slice batch job via `../sbatch/b1_pilot_evidence_notebook.sbatch`. Executed proof set: [`../docs/notebooks/b1_pilot_evidence_full_c47e4a/`](../docs/notebooks/b1_pilot_evidence_full_c47e4a/). |
| [b3_split_lineage_evidence.py](b3_split_lineage_evidence.py) | G2-17 / CPA B3 evidence: sealed-pilot lineage inventory, GPU duplicate screening, pre-generation family binding, sharded annotator integration and consumer rejection receipts. Full-mode proof set from job 7846: [notebook, HTML, PDF and manifest](../docs/notebooks/b3_split_lineage_evidence_full_1cd9c5/). Raw receipts and source snapshots: /data/groups/benchmark/records/split_shards_7846_h8gbpkyn/; historical measurements retain their producing job IDs. |
| [b6_training_budget.py](b6_training_budget.py) | CPA B6 / G2-06, G2-22 on the 10k 1920x1080 run (job 8470, sealed frame-level split, D-chuang-010): operating-point ladder, preflight probe and verdict, complete-cycle profile, SIGTERM resume proof, D1 capacity worksheet and the three-seed reported curve with checkpoint re-scoring on test. Development results, not a B3-registered split. Built with `jwst-nb build`, run by `../sbatch/b6_training_budget.sbatch`; seeds by `../sbatch/b6_curve_seeds.sbatch`. Full-mode proof set from job 9327: [`../docs/notebooks/b6_training_budget_full_26df5e/`](../docs/notebooks/b6_training_budget_full_26df5e/); raw runs: /data/groups/benchmark/records/b6_training_budget_9327/. Guide: [`../docs/b6_training_budget.md`](../docs/b6_training_budget.md). |
| [d1_cross_version_eval.py](d1_cross_version_eval.py) | CPA D1 / G2-06.7, G2-06.8 cross-version evaluation: the three frozen MVP checkpoints (D-chuang-011) score identical test poses rendered by scene v1.1 (job 8470) and by Yi-wei's v2 10K; pose identity, content-floor and label-identity checks, paired per-seed/per-frame/per-class scores, slices and a worst-frame atlas. Finds the v1.1 primary-mirror label defect (D-cseo-003). Development evidence on the D-chuang-010 split; v2 is a working dataset. Built with `jwst-nb build`, run by `../sbatch/d1_cross_version_eval.sbatch`. Full-mode proof set from job 11567: [`../docs/notebooks/d1_cross_version_eval_full_f3b143/`](../docs/notebooks/d1_cross_version_eval_full_f3b143/); sealed evidence: /data/groups/benchmark/records/d1_cross_version_eval_11567/. Guide: [`../docs/d1_cross_version_eval.md`](../docs/d1_cross_version_eval.md). |
| [d1_shortcut_probes.py](d1_shortcut_probes.py) | CPA D1 / G2-06.4, G2-06.7 shortcut checks and shared-error analysis on the job-8470 test split: null predictor, per-pixel random-forest appearance probe (RGB, HSV, position), joint pass with the three frozen MVP seeds, shared-error mask and cross-tab, slices across seeds, worst frames per core class, confident false-positive regions, and the read-out of the shuffled-label run (job 11607). Finds substantial position and appearance shortcut signal in the baseline (D-cseo-004). Development evidence on the D-chuang-010 split. Built with `jwst-nb build`, run through `../sbatch/d1_cross_version_eval.sbatch` (same runner, notebook argument). Full-mode proof set from job 11618: [`../docs/notebooks/d1_shortcut_probes_full_842c87/`](../docs/notebooks/d1_shortcut_probes_full_842c87/); sealed evidence: /data/groups/benchmark/records/d1_shortcut_probes_11618/. Analysis: [`../docs/error_analysis.md`](../docs/error_analysis.md). |
| [fidelity_gap.ipynb](fidelity_gap.ipynb) | Chloe's perception analysis; unchanged by this cleanup. |

Both active execution notebooks use
`benchmark/src/generation/prepare_group1_shared_run.py` and snapshot the
`benchmark/src/` code with `benchmark/configs/`. The notebook-side duplicate
has been removed; the archived helper is historical only. The lighting
controller's updated routing still needs a fresh workstation lighting smoke;
job 5595 verifies the nominal pipeline, not this new notebook execution.

Older Factory and integration notebooks are retained in [archive/](archive/README.md).
Their saved outputs are preserved. Use the active walkthrough for new runs.
The descriptive milestone filenames remain stable so existing evidence links,
including the progress PDF's acceptance-notebook link, continue to work.

Published evidence and remaining acceptance tests: [A1 recovery index](../docs/recovery_ledger.md).

The [RGB capture experiment](diagnostics/rgb_capture_experiment.ipynb) submits controlled diagnostic GPU trials from a CPU notebook and retains unchanged quality verdicts. Edit its matching `.py` and regenerate with `jwst-nb build`; see [execution instructions](../docs/rgb_capture_experiment.md).
