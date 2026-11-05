# Historical notebooks — preserved evidence

These notebooks and paired Python exports were moved without changing their
contents or saved outputs. They are historical records, not supported current
entry points. Relative paths and machine-specific defaults inside them describe
their original locations; do not use Run All to start a new experiment.

| Files | Reason for archive | Current entry point |
|---|---|---|
| [Factory walkthrough](legacy/factory_pipeline_walkthrough.ipynb) and [Python companion](legacy/factory_pipeline_walkthrough.py) | Earlier finished-run/stub-scene inspection | [Pipeline walkthrough](../pipeline_walkthrough.ipynb) |
| [Initial Group 1 walkthrough](legacy/factory_group1_integration_walkthrough.ipynb) and [Python companion](legacy/factory_group1_integration_walkthrough.py) | Early adapter integration investigation | [G2-04.1 acceptance](../g2_04_1_acceptance_walkthrough.ipynb) |
| [Workstation attempts](g2_04_1/g2_04_1_simple_workstation.ipynb) | Earlier executed attempts and private paths | [Pipeline walkthrough](../pipeline_walkthrough.ipynb) |
| [Shared sample review](g2_04_1/g2_04_1_shared_review.ipynb) | Earlier sample-specific review/export procedure | [Pipeline walkthrough](../pipeline_walkthrough.ipynb) and [G2-04.1 acceptance](../g2_04_1_acceptance_walkthrough.ipynb) |
| [Earlier acceptance presentation](g2_04_1/g2_04_1_acceptance_walkthrough.ipynb) | Preserved executed presentation of job 4943 and the separate ingestion run | [Semantic adapter evidence](../g2_04_1_acceptance_walkthrough.ipynb), now targeting job 5595 |

Archive placement does not invalidate the recorded historical evidence and does
not claim that every diagnostic function has been incorporated into the active notebook.

The [old preparation helper](legacy/prepare_group1_shared_run.py) is retained for
source history only. Active execution notebooks use
`benchmark/src/generation/prepare_group1_shared_run.py`.

[Executed pipeline smoke, job 5595](pipeline_smoke/pipeline_walkthrough_job5595.ipynb)
preserves the original successful run before the purpose/run output-routing change.
