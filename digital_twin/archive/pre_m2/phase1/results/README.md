# Phase 1 Results (curated run evidence)

Each subfolder is a curated snapshot of one verified notebook run of
`../phase1_weeks1_2.ipynb`, copied from the workstation run tree
(`/data/groups/digital_twin/phase_1_week_1_2/runs/<RUN_ID>/outputs/`).
It exists so other teams can review the Phase 1 deliverables and decide
whether they can replace their stubs, without running anything.

## What is included per run

- `reports/` - every machine-readable report: `release_gate.json` (the only
  promotion input), `acceptance_week1_2.csv`, `execution_report.md`,
  validator outputs (scene + release and negative controls), the artifact
  registry (path, bytes, sha256, producer, parameter hash for every written
  file), scale analysis, latency and render sweeps, and the Nsight Systems
  capture with its stats summaries.
- `figures/` - all notebook figures with their provenance sidecars.
- `renders/` - path-traced baseline frames: display PNG plus linear EXR and
  a JSON sidecar per launch. The raw `*.linear.npy` pixel dumps are pruned
  here (regenerable instrument data; they remain in the workstation run tree
  and in the artifact registry).
- `audit/`, `ephemeris/` - self-containment and asset-validator audits, and
  the ephemeris parquet manifest.
- `exports/` - the executed notebook with outputs under the live narration
  layer (every cell shows a start banner, streamed child-process output,
  heartbeat liveness lines, and a finish line with elapsed wall time), its
  fully offline HTML render (`phase1_weeks1_2.html`, images embedded, zero
  network references, viewable in any browser), and the review PDF
  (`phase1_review_report.pdf`, the findings-first summary rendered from this
  run's `reports/review_report.md`). GitLab renders the notebook; start with
  it or the HTML for review.

Excluded on purpose: raw capture arrays (`capture/`), `verify_conversion/`
scratch, and run logs. No bundle or `final_manifest.csv` ships for this run
because packaging belongs to the sbatch path and this was an interactive
session; the HTML and PDF exports were generated post-run from the executed
notebook and `review_report.md` through the packaging-standard steps
(nbconvert with embedded images plus the CDN scrub, pandoc plus WeasyPrint
with the project dark stylesheet). Per-file hashes live in
`reports/artifact_registry.csv`.

## Run status - read this before consuming

`20260803T211030Z_full_scientific` is the owner's **full scientific** run,
completed end to end (54/54 steps). Its `release_gate.json` is honest:
`plan_baseline`, `configuration_policy`, `scale_validation`, and
`hierarchy_instance_counts` hold; `g1_01_conversion` fails on the delivered
stage's known unresolved reference, `scene_release_gate` and `image_quality`
fail on week 3-6 scope (release-profile checks, material-plate gates),
`frame_mapping` is pending, and the packaging states read
`not_evaluated_in_notebook` for this session. Acceptance records the same
two release-tier fails (W2-A, W2-G) plus pending member rows. Treat the
interface drafts (`../../interface/*_v1_draft.*`) as review candidates, not
ratified contracts.

To refresh this folder from a newer run, copy the same subset from
`/data/groups/digital_twin/phase_1_week_1_2/runs/<RUN_ID>/outputs/` and check
`release_gate.json` states before relying on any artifact.
