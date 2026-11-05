# Image Suitability Examples & Agreement

We document the owner's revised decisions for selected frames in the retained B1 pilots, alongside a dataset inventory, delivered RGB, ceiling overlays, semantic masks and fresh component measurements. The examples are owner-selected illustrations, not a statistical acceptance set. We preserve the difference between retaining a difficult case and accepting a nominal V1 capture.

## Contents

- [Source](#source)
- [Execution](#execution)
- [Agreement](#agreement)

## Source

The percent-format Python source builds the notebook named `image_suitability_agreement.ipynb`. `agreement.json` records the owner-selected frame IDs and latest decisions. `requirements.txt` uses the existing pinned validation environment. The default dataset is `/data/groups/benchmark/records/b1_pilots`; it is read-only input.

## Execution

Run `jwst-nb check` and `jwst-nb build` on the percent-format source. Execute `execute.py` from the personal checkout inside a Slurm GPU allocation, following the workstation guide's section 6.1. Set `SUITABILITY_SOURCE` to this folder and `SUITABILITY_OUTPUT` to a unique attempt directory under private scratch or the allowed Benchmark team run folder. The default `SUITABILITY_RUN_MODE=full` includes every configured example in every retained pilot and both delivered rendering modes. Optional `test` mode uses the same selected inputs and carries its distinct identity; it is not an acceptance run.

`SUITABILITY_DATASET` overrides the input root. `SUITABILITY_SEED`, `SUITABILITY_EXPECTED_GPUS`, `SUITABILITY_SAMPLE_S`, `SUITABILITY_DPI`, `SUITABILITY_FIG_W`, `SUITABILITY_FIG_H`, `SUITABILITY_CEILING`, `SUITABILITY_NEAR_WHITE`, `SUITABILITY_CROP_MARGIN` and `SUITABILITY_MODES` have inline defaults in the source. Native input resolution is preserved for measurements. Figure size controls presentation only. Reuse a measurement checkpoint only when input hashes, source, decisions, packages and measurement settings match. Outputs include an executed notebook, HTML, CSV measurements, agreement data, figure sidecars and telemetry. Set `MPLBACKEND=module://matplotlib_inline.backend_inline` before execution to retain figures in the proof notebook. Request PDF export through the shared converter by default. For PR 84, D-csiu-015 records the owner's explicit approval of Chloe's Chrome method: export the executed notebook to HTML, then print that HTML with installed headless Chrome and standard landscape print settings.

## Agreement

We reject the failing V1 examples now under the existing pre-v6 acceptance criteria. Any applicable required test failure rejects the image; missing or unrun required evidence does not count as a pass. Retaining a difficult example is evidence retention only. Inspector-lighting corrections belong to the V2 handoff and are not a prerequisite for documenting V1 rejection. Counterpart review remains pending. Lighting activation is not itself proof of improved image suitability; matched recapture and task-specific verification must establish the result. No global threshold or release authorization changes through this example document.

The proof snapshot is in `../../docs/notebooks/image_suitability_agreement_002/`. Its PDF is exported from the executed notebook's HTML with headless Chrome, per AGENTS.md section 43; no replay notebook is involved.

The snake_case source was re-executed in the [new review snapshot](../../docs/notebooks/image_suitability_agreement_004/README.md). Its notebook, HTML and PDF are complete and included in the [sealed evidence record](../../docs/g2_03_retention_handoff.md). Earlier snapshots stay unchanged.
