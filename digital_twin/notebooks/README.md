# Digital Twin Notebooks

Study-owned notebook sources in the jupytext percent format. The script is the source of truth, and the run of record is the executed notebook built from it: a run counts only as its executed `.ipynb` with every output cell retained, exported to HTML and PDF from that notebook and never from the `.py`. This tree holds sources only; the proof sets live under `docs/notebooks/`.

## Contents

- [1. Layout](#1-layout)
- [2. Authoring](#2-authoring)
- [3. Running & Proof](#3-running--proof)
- [4. The Historical Weeks](#4-the-historical-weeks)

## 1. Layout

- **`experiments/<study_id>/`** one script per experiment, named by its experiment ID from `research/registry.yaml`.
- **`syntheses/<milestone_id>/`** cross-study synthesis notebooks when a milestone needs one.

## 2. Authoring

Author in your personal clone, allocate the attempt root first with `tools/allocate_attempt.py`, and keep every tunable in the experiment's config with a `DT_` override. Check and build with `jwst-nb check` and `jwst-nb build`; the shape gate `tests/nbshape.py` must report zero findings before a request.

## 3. Running & Proof

Submit through the experiment's `sbatch/` entrypoint. A green full-mode run ends with the notebook rebuilt from source and executed end to end in the same allocation, then HTML and PDF exported from that executed notebook into the attempt's export tree. After every acceptance target is met, `tools/collect_notebook_exports.py` moves the `ipynb + html + pdf` triplet with its sha256 manifest into `docs/notebooks/<set>/` as the snapshot in time of that run, with home and scratch folder names replaced by `${HOME}` and `${DT_PRIVATE_SCRATCH}` and the PDF exported again from that tokenized notebook, because the set is published and the gates refuse a private folder name. A script log or a lone HTML is not proof; `tests/test_notebook_exports_complete.py` fails a set that is missing any member or carries unexecuted cells.

## 4. The Historical Weeks

The weeks 1 to 6 notebook sources are frozen under `archive/m2_weeks_01_06/notebooks/` and their executed notebooks live in the milestone execution record. Extend the research by adding a study experiment here, never by editing a closed week.
