# Digital Twin Weekly Notebooks

One notebook per plan week, each a self-contained executable record of that week's work. The script is the source of truth and the notebook is a build artifact.

## Contents

- [1. What Is Here](#1-what-is-here)
- [2. The Script Is The Source](#2-the-script-is-the-source)
- [3. Running A Week](#3-running-a-week)
- [4. Parameters And Bars](#4-parameters-and-bars)
- [5. What A Week Writes](#5-what-a-week-writes)
- [6. Reading A Result](#6-reading-a-result)
- [7. Adding A Week](#7-adding-a-week)

## 1. What Is Here

Three files exist per week and each has one job.

- **`week_NN.py`** is the source, written in the jupytext percent format. Every change lands here.
- **`week_NN.ipynb`** is generated from the script and then executed, so it carries the outputs a reader scrolls.
- **`week_NN.html`** is the export a reader opens without a kernel.

The two generated files are never edited by hand. A notebook that disagrees with its script is a defect, and `tests/test_notebook_executes.py` fails on it.

## 2. The Script Is The Source

Cell structure comes from exactly two markers at column zero, `# %%` for a code cell and `# %% [markdown]` for a markdown cell. The file opens with a markdown title cell so no preamble becomes a silent code cell.

Check the structure before building, and fix every warning rather than building over it.

```
jwst-nb check notebooks/week_NN.py
jwst-nb build notebooks/week_NN.py
```

Two gates score the source and both must be clean.

```
python tests/nbshape.py notebooks/week_NN.py
python -m ruff check notebooks/
python -m pytest tests/ -q
```

`nbshape.py` is the shape gate. It fails a cell that produces no output, a comment block longer than three lines, a working cell whose report density is too low for its code, a loop with no progress surface, a stage that transforms data and shows neither a figure nor a table without saying why, and any embedded program string, generated Python, in-notebook job submission or wall-clock duration measurement.

## 3. Running A Week

GPU access comes from the scheduler, never from a login session, and a week refuses to run in full mode without a physical device in its allocation. Submit the chain rather than a single week when the weeks depend on each other, because each week consumes the interface the previous week published.

```
sbatch run_weeks.sbatch                 # weeks 01 to 06 in order, one allocation
DT_WEEKS="03 04" sbatch run_weeks.sbatch
```

The chain stops at the first week that does not finish green, writes one ledger row per week to `runs/ledger.csv`, and rebuilds and re-executes a week's notebook only after that week is green. The submit script sizes its shard request from the `*_REQUIRED_MIB` knobs the selected weeks declare, so the request follows the configuration rather than a number typed into the script.

Test mode exercises the same code on reduced inputs and marks a stage that needs a device it does not hold as blocked rather than complete.

```
DT_RUN_MODE=test sbatch run_weeks.sbatch
```

## 4. Parameters And Bars

Every tunable resolves once, near the top, through the per-week registry reading `config/week_NN.yaml`, and the registry freezes after the parameter section so no later cell can introduce a knob. Any value can be overridden from the environment with a `DT_` prefix.

Ratified floors live in `plans/bar_policy.json` and are checked at parameter time against the knobs named in `config/bar_floor_map.yaml`. A knob may move a bar in the stricter direction. Moving one looser than its ratified floor fails the week before any work runs, whatever the environment says.

## 5. What A Week Writes

A week writes into one timestamped run directory under `runs/`, and publishes the artifacts other weeks and other teams consume into `interface/`. Test mode reads and publishes its own tree so a pre-check can never overwrite the live interface.

Inside a run directory:

- `reports/acceptance.json` carries the per-criterion verdict, the measured value and the artifact that holds it.
- `reports/run_summary.json` carries the run identity, the resolved configuration hash and the tracking record.
- `figures/` carries every figure beside a sidecar JSON of the numbers it shows. Prose cites the sidecar, never the image.
- `renders/`, `usd/`, `logs/` and `media/` carry the rest.

Tracking is mandatory and authenticates with the runner's own workstation login exported into the run environment. A week that cannot reach the tracking server records that plainly rather than pretending it logged.

## 6. Reading A Result

Read the verdict, then the artifact behind it, never the prose. The acceptance report names the evidence path for every criterion, and the acceptance matrix joins a whole chain into one table.

```
python src/programs/acceptance_matrix.py --job <chain-job> --compare-job <earlier-job>
```

A number in a document that does not resolve to an artifact in the run it cites is a defect in the document.

## 7. Adding A Week

Copy the newest week's script and its config as the starting shape, then keep the invariants: imports and parameters at the top, one coherent operation per code cell, a before line and a during line and an after line for every stage, a figure or a stated reason for every stage that changes data, and a closing cell that names the run, its artifacts and its elapsed time from live values.

Weeks 1 through 6 are closed and their files are read-only to the group. Extend the phase by adding a new week rather than editing a closed one.
