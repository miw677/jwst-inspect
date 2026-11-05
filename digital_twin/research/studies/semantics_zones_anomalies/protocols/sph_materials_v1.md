# SPH Materials Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The materials of the mirror crater runs (beryllium substrate, gold coating, silica overcoat, latex and iron projectiles) can be modelled from public shock, strength and thermal data alone, with every value tied to a document page or a fit over published points, and every substitution named.

## 2. Conditions

- **Shock data:** Hugoniot points come from the LASL Shock Hugoniot Data compendium, read from its text layer and from a fresh Tesseract OCR. A row is kept only when its own redundant columns agree (momentum jump condition or reported compression); a row whose shock speed is corrupted is rebuilt only when two independent columns agree.
- **Fits:** linear shock-particle velocity fits for the metals; continuous piecewise fits for silica, the polymer and iron, anchored at zero particle velocity to the bulk sound speed from LASL's sound velocities, silica's first break at its elastic limit; breaks chosen by a GPU grid search. LASL's printed fits are re-read from upscaled crops and shown.
- **Constants:** moduli from LASL sound speeds, checked against Steinberg and Corning. Grueneisen values from LLNL where published, thermodynamics for silica, the slope rule otherwise. Yield from Steinberg for Be, film hardness for gold, the elastic limit for silica.
- **Tables:** Mie-Grueneisen pressure and sound speed on a (density, energy) grid in the miluphcuda tabulated format.

## 3. Metrics

- **Fit agreement:** relative difference of our fit to LASL's printed fit.
- **Data agreement:** rms relative difference between the fitted and measured pressure at each measured particle velocity.
- **Table agreement:** rms relative difference between each table and its fitted Hugoniot, and between its ambient sound speed and the measured bulk sound speed. Pressure at the measured density is reported as a diagnostic only, since it magnifies shock-speed scatter wherever the Hugoniot is steep in density.
- **Moduli agreement:** relative difference of LASL-derived moduli to the independent values.

## 4. Acceptance

- Fits within 1 percent of LASL's printed fits and 5 percent rms of the measured pressures, tables within 1 percent of their fits and 5 percent of the measured bulk sound speed, moduli within 5 percent of the independent values, and every derived or substituted value listed as a gap. The owner reviews the materials with the first crater runs at checkpoint CP1.

## 5. Evidence

- Terminal attempts seal under `records/runs/semantics_zones_anomalies/<attempt_id>/`; the executed notebook, HTML and PDF form the proof set.
