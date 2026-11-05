# Thermal Optics Finding

The sunshield's layered thermal structure, the thermal-distortion pointing coupling and the telescope's diffraction scale set what a thermal or optical signal can mean in the twin. This finding records what the sealed run establishes and, as important, how far its bands are from the documented operating temperatures. Every number is read from the record named beside it.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. Acceptance](#3-acceptance)
- [4. What The Bands Do Not Establish](#4-what-the-bands-do-not-establish)
- [5. Status](#5-status)
- [6. Evidence](#6-evidence)

## 1. Answer

- **The five-layer radiative network closes and orders correctly.** Absorbed solar flux of 476.35 W/m2 balances radiation exactly (closure 0.0), and the layer temperatures fall monotonically from 367.1 K on the sun side to 72.8 K on the cold side (`reports/thermal_network.json`).
- **Its cold side is not the documented cold side.** 72.8 K sits inside the run's permissive 20 to 80 K band but 32.6 K above the 40.15 K cold-side target the G1-26 lumped model is calibrated to; the hot side is 8.9 K above the 358.15 K target. The stack is a layer-ordering reference, not a source for cold-side telemetry.
- **The optics behave as the libraries predict.** The STPSF NIRCam F200W PSF has a 0.0653 arcsec FWHM against the 0.0641 arcsec diffraction expectation at unit-normalized flux 0.9811; Gaussian jitter broadens it in quadrature to 0.0957 arcsec against 0.0962; a GalSim Roman H158 stamp's measured variance matches its Poisson plus read-noise prediction to 0.24 percent.

## 2. What Was Run

- **Protocol:** `research/studies/materials_radiometry/protocols/thermal_optics_v1.md`; experiment record `research/studies/materials_radiometry/experiments/thermal_optics_v1.yaml`; knobs `config/experiments/thermal_optics_v1.yaml`; notebook `notebooks/experiments/materials_radiometry/thermal_optics_v1.py`.
- **Run of record:** attempt `thermal_optics_v1__20260913T014202Z__apmc5__d086db`, run `20260913T014357Z_thermal_optics_v1_full`, Slurm job 4830, commit 638db1ea, clean; proof set `docs/notebooks/thermal_optics_v1_full_d086db`.

## 3. Acceptance

5 of 5 criteria pass (`reports/acceptance.json`):

- **TO-01 shield stack:** hot side 367.1 K in the 300 to 400 K band, cold side 72.8 K in the 20 to 80 K band, closure 0.00e+00.
- **TO-02 pointing coupling:** linearity 0.00e+00 against 1e-06; 1.2515 mas shift per kelvin.
- **TO-03 diffraction scale:** FWHM 0.0653 arcsec against 0.0641 arcsec inside a 25 percent band; flux 0.9811.
- **TO-04 jitter:** 0.0957 arcsec against 0.0962 arcsec inside 15 percent.
- **TO-05 detector noise:** variance error 0.002 against 0.05.

## 4. What The Bands Do Not Establish

- **Bands, not targets.** TO-01's bands are wide documented magnitude bands, so passing it shows ordering and order of magnitude only; the emissivities, absorptivity and vent fraction are engineering estimates (`coefficients_note`).
- **The pointing coupling is linear by construction.** TO-02 is a first-order expansion model with an assumed expansion coefficient; it tests linearity, not the coefficient.
- **Instrument optics are not the inspector camera.** The PSFs are science-instrument products; per G1-26 they stay separate from the external inspector camera model and carry no astronomy claim.

## 5. Status

- **Plan label:** existing component requiring new-scope validation for any thermal channel; the G1-26 thermal channel is the lumped model (`research/studies/materials_radiometry/findings/lumped_thermal_v1.md`), and this stack remains the reference for layer ordering and venting.
- **Not cited for:** any cold-side temperature, any mission-performance claim, or any astronomy result.

## 6. Evidence

- **Sealed record:** `records/runs/materials_radiometry/thermal_optics_v1__20260913T014202Z__apmc5__d086db`, manifest sha256 `357a07f3`; values in `attempt/outputs/runs/20260913T014357Z_thermal_optics_v1_full/reports/acceptance.json`, `thermal_network.json` and `psf_products.json`.
- **Proof set:** `docs/notebooks/thermal_optics_v1_full_d086db`, manifest sha256 `84786a04`.
- **Comparison target:** the lumped model's calibration targets in the sealed record `records/runs/materials_radiometry/lumped_thermal_v1__20261001T083710Z__apmc5__7a6ab9`.
