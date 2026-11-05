# SPH Crater Ladder Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The CP1b coating-displacement diameter moved with resolution because gold and the oxide carried unbounded tension. With each coating layer cut at a measured spall strength, coating loss converges with spacing, and one oxide value inside the measured glass bracket reproduces the Heaney latex damage diameter. That calibrated coating then predicts the held-out Heaney iron craters and the damage-to-pit ratio applied at flight scale.

## 2. Conditions

- **Solver:** the CP1b build, `crater_v3`, with its per-material `tension_cutoff` and `no_tension` on the pressure.
- **Coating strengths:** gold is cut at the 2.0 GPa mean spall strength of OSTI 1171643 (range 1.7 to 2.4 GPa). The oxide is cut at points evenly spanning the 1 to 2 GPa laser-shock spall bracket that doi:10.1111/ijag.12200 reports for three glasses including fused silica. Beryllium keeps its OSTI 1129991 spall cutoff and the latex keeps no tension, as in CP1b.
- **Calibration cases:** the CP1b latex test geometry (0.75 um Styrolux at the mean Heaney latex speed, normal incidence, 10 um graded-shell domain) at each calibration spacing and oxide cutoff.
- **Held out:** the Heaney iron population (213 craters, damage 7.36 +- 2.49 um), its 0.1 um per nJ damage law and the one SPM-profiled iron crater are not used to choose the oxide value. They are compared only after the calibration is fixed.

## 3. Metrics

- **Coating loss:** the diameter enclosing 95 percent of the coating particles displaced by more than the coating thickness, against the Heaney latex damage diameter.
- **Crater:** depth, ray-measured edge radius and rim, as in CP1b, to confirm that the cutoffs leave the substrate crater unchanged.
- **Convergence:** change of the coating-loss diameter between neighbouring calibration spacings at the selected oxide cutoff.
- **Calibration:** the oxide cutoff, interpolated across the bracket, at which the finest spacing reproduces the Heaney latex mean.

## 4. Acceptance

- **Convergence:** at the selected oxide cutoff, the coating-loss diameter changes between the finest spacing and the next spacing up by no more than the Heaney latex spread over its mean, the CP1b resolution rule; with three spacings the coarser pair is reported, not gated.
- **Inside the bracket:** the Heaney latex mean is reached at an oxide cutoff inside the sourced 1 to 2 GPa bracket; a value outside it is a reported failure, not an extrapolation.
- **Substrate:** depth and edge radius differ from the CP1b runs at the same spacing by less than the resolution tolerance.

## 5. Evidence

- **Runs:** `outputs/runs/<case>/` with inputs, dumps, segments and the finished record.
- **Tables:** `outputs/tables/calibration_metrics.csv`, `calibration_convergence.csv`, `convergence_pairs.csv` and `gates.csv`.
- **Figures:** `outputs/figures/coating_calibration.png` with its sidecar.
