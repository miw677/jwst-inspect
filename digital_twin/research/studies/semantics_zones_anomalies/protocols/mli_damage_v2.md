# MLI Impact Damage Protocol V2

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Pre-Registration](#5-pre-registration)
- [6. Evidence](#6-evidence)

## 1. Hypothesis

The v1 debris-cloud model with the thickness fragmentation law, in which the crater against through-hole decision behind the first layer is made by the Neish-Kibe 2001 multiwall ballistic limit (equation 1) compared with the cumulative sheet thickness, reproduces each layer of the flight-returned Hubble Bay 5 blanket when that layer is held out of the calibration, and reproduces the depth at which features stop.

## 2. Conditions

- **Stack:** the Bay 5 construction from its paper, unchanged from v1, every value a catalog fact through `config/damage/mli_stacks_v2.yaml`.
- **Law:** the thickness fragmentation law only; the constant law is not calibrated.
- **Layer 1 rule:** unchanged from v1: a through-hole when the reference-equivalent diameter over the sheet thickness reaches the Neish-Kibe equation 3 perforation limit, no craters counted on layer 1 outside the v1 detection.
- **Rule behind layer 1:** a cloud that reaches layer i (i at least 2) opens a through-hole only when it perforates by the v1 equation 3 criterion and Fmax = coefficient dp^1.056 rho^0.519 (V cos theta)^0.875 (cgs units) of its first-layer reference-equivalent diameter at the equation's reference density and speed, normal incidence, is at least the cumulative thickness of layers 1 to i; otherwise it leaves a crater when it exceeds the fitted v1 crater threshold. The four equation 1 constants are catalog facts of Neish-Kibe 2001, and the run refuses when the worked example of the same source does not reproduce its stated diameter to thickness ratio within `DT_MLI_V2_MULTIWALL_CHECK_TOL`.
- **Detection and normalisation:** as v1; the record is normalised to the observed layer 1 through-holes in every fold.
- **Folds:** leave-one-layer-out over Bay 5 layers 1 to 8. Fold k calibrates on the seven other layers with seed 50 + 100 + k, takes the 68 percent chi-square ensemble of the six parameters and predicts the held-out layer. Fold 0 calibrates on all eight layers with seed 50 + 100 and is a diagnostic only.
- **Fit statistic:** for layer 1 the deviance of the bins above the largest layer 1 crater; for every other fit layer the binned deviance of through-holes plus craters and the deviance of the through-hole and crater split.

## 3. Metrics

- **Per fold:** the posterior-predictive p-value of the held-out layer, with the same statistic as the fit statistic on that layer, from Poisson replicas of randomly drawn ensemble members.
- **Pooled:** the per-replica sum of the fold statistics over folds 1 to 8 compared with the sum of the observed fold statistics.
- **Depth:** from the fold 8 ensemble, which never saw layer 8, the two-sided probability of the observed deepest feature at layer 8 and the probability of no full-stack perforation, as in v1.
- **Multiwall check:** the relative difference between the example diameter over the example thickness and the stated ratio.

## 4. Acceptance

- **Per fold:** every fold p-value of folds 1 to 8 at least 0.00625 (0.05 over 8 folds).
- **Pooled:** the pooled p-value at least 0.05.
- **Depth:** the fold 8 two-sided depth probability at least 0.05 and the fold 8 probability of no full-stack perforation at least 0.05.
- **Multiwall check:** at most 0.05.
- **Reporting:** every fold and the pooled result are reported whether they pass or fail; fold 0 is never used for acceptance.

## 5. Pre-Registration

- **Frozen files:** this protocol, `config/damage/mli_stacks_v2.yaml` and `research/studies/semantics_zones_anomalies/experiments/mli_damage_v2.yaml`, committed before the first v2 run. The notebook refuses to run when `DT_MLI_V2_PREREG_COMMIT` is unset or when any frozen file differs from that commit, and asserts that the experiment `gates:` block equals the gate knobs in use.

## 6. Evidence

- **Tables:** `outputs/tables/{multiwall,folds,fold_members,holdout,pooled,depth,gates,gaps}.csv` and `predictions_bins.csv`.
- **Figures:** `outputs/figures/{multiwall,fold_pvalues,holdout_counts,penetration_depth,compute_usage}.png` with sidecars.
