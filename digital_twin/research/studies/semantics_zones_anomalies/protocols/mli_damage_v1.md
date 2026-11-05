# MLI Impact Damage Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A blanket holes layer by layer by the published Neish-Kibe relation, and a debris cloud that loses a lumped fraction of its unconsumed diameter and widens by a per-gap factor at each perforation, reproduces the layer statistics of the flight-returned Hubble Bay 5 blanket when calibrated on its first layers only: the counts, sizes and types of the deeper features and the depth at which features stop.

## 2. Conditions

- **Stack:** the Bay 5 construction from its paper, 17 layers: two 127 um Al-FEP (VDA-Teflon) outer layers around fifteen 7.62 um VDA-Kapton inner layers, every value a catalog fact.
- **Hole relation:** Neish-Kibe equation 3 inverted on the device, with its 0.337 perforation limit; impactors of other density, speed or angle map to the equation's glass, 5 km/s, normal-incidence reference by the Bay 5 Table 2 outer through-hole exponents.
- **Cloud:** after a perforation the cloud carries a fraction of the unconsumed diameter, constant (`constant` law) or exp(-frag T/d) (`thickness` law), and its footprint widens by a fitted factor; a cloud too small to perforate leaves a crater above a fitted formation threshold.
- **Detection:** through-holes from 26 um and craters from 50 um in three samples and 80 um in the fourth, as the paper states.
- **Fit split:** layer 1 through-holes above the largest published crater, and the bins and type split of layer 2; the record is normalised to the 121 layer 1 through-holes. Layers 3 to 8, the deepest feature and the absence of a full-stack perforation are held out.
- **Search:** a random search and shrinking refinement on common random numbers per law; the ensemble is every candidate within the 68 percent chi-square band of six parameters; the law with the lower fit deviance is selected before the held-out layers are predicted.

## 3. Metrics

- **Held-out counts:** posterior-predictive deviance p-values of the per-layer totals, the pooled size distribution and the per-layer through-hole and crater counts of layers 3 to 8, and the cells inside the 95 percent predictive interval.
- **Depth:** the probability that the deepest detected feature of a Bay 5 record lies at or below, and at or beyond, the observed layer 8, and the expected number of full-stack perforations.
- **Per impact:** holes and feature sizes by layer, perforated layers, petal length from the Table 2 outer over inner through-hole ratio, crack eligibility from the Al-FEP evidence and the exposed underlying area.

## 4. Acceptance

- **Held-out counts:** every posterior-predictive p-value at least 0.05.
- **Depth:** the two-sided probability of the observed deepest layer at least 0.05, and the probability of no full-stack perforation at least 0.05.
- **Targets:** JWST and Roman hosts are simulated only where their blanket construction is sourced; otherwise each carries a not-applicable record.

## 5. Evidence

- **Tables:** `outputs/tables/{laws,agreement,depth,gates,target_records}.csv` and `predictions_bins.csv`.
- **Figures:** `outputs/figures/{features_by_layer,size_by_layer,penetration_depth,example_hole,sweep}.png` with sidecars.
