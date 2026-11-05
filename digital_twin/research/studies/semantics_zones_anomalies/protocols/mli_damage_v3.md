# MLI Impact Damage Protocol V3

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Pre-Registration](#5-pre-registration)
- [6. Evidence](#6-evidence)

## 1. Hypothesis

- **Outer layer:** the layer 1 through-holes of the flight-returned Hubble Bay 5 blanket above the largest layer 1 crater follow the Neish-Kibe 2001 equation 3 hole size of a power-law population of reference-equivalent impactors, and the Bay 5 Table 2 damage equations give the inner and outer through-hole diameters and the petal morphology of each such hole over a bracketed impact-condition distribution.
- **Inner layers:** behind layer 1 the blanket acts as a bumper. Each through-hole on layer i leaves exactly one feature on layer i + 1, and a feature on layer i is a through-hole with continuation probability p(i) = p2 exp(-kappa (i - 2)).
- **Bumper argument, stated before the fit:** each inner film is the same thin Kapton sheet and each perforation fragments and spreads the debris cloud further, so the cloud loses the same fraction of its perforation capability per film, which gives a constant attenuation per layer (exponential decay of p(i)) and predicts kappa greater than zero. The layer 2 transmission tau2 is the fraction of layer 1 through-holes that leave a layer 2 feature.
- **Validity limit:** the depth chain is an empirical description of one flight-returned HST-like aluminised FEP over thin Kapton blanket; it makes no claim for other constructions, and the JWST and Roman stacks receive not-applicable records.
- **Nature of the test:** the Bay 5 counts were inspected while this model was formed, so every gate below is cross-validation and posterior-predictive checking on data already seen, not a blind test.

## 2. Conditions

- **Stack:** the Bay 5 construction from its paper, every value a catalog fact through `config/damage/mli_stacks_v3.yaml`.
- **Formula check:** equation 1 of Neish-Kibe 2001 evaluated at its worked-example shot (glass density, reference speed, normal incidence) and the worked-example diameter must reproduce the stated combined thickness.
- **Layer 1 tail:** reference-equivalent diameters above `DT_MLI_V3_C0` times the outer thickness follow a Pareto law of index s; the through-hole size is the outer thickness times the equation 3 hole over thickness; the cell probabilities of the Bay 5 layer 1 bins above the largest layer 1 crater are analytic in s and conditioned on the hole exceeding the completeness limit. The posterior over s is a CuPy grid with a flat prior over `DT_MLI_V3_S_RANGE`.
- **Impact bracket (gap):** the Bay 5 paper gives no speeds or angles. Speeds are the low, mid and high values cited in the configuration, densities are the two Bay 5 evaluation densities, and the incidence angle follows the isotropic flux law, density proportional to sin theta cos theta, truncated at `DT_MLI_V3_THETA_MAX_DEG`. The impactor diameter is inverted from the reference-equivalent diameter at each condition.
- **Morphology:** inner through-hole diameter from equation 3, outer through-hole diameter from the Table 2 outer to inner ratio (never below one), petaled when the Table 2 morphology is petal and the reference-equivalent diameter over thickness is below the clean-hole ratio, petal annulus area pi/4 (OTH^2 - ITH^2) and petal length (OTH - ITH)/2.
- **Layer 2 transmission:** tau2 has a Beta(1 + F2, 1 + TH1 - F2) posterior with an exact Clopper-Pearson interval.
- **Continuation fit:** binomial likelihood TH_i given F_i over layers 2 to 8 on a CuPy grid of p2 in (0, 1) and kappa over `DT_MLI_V3_KAPPA_RANGE`, with zero prior wherever p(i) exceeds one for any layer of the stack.
- **Leave-one-layer-out:** for k in 2, 3, 4 the continuation fit is repeated without layer k; replicas draw F_k from Poisson(TH_(k-1)) for k at least 3 and keep F_2 fixed, then TH_k from Binomial(F_k, p(k)) with p drawn from the fold posterior, seed 50 + 100 + k.
- **Forward chain:** tau2 from its posterior, F2 from Binomial(TH1, tau2), TH_i from Binomial(F_i, p(i)) and F_(i+1) from Poisson(TH_i) through every layer of the stack; the deepest feature is the deepest layer with F greater than zero.
- **Feature sizes:** empirical Bay 5 bin distributions of layers 2, 3 and 4, pooled from `DT_MLI_V3_SIZE_POOL_FROM` deeper, the open last bin capped at `DT_MLI_V3_OPEN_BIN_FACTOR` times its lower edge (gap), sizes uniform within a bin.
- **Records:** `DT_MLI_V3_RECORD_IMPACTS` layer 1 through-hole impacts drawn from the posterior, each with its outer morphology, breach depth, deepest feature and exposed area; JWST and Roman rows are not applicable.

## 3. Metrics

- **Formula check:** relative difference between equation 1 at the worked example and the stated thickness.
- **Layer 1 tail:** posterior-predictive multinomial deviance p-value of the tail bins, the s interval and the probability that the largest of the observed number of holes stays at or below the largest observed through-hole.
- **Kappa sign:** posterior probability that kappa is greater than zero.
- **One feature per through-hole:** the ratio of features on layers 3 to 8 to through-holes on layers 2 to 7, with its exact binomial interval, and the chi-square dispersion p-value of the per-layer ratios.
- **Leave-one-layer-out:** posterior-predictive p of the Poisson deviance of (TH_k, F_k - TH_k) per fold, and the pooled p of the summed fold deviances.
- **Depth:** two-sided probability of the observed deepest feature and probability of no full-stack perforation from the forward chain.

## 4. Acceptance

- **G1 formula_check:** relative difference at most `DT_MLI_V3_FORMULA_TOL`.
- **G2 layer1_tail:** posterior-predictive p at least 0.05 (in-sample).
- **G3 kappa_positive:** P(kappa > 0) at least 0.95.
- **G4 one_feature:** the exact 95 percent ratio interval contains one and the dispersion p is at least 0.05.
- **G5 to G7 lolo layer 2, 3, 4:** each fold p at least 0.05 / 3.
- **G8 lolo pooled:** pooled p at least 0.05.
- **G9 depth:** two-sided depth probability at least 0.05.
- **G10 no_full_perforation:** probability of no full-stack perforation at least 0.05.
- **G11 prereg_guard:** every frozen file equals the pre-registration commit and the gate block equals the gate knobs in use.
- **G12 records_complete:** the per-impact table has the requested number of rows with every column finite and the JWST and Roman not-applicable rows are present.
- **Reporting:** every gate is reported whether it passes or fails.

## 5. Pre-Registration

- **Frozen files:** this protocol, `config/damage/mli_stacks_v3.yaml` and `research/studies/semantics_zones_anomalies/experiments/mli_damage_v3.yaml`, committed before the first v3 run. The notebook refuses to run when `DT_MLI_V3_PREREG_COMMIT` is unset or when a frozen file differs from that commit.

## 6. Evidence

- **Tables:** `outputs/tables/{formula_check,layer1_tail,impact_bracket,ith_crosscheck,transmission,continuation,one_feature,lolo,depth,impact_records,stack_records,gates,gaps}` in csv or parquet.
- **Figures:** `outputs/figures/{layer1_tail,continuation,lolo,depth,morphology,compute_usage}.png` with sidecars.
