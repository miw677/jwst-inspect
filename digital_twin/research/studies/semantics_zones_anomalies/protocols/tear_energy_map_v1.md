# Tear Energy Map Protocol

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Which tear does each micrometeoroid impact-energy band of registry v3 leave in sunshield layer 1? The perforation run measures the through-hole each band punches; the question is whether that hole grows into a tear under the on-orbit membrane stress, and how far.

## 2. Conditions

- **Bands:** the once per 1, 10 and 100 years energies of `config/targets/jwst/impact_severity_v3.yaml`, each at the median and 90th percentile hole of the perforation scenes' run of record (`outputs/tables/scenes.csv`).
- **Flaw:** a slit as long as the hole, which concentrates stress at least as much as the round hole and so bounds it from the unsafe side.
- **Film:** layer 1, 50 um, Kapton HN modulus and the DuPont propagating tear at 50 um (G = 2F/t) at 23 C, and the Kapton E moduli at the NGST low and high test temperatures with the tear scaled by the NGST initial-tear ratios as a bracket; the lowest Kapton E failure stress NGST reports caps the initiation stress.
- **Fracture margin:** Griffith stress of the slit, capped by the failure stress, over the 103.4 kPa design stress.
- **Solver:** the bond-based plane-stress peridynamic membrane of `pd_tear_v1` in NVIDIA Warp, with the lattice spacing a fixed fraction of each flaw's half-length (`DT_TEARMAP_LADDER_DIVISORS`, `DT_TEARMAP_CASE_DIVISOR`) in a sheet twenty half-lengths across.
- **Loading:** an imposed equibiaxial strain ramped past Griffith on the smallest and largest flaws; the design stress as an edge tension, held, on every flaw at every bracket.

## 3. Metrics

- **Initiation:** the stress at the first extension of the slit over Griffith, over the spacing ladder, at the flaw scale.
- **Growth:** the slit half-length after the hold at the design stress against its start.
- **Map:** per band, percentile and bracket, whether a tear grows and its propagated length.

## 4. Acceptance

- **Griffith:** initiation within 10 percent at the finest spacing on both flaws, changing by no more than 2 percent between the two finest.
- **Coverage:** every band, percentile and bracket mapped.
- **Statement:** the map is stated with its numbers whether or not any tear grows; a band whose flaw does not grow maps to a hole and no tear.

## 5. Evidence

- **Tables:** `outputs/tables/{flaws,brackets,margins,griffith,design_tension,energy_to_tear,gaps,gates}.csv`.
- **Figures:** `outputs/figures/{margins,griffith,energy_to_tear,compute_usage}.png` with sidecars.
