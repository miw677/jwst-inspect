# Peridynamic Tear Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

With its sourced modulus and tear energy, the sunshield film reproduces Griffith initiation, keeps the largest recorded deployment tear from growing under the design membrane stress at both temperature extremes, and a rip-stop strip of the membrane material raises the snag force a growing tear needs to pass it.

## 2. Conditions

- **Solver:** bond-based plane-stress peridynamics in NVIDIA Warp on a square lattice, three spacings per horizon, with the micromodulus and critical stretch calibrated on the lattice so a uniform stretch stores the elastic energy and cutting a line costs the tear energy.
- **Film:** 25 um, Kapton HN modulus and Elmendorf tear at 23 C (G = 2F/t), and Kapton E moduli at the NGST low and high test temperatures with the tear scaled by the NGST initial-tear ratios as a bracket.
- **Tear:** a slit of the largest recorded deployment tear, 10 cm, in a sheet twenty half-lengths across.
- **Loading:** an imposed equibiaxial strain for Griffith; the 103.4 kPa design stress as an edge tension for the design and arrest cases; a snag force spread along the central half of the tear for arrest.
- **Rip-stop:** a band of doubled thickness at 0.15 m from the tear centre, widths swept because none is published.

## 3. Metrics

- **Initiation:** the stress at the first extension of the slit, against Griffith, over the spacing ladder.
- **Design tension:** tear growth under the design stress.
- **Arrest:** the snag force at which the tear starts, reaches the strip and passes it.

## 4. Acceptance

- **Griffith:** initiation within 10 percent at the finest spacing, changing by no more than 2 percent between the two finest.
- **Design tension:** growth below one lattice spacing in every condition.
- **Arrest:** every strip needs a larger snag force to pass than plain film.

## 5. Evidence

- **Tables:** `outputs/tables/{griffith,design_tension,arrest,gates}.csv`.
- **Figures and video:** `outputs/figures/{griffith,arrest}.png` and `outputs/media/tear_strip<w>cm.mp4`.
