# SPH Film Perforation Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The hole a hypervelocity particle opens in Kapton follows from the film's shock response and its failure stress, without any hole-size law in the model. The same solver and materials then reproduce the Neish and Kibe glass-bead holes, which exceed the projectile by up to about 2.5 times when it is no larger than the film thickness, and the Kent steel-sphere holes, which match the projectile when it is many film thicknesses across.

## 2. Conditions

- **Solver:** miluphcuda `crater_v3`, as in the crater ladder.
- **Film:** a free Kapton disc on concentric rings of uniform spacing with a seeded random phase per ring, LASL polyimide with the 287 MPa ambient Kapton E failure stress of NTRS 20020001036 as its yield and tension cutoff. The membrane pre-stress, 103.4 kPa, is negligible against the impact stresses and is not applied.
- **Projectiles:** Pyrex beads for the Neish-Kibe shots (LASL has no soda-lime glass) at their 5 km/s, and a 304 steel sphere for the Kent shots at the median speed of Kent's good shots; both strengthless and without tension, with their peak pressure reported.
- **Cases:** projectile over film thickness of 0.5, 1, 2 and 4 on the 25 um JWST film, ratio 1 over 8, 12 and 16 particles across, and a 0.1 mm sphere on Kent's 12.5 um film (f/d 1/8).

## 3. Metrics

- **Hole:** the equivalent-circle diameter of the region the main film sheet encloses around the impact point in projection, the sheet being the largest 26-connected body of film voxels; this is the inner margin Neish and Kibe traced.
- **Settling:** the hole change over the last dumps.
- **Agreement:** hole over projectile diameter against equation 3 for the Neish-Kibe cases and against one for the Kent case.

## 4. Acceptance

- **Settled:** the hole changes by no more than 2 percent over the last three dumps.
- **Neish-Kibe:** within 7.92 percent of equation 3, the mean error magnitude the paper quotes for its fitted contours.
- **Kent:** within Kent's stated 2 percent of the projectile diameter.
- **Resolution:** the hole changes between the two finest spacings by no more than the Neish-Kibe tolerance.
- **Energy:** drift within 1 percent.

## 5. Evidence

- **Runs:** `outputs/runs/<case>/`.
- **Tables:** `outputs/tables/hole_comparison.csv`, `hole_growth.csv`, `hole_resolution.csv`, `gates.csv`.
- **Figures and video:** `outputs/figures/{hole_growth,hole_views,hole_comparison}.png` with sidecars, and `outputs/media/<case>_cross_section.mp4`.
