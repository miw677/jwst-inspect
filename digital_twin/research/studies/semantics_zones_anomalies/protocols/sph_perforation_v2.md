# SPH Film Perforation Severity Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The sph_perforation_v1 film model, validated at 5 km/s at normal incidence on 12.5 and 25 um Kapton for projectile over film of 0.5 to 8, extends to the perforation scene draws (11 to 72 km/s, 2 to 89 degrees, 50 um film, projectile over film of 3.6 to 47, a 1000 kg/m3 meteoroid) only where its equation of state still holds the shock states and its hole still settles and converges. The ladder measures the hole across those spans and states, case by case, where the model leaves the regime its inputs were measured in.

## 2. Conditions

- **Solver:** miluphcuda `crater_v3`, as in sph_perforation_v1.
- **Film:** a free LASL polyimide disc at the draws' single film thickness, read from the draw table, with the sph_perforation_v1 Kapton E failure stress; the disc radius spans the oblique hole's major axis.
- **Projectile:** the Styrolux catalog polymer as the low-density meteoroid analogue, strengthless and without tension.
- **Equation of state:** the sph_materials_v1 tables rebuilt with the compression limited by the slope rule alone and the energy range raised past the fastest draw, so states the Hugoniot fit reaches are tabulated rather than extrapolated by the solver; states beyond the fit's measured particle velocity are reported as extrapolated.
- **Ladder:** speed points geometric between the slowest and fastest draw; incidence 0, 45 and 70 degrees at the core ratio over every speed; a normal-incidence ratio sweep geometric between the smallest and largest draw at the slowest and fastest speeds; a resolution ladder of 4, 6 and 8 particles across the film at the core ratio.
- **Oblique impact:** the projectile velocity is rotated about the film normal plane and the projectile offset so its path crosses the disc centre; one oblique case is checked for launch angle and hole centroid.

## 3. Metrics

- **Hole:** the sph_perforation_v1 equivalent-circle diameter of the region the main film sheet encloses, and its settling over the last dumps.
- **Regime:** per material and dump, the particle fraction outside its EOS table, and the peak particle velocity of the shock states against the highest measured Hugoniot point of the fit.
- **Agreement:** hole over projectile diameter against the public high-speed thin-film perforation data in the lane catalog, at the speeds those data cover.
- **Coverage:** per severity band, the fraction of draws whose speed, incidence and ratio lie inside the ladder.

## 4. Acceptance

- **Settled:** the hole changes by no more than 2 percent over the last three dumps.
- **Energy:** drift within 1 percent.
- **Resolution:** the hole changes between the two finest spacings by no more than 7.92 percent, the sph_perforation_v1 tolerance.
- **Disc:** the hole radius stays below two thirds of the disc radius.
- **Table:** no more than 1 percent of any material's particles outside its EOS table in any dump.
- **Oblique set-up:** launch angle within 0.01 degree of the case and hole centroid within one spacing of the disc centre.
- **High-speed agreement:** reported against the published hole ratios with their stated scatter; a case whose film or projectile differs from the published shots states the analogue.

## 5. Evidence

- **Sources:** `outputs/sources/source_manifest.csv`, `facts.csv`, `gaps.csv`.
- **Runs:** `outputs/runs/<case>/`.
- **Tables:** `outputs/tables/{ladder,coverage,hole_comparison,hole_resolution,eos_range,oblique_check,gates}.csv`.
- **Sizing:** `outputs/probe/probe.json` and `outputs/plan/plan.json`.
