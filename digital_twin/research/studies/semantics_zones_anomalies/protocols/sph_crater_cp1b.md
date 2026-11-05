# SPH Crater Checkpoint Rerun Protocol

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The four measured CP1 defects come from the method, not the physics: a cubic particle lattice imprinting the rims, a domain whose release returns before the crater stops deepening, a spacing ladder too short to converge, and a C3 impactor of a few particles under a constant yield. Graded shells centred on the impact point, a larger domain, a finer spacing, a resolved impactor and Steinberg strain hardening remove the defects, and the resulting craters can be compared again, number for number, with the Heaney et al. SEM measurements and the C3 wavefront record.

## 2. Conditions

- **Solver:** miluphcuda at the pinned commit, built by `tools/build_miluphcuda.sh crater_v3`: the CP1 overrides, per-particle smoothing lengths held at their file values and paired with their mean, the energy-sign fix, `strength_v3.patch` from `tools/make_strength_patch.py --version v3`, which adds Steinberg strain hardening with its Ymax cap and pressure term on the von Mises yield, a per-material tension cutoff and a no-tension flag on the pressure, and `restart_extremes.patch`.
- **Tension:** beryllium carries no more tension than its measured spall strength, the Romanchenko-Stepanov mean of OSTI 1129991 Table 1.3. The latex projectile has no strength in the materials record, so the strength model treats it as a fluid; it is given no tension either (`strength_v3.patch`, `no_tension`), because with its table tension the expanding plume formed particle pairs whose collapse stopped the 25 nm run of the reference attempt. Gold and the oxide have no sourced spall strength and stay unbounded, which is reported as a gap.
- **Restart:** a case longer than one scheduler window resumes from its last complete dump; `restart_extremes.patch` from `tools/make_restart_patch.py` makes a restart continue the running pressure, density, energy and sound-speed extremes and the dump numbering; a copy of a finished case resumed from a mid-run dump is compared with the unbroken run.
- **Fracture:** a target whose damage profile flags its substrate with fracture model `grady_kipp` runs the `crater_frag_v2` build, the `crater_v3` overrides plus the upstream Grady-Kipp model with damage acting on the negative pressure and the deviatoric stress (D-apmc5-377); `carried_pressure_min.patch` makes the running minimum pressure the damage-reduced pressure the stress tensor carries, so peak tension is a stress and not the EOS tension of a fractured, expanding particle (D-apmc5-393). Only the flagged substrate gets flaws: each particle takes the lowest ceil(ln N) activation strains of a Poisson process of rate k V eps^m in its own volume, the Benz-Asphaug assignment generalised to graded particle volumes. m is the sourced Weibull modulus and k = (E / sigma_theta)^m / V_eff, with E the solver modulus and V_eff a point in the profile's labelled, unsourced stressed-volume bracket; `tools/measure_fracture_case.py` reads the fully damaged and any-damage surface diameters, the spalled surface, the crack depth and the wave front that bounds them.
- **Particles:** hemispherical shells about the impact point on latitude rings with a seeded random phase per ring; spacing dx inside a fine radius, then growing in proportion to radius; masses from exact shell volumes; projectiles on uniform shells filling the sphere exactly.
- **Strength:** S-200 beryllium Steinberg Y0, Ymax, beta and n from OSTI 1129991 page 31. The pressure derivative printed there carries no unit; a bracket run applies it under the only unit that keeps the Steinberg shear-modulus law physical, per Mbar, and states that interpretation.
- **Verification:** the CP1 planar beryllium impact on the new build; a settling run of the shell target alone; the smoothing lengths after the runs.
- **Cases:** the Heaney latex condition over a 50, 35 and 25 nm ladder in a 10 um domain, and the C3-energy impactor at 20 particles across in a 5 mm domain; both rerun with the pressure term. A C3 shape ladder crosses impactor resolutions with domain radii, each run with the same solver physics, materials and strength as the 20-across case, so resolution and the release returning from the domain edge can be told apart.

## 3. Metrics

- **Verification:** planar shock state against Rankine-Hugoniot; settling speed and pressure noise; largest smoothing-length change; crater metrics and peak tension of the resumed copy against the unbroken run.
- **Tension rule:** the finest run's time step in both attempts, the latex state in the reference run's last complete dump, and the crater change between the attempts at the spacings both finished.
- **Craters:** depth and diameter at the original surface, rim, coating displacement diameter, oxide damage against a tension threshold, plastic strain, and the azimuthal harmonics of the crater edge and rim crest.
- **Convergence:** depth change over the last dumps; metric change between the two finest spacings; for every C3 run the change of depth, bowl diameter at the original surface, rim diameter and rim height over the last dumps, and the change of each between neighbouring impactor resolutions and between neighbouring domain radii.
- **C3:** reflected wavefront error over one segment against the part of the C3 change commanding could not remove.
- **Cost:** particles, steps, wall time and device use per run.

## 4. Acceptance

- The CP1 planar and energy tolerances hold on the new build; the settled target stays quiet against the impact speed and the yield; smoothing lengths stay at their file values.
- A resumed copy of a finished case moves its depth, diameter and coating diameter by less than the configured share of the resolution tolerance.
- Every C3 run's depth, bowl diameter, rim diameter and rim height each stop changing over the last dumps within the configured late tolerance, and each changes between neighbouring resolutions and neighbouring domain radii within the configured resolution tolerance; a C3 crater shape is cited only from a run whose shape gates pass.
- The rim-crest four-fold harmonic does not exceed the neighbouring harmonics by more than the configured ratio; the finest test crater stops deepening within the configured fraction before the run ends; the two finest spacings agree within the laboratory spread.
- Every laboratory and flight comparison is reported with its numbers whether or not it agrees. The owner decides at checkpoint CP1b whether the crater ladder proceeds.

## 5. Evidence

- Terminal attempts seal under `records/runs/semantics_zones_anomalies/<attempt_id>/`; the executed notebook, HTML and PDF form the proof set.
