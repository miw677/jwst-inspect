# Thermal Optics Protocol V1

We couple the thermal picture to the optical one: a steady-state radiative network across the sunshield stack with an energy-closure gate, a first-order thermal-distortion pointing coupling, and instrument-grade point-spread functions from the calibrated mission libraries with detector-noise statistics gates.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A five-layer radiative network with knob emissivities reproduces the documented hot-to-cold temperature ordering and magnitude bands of the sunshield stack while closing its energy budget; the STPSF library reproduces the diffraction scale of the real primary with unit flux normalization and quadrature jitter broadening; and a GalSim Roman stamp carries detector noise whose measured variance matches its Poisson and read-noise prediction.

## 2. Conditions

- **Inputs:** the pinned `stpsf` and `galsim` releases in the team environment lock, the STPSF reference data package cached with URL, sha256, and retrieved-at, and the mission-frames calibration for dimensions; no astronomy claim rides on any of it, per the mission brief.
- **Thermal network:** conductances and emissivities are knobs documented as engineering estimates; the gates test physics the estimates cannot fake, which are energy closure, monotonic layer ordering, and wide documented magnitude bands.
- **Pointing coupling:** a first-order expansion model with an assumed expansion-coefficient knob, gated on linearity rather than absolute truth.
- **Optics:** PSFs computed at knob wavelengths and fields; jitter enters through the library's own convolution options; detector noise is seeded and its statistics measured over repeated stamps.

## 3. Metrics

- **Closure:** absorbed solar power equals radiated power to space within tolerance at the solved steady state.
- **Ordering and bands:** layer temperatures fall monotonically from sun side to cold side and land inside the documented hot-side and cold-side bands.
- **Coupling linearity:** the pointing shift responds linearly to the temperature step within tolerance.
- **Diffraction scale:** the computed PSF's width matches the wavelength-over-diameter scale within its band, at unit flux normalization.
- **Jitter quadrature:** Gaussian jitter broadens the PSF in quadrature within tolerance.
- **Noise statistics:** measured stamp variance matches the Poisson plus read-noise prediction within tolerance.

## 4. Acceptance

- Every metric passes or reports blocked with the measured deficit. Estimated coefficients stay labeled estimates; a band miss is a finding about the network, not a reason to move the band.

## 5. Evidence

- Terminal attempts seal under `records/runs/materials_radiometry/<attempt_id>/`; the solved network, PSF products, and noise tables ride in the run tree with figure sidecars.
