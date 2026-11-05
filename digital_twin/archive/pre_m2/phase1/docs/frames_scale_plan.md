# Frames & Scale Plan (G1-02 support, week 2)

Measured on `/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc` by run 20260802T001303Z_full at 2026-08-02T00:19:39+00:00; continuous scale fit against the published dimensions (6.5 m nominal aperture: NASA JWST observatory characteristics (webb.nasa.gov quick facts); 6.6 m tip-to-tip segmented aperture: proposal literature review after McElwain et al. 2023; sunshield: NASA quick facts).

## Measured Stage Facts

- **Up axis:** Z (authored); contract requires Z.
- **Authored metersPerUnit:** 1.0 (implies a 7.55 m mirror, 16.1% off the 6.5 m reference, so the authored value is not physical).
- **Assembly world extent (stage units):** 28.36 x 14.77 x 12.03.
- **Mirror assemblies extent:** 7.549 units over 41 assemblies; sunshield assemblies extent 17.942 units over 21 assemblies.

## Continuous Scale Fit

- **Best-fit metersPerUnit:** 0.9616 (geometric mean of the per-dimension implied scales; residuals in the notebook table, tolerance 5%).
- **Definition note:** the 6.5 m nominal aperture and 6.6 m tip-to-tip figures are distinct published quantities; the scale gate at scene v1.1 pins to the nominal aperture knob, and the residual table shows both.
- **Decision for the rebuild:** either re-author stage geometry at metersPerUnit 1.0 true meters, or author metersPerUnit 0.9616 on the converted stage; the rebuild (G1-02, weeks 3 to 5) decides and records it in coordinate_frames.md.

## Coordinate Frames

- **Convention:** JWST observatory V1/V2/V3 frame per McElwain et al. 2023 (JWST observatory overview): V1 along the telescope boresight, V2 and V3 completing the right-handed set; the concrete axis mapping to stage axes is a deferred contract check owned by Michal with expiry M2 scene v1.1 (2026-09-04).
- **Working rule:** all zone and inspector frames express in the target frame; sensor and thruster frames arrive with inspector v2.

## Mass Properties Source List

- NASA Mini AERCam
- NASA Seeker
- LICIACube
- NASA Astrobee
- JWST commissioning report arXiv 2207.05632 (raw copy under inspector_refs)
