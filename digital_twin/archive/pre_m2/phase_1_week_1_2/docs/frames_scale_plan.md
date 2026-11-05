# Frames & Scale Plan (G1-02 support, week 2)

Measured on `/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc` by run 20260812T234513Z_full_scientific at 2026-08-13T00:45:11+00:00; landmarks are geometric constructions on world-space mesh points, compared against the published dimensions (6.5 m nominal aperture: NASA JWST observatory characteristics (webb.nasa.gov quick facts); 6.6 m tip-to-tip segmented aperture: proposal literature review after McElwain et al. 2023; sunshield: NASA quick facts).

## Measured Stage Facts

- **Up axis:** Z (authored); contract requires Z.
- **Authored metersPerUnit:** 1.0, which is 0.15% from the measured best fit and therefore consistent with the geometry.
- **Assembly world extent (stage units):** 28.36 x 14.77 x 12.03.
- **Aperture:** hull diameter 6.6356 units over 18 segment instances; sun-facing membrane 19.9964 by 14.3158 units, one of 5 membranes of which 2 are coincident duplicates.
- **Observatory frame:** V1/V2/V3 measured from the geometry rather than assumed; see `reports/frame_transform_tests.json` for the construction, the field-of-regard sign selection and the two independent checks.

## Landmark Construction

- **Per-segment flat-to-flat:** least-squares plane through the segment's own points, convex hull of the in-plane projection, minimum hull width by rotating calipers. Out-of-plane residual is reported as planarity, so a badly non-planar plate cannot masquerade as a clean landmark.
- **Aperture tip-to-tip:** convex hull diameter of the union of all segment surfaces on their common best-fit plane.
- **Sunshield:** measured per membrane rather than as a stack union, because the five layers are five different sizes and their union is an average nothing in the asset has. The sun-facing membrane carries the landmark: its in-plane span across is the scale holdout, and its fore-to-aft span is informational because the study measured both of its ends as truncated. Length 19.996 m against a published 21.197 m, but the same outline's flanks extrapolate to 23.190 m, so the geometry is the right size with both ends stopping early.
- **Scale-free shape checks:** hexagon vertex-to-vertex over flat-to-flat against two over the square root of three; sunshield principal aspect against the published length over width. A landmark that fails its shape check is not a scale observation and is excluded from the fit, reported instead as a geometric fidelity defect.

## Scale Fit

- **Estimator:** median of 19 implied meters-per-unit values across 2 admissible families (mirror_segment_flat, mirror_span), with a cluster bootstrap that resamples families before members (4000 resamples, 95 percent interval).
- **Best fit:** 0.9985 metersPerUnit, interval 0.9946 to 1.0002; worst admissible fit residual 0.39% against a 5% tolerance.
- **What that interval is:** coarse interval: the family level resamples to only 3 distinct multiset(s) from 2 family(ies), below the 5-family floor, so read the leave-one-family-out span beside it. Dropping a whole family moves the median to 0.9946 without mirror_segment_flat, 0.9985 without mirror_span, a span of 0.0038 metersPerUnit; read that as the sensitivity rather than the bootstrap endpoints.
- **Holdout:** sunshield deployed width was never used in the fit; within tolerance: True. It is the sunshield width, measured on a part of the observatory no fit family touches, at +1.09% against the published 14.162 m.
- **Anisotropy:** per-axis metersPerUnit x 0.8906 (leverage 1.1%), y 1.0008 (leverage 49.4%), z 1.0009 (leverage 49.5%); F 7.03 with p 0.0070 against alpha 0.05; state uniform_scale_not_separable_population_underdetermines_axes. Descriptive only: each segment's squared flat-to-flat vector is regressed on an assumed-exact published width, with residuals treated as independent; the published width's own uncertainty is unquoted and the segments share one authoring operation, so the F statistic is reported and the p-value is not treated as calibrated, so the verdict rests on the residuals and the holdout instead.
- **Verdict:** scale_validation_pass.

## Geometric Fidelity Findings

- No landmark that sets or checks the scale failed its scale-free shape check.

- **Sunshield, membrane ends are truncated, not pointed** on `James_Webb_Space_Telescope_poly_p2_l1`: outline still 2.433 m across at the fore end and 1.899 m at the aft end, against a 1.5 m bar. Length reads 19.996 m, -5.66% against the published 21.197 m, while the same outline's flanks extrapolate to 23.190 m, +9.40%. The geometry is not undersized; both ends terminate early, and the published figure sits between the truncated and the extrapolated length. Owner Swapnil, target week3; closed when the sun-facing membrane's fore and aft end widths fall below 1.5 m and its length lands inside 5% of 21.197 m.
- **Sunshield, coincident duplicate membrane** on `James_Webb_Space_Telescope_poly_p2_l1_bot`: every vertex agrees with James_Webb_Space_Telescope_poly_p2_l1 to 0.0e+00 m while a different material is bound: James_Webb_Space_Telescope_shld_pink1 against James_Webb_Space_Telescope_shld_silv1. Two coplanar surfaces at the same depth with different reflectances, so which one shades the optics is decided by rasteriser tie-breaking rather than by the scene. The exporter wrote the front and back faces of one membrane as two meshes; the rebuild authors one double-sided membrane with one material. Owner Swapnil, target week3; closed when no two membrane meshes share a vertex set, and each membrane carries exactly one bound material.
- **Sunshield, coincident duplicate membrane** on `James_Webb_Space_Telescope_poly_p2_l2_bot`: every vertex agrees with James_Webb_Space_Telescope_poly_p2_l2 to 0.0e+00 m while a different material is bound: James_Webb_Space_Telescope_shld_pink1 against James_Webb_Space_Telescope_shld_silv1. Two coplanar surfaces at the same depth with different reflectances, so which one shades the optics is decided by rasteriser tie-breaking rather than by the scene. The exporter wrote the front and back faces of one membrane as two meshes; the rebuild authors one double-sided membrane with one material. Owner Swapnil, target week3; closed when no two membrane meshes share a vertex set, and each membrane carries exactly one bound material.

## Entry Condition For A Per-Axis Scale Claim

This study fits one uniform metersPerUnit and reports an anisotropy test beside it. The test is not a
per-axis result and cannot become one with the landmarks it has: all four sit in, or close to, a single
plane, so the axis normal to that plane is constrained by almost nothing and a residual computed along it
reflects the fit's geometry rather than the asset's. Plan revision 5 makes this the entry condition for
the week 3 scale work: a per-axis claim needs landmarks off that plane, measured the same geometric way,
before any residual is read per axis. Until they exist the anisotropy F and its p-value are reported
descriptively with their error model stated, and no axis is called correct or incorrect on their strength.

## Coordinate Frames

- **Convention:** JWST observatory V1/V2/V3 frame per McElwain et al. 2023 (JWST observatory overview): V1 along the telescope boresight, V2 and V3 completing the right-handed set; the concrete axis mapping to stage axes is a deferred contract check owned by Michal with expiry M2 scene v1.1 (2026-09-04).
- **Working rule:** all zone and inspector frames express in the target frame; sensor and thruster frames arrive with inspector v2.

## Mass Properties Source List

- NASA Mini AERCam
- NASA Seeker
- LICIACube
- NASA Astrobee
- JWST commissioning report arXiv 2207.05632 (raw copy under inspector_refs)
