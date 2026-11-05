# OI-16 Preview Detail Normals Options

- **For:** Arthur Perotti (`apmc5`), who decides OI-16.
- **From:** our team (Digital Twin), task cards G1-01, G1-09 and G1-27.
- **Status:** decided. Arthur Perotti chose Option A on September 29 (D-apmc5-234).

## Contents

- [1. Decision Asked](#1-decision-asked)
- [2. What The Scenes Hold](#2-what-the-scenes-hold)
- [3. What We Measured](#3-what-we-measured)
- [4. Options](#4-options)
- [5. Recommendation](#5-recommendation)
- [6. Evidence](#6-evidence)

## 1. Decision Asked

OI-16 asks two things of the published material library: whether its UsdPreviewSurface normal inputs may keep connecting textures that are not tangent-space normal maps, and whether the measured materials' preview variant should carry the detail normal maps their MDL variant reads. Its done criterion is that no published preview variant connects a non-normal-map texture to a normal input, the decision on the detail normals is in `decisions.md`, and a release-gate check refuses the defect.

## 2. What The Scenes Hold

- **JWST v2 bindings:** every mesh is bound to one of 14 measured materials under `/World/Looks/MeasuredMaterials`, and none of their preview shaders connects a normal input.
- **JWST v2 library:** the Model A library under `/World/Looks/MaterialLibrary` is bound to nothing. Its 37 connected normal inputs read six textures that decode as tangent-space normal maps, mean z between 0.986 and 0.994, so the bump-map defect OI-16 was raised on (JWST v1.1, whose library connected grayscale height and reflection maps) is not present in v2.
- **JWST v2 detail maps:** five measured materials declare `material:detailNormalMap`, which only their MDL variant reads: `si_coated_kapton_blanket` (528 meshes), `black_kapton_mli` (499), `silver_mli` (81), `aluminised_kapton_membrane` (5) and `si_coated_kapton_membrane` (2). They dress the sunshield membranes, thermal blankets, bus, booms, solar array, tower, ISIM enclosure and baffle.
- **Roman v3:** eight measured materials are bound; no preview shader connects a normal input; one material, `silver_mli`, declares a detail map, on 14 meshes.
- **Versions:** JWST v1.1 is retired and superseded by v2; v2 and Roman v3 are current.
- **Gate:** the release gate has no check on preview normal inputs today.

## 3. What We Measured

We added a wrapper mode that wires each declared detail map into its material's preview normal input, and rendered it as three diagnostic lanes beside the flat preview lanes in the JWST v2 trade-off run of record (job 8488, 36 views, three lighting presets). Distances are mean absolute differences from the path-traced MDL reference in eight-bit levels.

- **Overall:** the detail maps move every preview lane slightly further from the reference: the path tracer on the preview variant from 4.449 to 4.517 levels (+0.068), Storm from 6.920 to 7.114 (+0.195), nvdiffrast from 4.143 to 4.167 (+0.024).
- **In the classes they dress:** the sunshield membrane moves from 14.65 to 14.76 levels in the path tracer and from 13.99 to 14.01 in nvdiffrast; thermal blankets from 8.83 to 9.23 and 8.58 to 8.82. The only class that moves closer is the spacecraft bus in the path tracer, 5.88 to 5.77.
- **The material part is untouched:** the preview path tracer sits 4.45 levels from the reference overall and 14.65 inside the sunshield membrane with or without the detail maps, so what separates the preview variant from the MDL variant on v2 lies in MDL features the detail normals do not carry. We infer that by elimination; we did not isolate those features.
- **Normal inputs as bound today:** dropping or keeping the preview normal inputs changes no nvdiffrast frame (bit-identical on all 36 views), because no bound material connects one; Storm's run-of-record pair differs at isolated pixels that come from launch to launch, and launched back to back its two variants are identical.
- **Roman v3:** the Roman trade-off renders no detail lanes, so the effect of Roman's one detail material is not measured.

## 4. Options

### 4.1 Option A: Keep The Preview Flat And Add The Gate Check

- **What it does:** the measured materials' preview variant stays without detail normals; the release gate refuses any preview normal input whose texture does not decode as a tangent-space normal map.
- **Rasterized arm:** unchanged; the JWST v2 and Roman v3 certificates and trade-offs stand.
- **Scene version:** none; v2 and Roman v3 already pass the check as they are.
- **Gate:** one new check, which would have refused JWST v1.1.

### 4.2 Option B: Carry The Detail Normals Into The Preview Variant

- **What it does:** each measured material with a declared detail map connects it to its preview normal input, as our diagnostic wrapper does.
- **Rasterized arm:** its frames change, so the arm is re-certified on the new versions and the trade-off re-run; the measurement above says the arm moves slightly away from the reference, not toward it.
- **Scene version:** JWST v3 and Roman v4, re-pinned by every consumer.
- **Gate:** the same check, which the detail maps pass.

### 4.3 Option C: Strip The Library's Normal Connections

- **What it does:** removes the 37 normal-input connections from the unbound Model A library.
- **Rasterized arm:** unchanged, since nothing binds the library.
- **Scene version:** a new JWST version for a change no render shows.
- **Gate:** the check is still needed to stop the defect returning.

### 4.4 Option D: Convert The Library's Bump Maps To Normal Maps

- **What it does:** replaces height and reflection maps on normal inputs with converted tangent-space normal maps.
- **State on v2:** already done; the six textures v2's library reads are converted normal maps.
- **Scene version and gate:** none beyond Option A's check.

## 5. Recommendation

Our recommendation is Option A. The defect OI-16 was raised on is gone from the current versions, since v2's library reads converted normal maps and nothing binds it. Carrying the detail normals into the preview variant moves every preview lane away from the reference on the classes they dress, while forcing a new version of both scenes and a re-certification of the arm. The gate check is the part of OI-16 that still protects future releases. If a later scene version is published for other reasons, stripping the unbound library's connections (Option C) can ride along at no measurement cost.

## 6. Evidence

- **JWST v2 trade-off run of record:** `/data/groups/digital_twin/records/runs/render_fidelity_regression/raster_tradeoff_v1__20260929T171257Z__apmc5__6fff88/attempt/outputs/runs/20260929T211522Z_raster_tradeoff_v1_full/reports/detail_normals.csv`, `normal_inputs_equality.csv` and `tradeoff.csv`, with the figure `figures/detail_normals.png` and its sidecar; proof set `docs/notebooks/raster_tradeoff_v1_full_6fff88`.
- **Storm launch variation:** `outputs/diagnostics/storm_repeat/sunshield_backlit/storm_repeat.json` in the same record, from `research/studies/render_fidelity_regression/analysis/storm_repeat_diagnostic.py` (job 8492).
- **Bindings, detail maps and library textures:** read from the releases at `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda` and `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v3/roman_inspect_scene_v3.usda` with `materialvariant.detail_normal_maps` and `materialvariant.connected_normal_inputs`.
- **Open item:** OI-16 in `docs/reports/open_items.md`.
