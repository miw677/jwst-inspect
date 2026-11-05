# Sim To Real Gap Analysis Protocol V1

We measure how far a path-traced render of the published JWST scene sits from a real clean-room photograph of the telescope in the feature space of an ImageNet ResNet-50, first under the release lighting and then under the clean-room lighting that a seeded search finds closest, so the residual distance is a stated property of the twin rather than an impression.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

With the camera matched to the photograph and only lighting free, a diagnostic clean-room light rig closes a measurable share of the embedding distance between the release render and the photograph, and the distance that remains is the appearance gap that lighting cannot explain (geometry, materials, ground-support equipment and room content).

## 2. Conditions

- **Photograph:** one reference photograph, read from `S2R_PHOTO` with its sha256 and byte count recorded and refused unless the sha256 matches `S2R_PHOTO_SHA256`; its source URL and retrieval time are read from the raw manifest row that ingested it; its EXIF focal length, focal-plane resolution, exposure time, f-number and ISO set the render camera's intrinsics and exposure, so neither is fitted.
- **Scene:** the current `jwst_inspect_scene` version, composed under a wrapper stage that hides the top-level components whose semantic class is listed in `S2R_HIDE_CLASSES`, because the photograph shows the telescope element in ground test without the spacecraft element; the list is a knob and every hidden prim is printed.
- **Camera fit:** the photograph's gold mirror silhouette (hue, saturation and value band, closed across the support struts and hole-filled) against the union of the projected convex hulls of the primary mirror segments, maximising intersection over union with seeded multi-start simplex searches over azimuth, elevation, roll, distance and two look-at offsets. The fitted view is then rendered and its primary-mirror semantic silhouette is scored against the same photograph mask.
- **Lighting:** a variant per candidate on `/World` that switches the release sun and star dome off and authors a uniform clean-room dome with intensity and colour temperature; the default `uniform` rig (`S2R_LIGHTING_RIG`) stops there because the clean-room photographs are evenly lit, and the `dome_key` rig adds one soft distant key light with intensity, colour temperature, direction and angular size; bounds are knobs. Under the uniform rig the dome intensity acts as exposure and the embedding distance is nearly flat across it, so by default (`S2R_DOME_EXPOSURE=photo_match`) it is fixed before the search: a ladder of intensities is rendered, and the intensity whose median mirror luma inside the photograph mask matches the photograph's is interpolated and confirmed within a tolerance (S2R-07); the search then varies colour temperature only. A diagnostic sweep (`S2R_DOME_SWEEP_OFFSETS`) re-renders the best lighting at log10 offsets around its dome intensity, everything else held, and reports mirror luma, colour ratios, clipping and embedding distance per render; it changes neither the best lighting nor the gold search. The release preset is rendered from the same camera at its own validated exposure, converted to the photograph's ISO and f-number.
- **Search:** a cross-entropy method in the unit cube of the lighting bounds, seeded from the project seed and the generation index; every generation renders its population in one Kit launch per worker and the current mean as its first candidate.
- **Gold material:** with the lighting fixed at the best candidate, a second cross-entropy search varies the gold coating's shader inputs (brightness, green and blue ratios to red, roughness, metallic) from the measured values, each candidate a variant of the material's own `materialModel` set selected per view; the composed shader is checked on the host before any render. A neutral (white) mirror and the measured gold are first rendered under the best lighting, so the coating ratios the renderer applied are read against the authored ones and the ratios the photograph implies. By default (`S2R_GOLD_COLOUR=photo_match`) the green and blue ratios are then fixed photometrically, interpolated from a ladder until the mirror's mean G/R and B/R inside the photograph mask match the photograph's, and the brightness the same way against the median mirror luma (S2R-08); the search then varies roughness and metallic only, and generation zero also renders the measured gold. `search` leaves colour to the search. The tuned values are an appearance fit, not optical constants, and the material library is not changed.
- **Embedding:** the pooled 2048-dimensional output of the pinned ResNet-50 (`programs.embed_views`, ImageNet normalisation, short side resized), one ledger record per batch.

## 3. Metrics

- **Fit quality:** projected and rendered silhouette IoU against the photograph mask.
- **Embedding distance:** cosine distance between the photograph and each render; L2 distance recorded beside it.
- **Noise floor:** cosine distance between two renders of the same candidate in one launch.
- **Colour distance:** the CIELAB a*b* distance between the photograph's and each render's mean mirror colour inside the photograph mask, lightness excluded, recorded for every candidate. Both searches rank candidates by a score: the cosine distance plus `S2R_COLOUR_WEIGHT` times the colour distance, each divided by its value at the search's first mean candidate; the default weight 0 ranks by cosine alone. The Spearman rank correlation of cosine and colour distance within each search is reported.
- **Colour region:** `S2R_COLOUR_REGION` sets the pixels mirror colour and luma are read over, for the colour distance, the dome match and the gold match alike. `outline` (default) takes every pixel inside the photograph's closed mirror outline, so the photograph's struts, instrument enclosure and blanket edges count toward its colour while the render shows its own parts elsewhere. `gold_pixels` takes the photograph's gold-band pixels and each render's mirror-segment pixels inside the outline, both eroded by `S2R_COLOUR_ERODE_PX`, so each side is read over coating only. A lighting source or gold reference run must use the same region.
- **Gold embedding fill:** `S2R_GOLD_EMBED_FILL=artifacts` embeds the gold candidates and the photograph over the embedding region less every pixel that is not gold in the photograph or not mirror segment in the measured-gold render, filled with the normalisation mean as the background is; one mask serves both sides. The gold search ranks by that distance and records the unfilled distance of every candidate beside it. The lighting search is unchanged. `none` (default) keeps the embedding region.
- **Gap closed:** the release distance minus the best searched distance, against the noise floor.
- **Material gap closed:** the gold search's start distance (the measured gold, or the colour-matched gold under `photo_match`) minus the best tuned-gold distance, against the largest of three measured spreads: the gold phase's repeat in one launch, the lighting phase's repeat, and the measured gold under the best lighting against the same lit candidate from the lighting search, rendered in another launch. The measured and matched golds are both reported.

## 4. Acceptance

- **S2R-01:** the photograph, scene and weights hashes are recorded, and the photograph and the weights match their pins.
- **S2R-02:** the rendered silhouette IoU meets `S2R_MIN_RENDER_IOU`.
- **S2R-03:** every candidate of every generation produced an RGB buffer and an embedding.
- **S2R-04:** the best searched distance lies below the release distance by more than the noise floor.
- **S2R-05:** the lighting and gold convergence figures, both best-match figures, the gold colour figure and the score-space figure are published with sidecars.
- **S2R-06:** the best tuned-gold distance lies below the gold search's start distance under the same lighting by more than the largest measured spread of section 3.
- **S2R-07:** with `S2R_DOME_EXPOSURE=photo_match`, the confirming render's median mirror luma lies within `S2R_DOME_MATCH_TOLERANCE` of the photograph's; absent under `search`.
- **S2R-08:** with `S2R_GOLD_COLOUR=photo_match`, the matched gold's confirming render has mean mirror G/R, B/R and median luma each within `S2R_GOLD_MATCH_TOLERANCE` of the photograph's; absent under `search`.

## 5. Evidence

- The run writes the camera fit table, the per-candidate search table, the embeddings and ledgers, the wrapper stages and lighting layers, both figures and the executed notebook proof set. A clean-room preset found here is diagnostic evidence for G1-04 and is never a mission lighting case.

## 6. Revisions

- **Gold material phase:** added after the first full run (job 23155) at the member's request, with S2R-06; the camera fits the outline alone because the photographed secondary mirror tower is folded (D-mmaciejewski-007).
- **Review of request 224:** the gold run's in-launch repeat floor was 1.3e-08 cosine, under which S2R-06 passes on any difference, so S2R-06 now uses the largest measured spread; the photograph is ingested under `/data/shared/raw/telescope_photos/jwst_clean_room/` with its Commons URL and refused against its pin. The runs of record judged S2R-06 against the in-launch repeat; the finding restates them against the new floor from their own tables.
- **Gold colour match and colour score:** added after the photometric dome match left the mirror too red and too blue at matched brightness (jobs 25218, 25220, 25221), with S2R-08, the colour source check and the colour distance (D-mmaciejewski-015).
