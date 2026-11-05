# Scene Derived Release Protocol V1

The published JWST v2 and Roman v4 releases author their MDL detail normal maps with no colour space, and RTX decodes an untagged eight-bit map as sRGB, which bends every detail normal. This protocol fixes how a corrected release is derived from a published version without rebuilding it, and how the derivation proves it changed nothing else.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

Tagging raw every MDL normal-map asset input that carries no colour space, and nothing else, yields a release that composes the same prims as its source, keeps every geometry buffer of every validation view, and changes the path tracer's frames only where a detail normal map is seen.

## 2. Conditions

- **Source.** A published version under `/data/shared/assets`, pinned by its `PUBLICATION_MANIFEST.csv` sha256. A rebuild at main is ruled out because the pipeline has moved since both releases were built (D-apmc5-702).
- **Edit.** Each untagged input gains `colorSpace = "raw"` on its own attribute line in the text layer that authors it; a binary layer takes the same metadata through Sdf. Every other file is copied byte for byte, the root layer under the new release name.
- **Rebind edit.** With `SDR_CORRECTION=rebind`, a correction file under `config/targets/<target>/` names, as data, the bindings to retarget: a semantic class, the source-model components the prims come from, the material they are bound to and the material they take, with the evidence for the change. Each selected binding is retargeted in the package layer that authors it, keeping the list form; nothing else is edited.
- **Proof.** Each edited layer, with the added tags cleared or the retargeted bindings restored, must export to exactly the source layer's text; the derived stage must compose with no errors and the same prims as the source, with no untagged normal-map input left or every selected binding resolving to its new material.
- **Validation renders.** Every view of every lighting preset the source rendered is replayed from its sidecar alone (camera, sample count, exposure, denoiser) on the derived release and on the source release, with one capture code at the request's commit, so the two frame sets differ by the tags alone. The source's own frames are compared with its replay to show what the capture code itself moved.
- **Acceptance inherited.** The source's `acceptance_report.json` is carried unchanged; the derivation record names it as the gate it inherits, since geometry, labels, zones and physics are the source's bytes.

## 3. Metrics

- **Tag effect:** the mean absolute difference in eight-bit levels between the derived and the replayed source frame of a view, its largest pixel difference, and the share of pixels whose largest channel moved more than `SDR_CHANGED_LEVEL`.
- **Replay spread:** the same statistics between the replayed source frame and the published frame.
- **Geometry:** the largest absolute difference in metres between the derived and replayed distance buffers over pixels finite in both.

## 4. Acceptance

- **Bytes:** every edited layer passes the proof, and the derived stage composes with 0 errors and the source's prims.
- **Geometry:** the distance buffers of every view agree to within the replay's own repeatability; a difference there means the edit reached geometry, and refuses the release.
- **Effect:** the tag effect is reported per view; it is the correction, not a tolerance, and is read beside the replay spread.

## 5. Evidence

`outputs/derive.json` records every tagged input with its layer's source and derived sha256. `outputs/reports/compare.csv` holds one row per view, and `outputs/package/<release>/DERIVATION.json` carries the summary into the release.

## 6. Revisions

- **v1, 2026-10-25:** first version, for JWST v3 and Roman v5 (D-apmc5-699, D-apmc5-702).
- **v1.1, 2026-10-28:** the rebind correction, for JWST v4, whose primary-mirror frill and centre wrap take black Kapton MLI where NASA Model A carried silver MLI; a source whose validation sidecars carry no variant is read through the preset wrapper stage each sidecar names.
