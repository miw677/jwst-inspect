# G1-12S Anomaly Variants Protocol V2

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

One code path, driven only by a target's G1-24 fault registry, authors the three visual damage classes at every severity band on any published target, and its matched captures label each one as visible, occluded or below resolution from measured buffers. JWST and Roman run the same notebook with different configuration.

## 2. Conditions

- **Inputs:** the target registry, which pins its scene by deliverable and version; the run refuses a scene whose published current version differs from the pin. The shared truth schema, the inspector footprint table and the published lighting presets of the pinned scene.
- **Families:** each registry family names a cross-target `family_class` (`blanket_loss`, `membrane_or_panel_tear`, `micrometeoroid_crater`), a site selector by semantic class and material family, and the reference view and lighting preset its sites and captures use.
- **Geometry:** a blanket loss turns a seeded connected face patch into holes. A crater or tear replaces a connected patch of same-material source faces with one conforming mesh grown until its inscribed radius covers the footprint, so no band is limited by one source face. Every size, depth, width and lift is a design assumption inside the registry band.
- **Sites:** seed faces face the reference camera, are seen in frame, unoccluded and lit in its published buffers, and lie clear of mesh borders, holes, material changes and creases by the required patch radius. A blanket loss removes every layer of the blanket along the reference camera's line of sight: each ray through the patch peels the faces of that blanket it crosses, and the loss is kept only when at least the configured share of rays then meets another material or open space without being blocked. Removing one layer of a layered blanket only reveals the next layer, which changes the instance buffer without changing what the camera sees.
- **Execution:** one Slurm job per target and band runs the percent-format notebook built with `jwst-nb` inside its allocation; Kit captures run as steps of that allocation.

## 3. Metrics

- **Composition:** the root layer resolves the pinned scene and exposes healthy plus one selection per family on `/World`.
- **Labels:** every source semantic class is unchanged under every selection; replacement geometry carries the class of the surface it replaces and separate anomaly-family metadata.
- **Truth:** records validate against `config/common/anomaly_truth_v2.schema.json`, bind registry and stage digests, name the truth-only field and carry the achieved band and the measured patch radius.
- **Capture:** each pair matches camera, lighting, exposure, resolution and samples per pixel; families sharing a lighting preset share one launch with that preset's Kit contract and exposure. The renderer-response probe runs on the preset's published reference view, where that exposure was set, and captures record their stage relative to the capture folder.
- **Detection:** a visible label requires damage-mask pixels whose healthy-to-damaged change exceeds the same-prim surround quantile at a fraction above chance; below-resolution and occluded states are never observable positives.

## 4. Acceptance

- Each family lands in the requested band.
- Each family's close-up is in frame at a resolvable footprint, and is an observable positive only where its RGB contrast is measured; a resolvable close-up without contrast is labelled unresolved and reported, not hidden. Each below-resolution control is below resolution.
- The occlusion control is occluded wherever a published preset viewpoint sees the site through other geometry; a family with no such viewpoint is reported in the handoff, not hidden.
- An occlusion control must remain at or above the resolvable-pixel threshold while the blocker stays in front of the damage site; if no such camera pose exists, report the control missing rather than label an under-resolved pair as occluded.
- The handoff names the target, band, truth index, capture reports and the truth-only restriction with package-relative paths.

## 5. Evidence

- **Attempt:** allocate with `tools/allocate_attempt.py --study semantics_zones_anomalies --experiment g1_12s_anomaly_variants_v2`; every output stays under the attempt's `outputs/`.
- **Proof:** the executed notebook with its HTML and PDF exports, the truth index, capture reports, visibility acceptance and handoff, sealed under `records/runs/semantics_zones_anomalies/`.

## 6. Handoff

The G1-24 pack notebook consumes the sealed records of every target and band and publishes them in the fault pack. Recipients report problems as issues against the published version; no sign-off completes the handoff.
