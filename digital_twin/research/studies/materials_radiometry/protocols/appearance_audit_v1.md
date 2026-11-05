# Appearance Audit Protocol V1

A telescope rebuilt from an outreach model inherits that model's shortcuts: coincident surfaces, reflection maps wired into normals, artist colours that stand in for coatings, UVs that were never meant to be read. An inspector trained on such a scene learns those artifacts as the healthy appearance, and a real defect then has to look different from an artifact to be found. This protocol measures every such artifact in a composed release, per prim, and ties each visible one to the pixels it occupies in the release's own validation renders, so the corrected release can be shown to carry none.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

The published JWST v1.1 and Roman v0.2 releases carry reconstruction artifacts that are measurable from the composed stage alone (material bindings, shader inputs, texture content, mesh attributes and bounds) and that account for the visible defects in their validation renders; a release rebuilt under the target's appearance specification carries none of them.

## 2. Conditions

- **Release under audit:** one composed release root, read only, named by `AUDIT_STAGE`; the default is the target's current published version, pinned by its `versions/` path.
- **Specification:** the target's schema-2 `appearance_spec.yaml`, validated against its sources before the audit reads its bindings; the expected family of a mesh is the binding of its semantic class and the source shading group its own reference arc resolves to.
- **Rules:** each rule and its limit is a knob of this experiment's layer. A normal map is decoded as a tangent-space map; a grayscale map, or one whose decoded normals point below the surface over more than the limit, is invalid. Two meshes, one of them optical, whose footprints overlap above the IoU floor and whose faces share a plane along their thin axis within the tolerance, are coincident. Faceting is measured only on the mirror classes, as authored normals that depart from the vertex normal on smoothly curved regions.
- **Attribution:** pixels per flagged prim come from the instance label files of the release's retained validation renders; crops and overlays come from the instance buffers.
- **Evidence photographs:** the reference photographs the specification cites are shown beside the renders they bear on; they are appearance evidence and set no number.

## 3. Metrics

- **Findings:** count per kind (unbound, unlabelled, placeholder material, specification mismatch, invalid normal map, missing or blown-up UVs, coincident optical surface, unsupported tint, faceted optical face) and per class.
- **Materials:** per bound material its root, grounding, colour, hue and saturation, roughness, metallic and normal maps with their checks.
- **Pairs:** every coincident pair with its axis, plane gap and footprint IoU.
- **Attribution:** pixels and image fraction of every flagged prim in every retained view.
- **Integrity verdict:** zero findings of every kind is a clean release; any finding is reported with its prim, class, material and evidence, and this verdict is the result, not an acceptance condition.

## 4. Acceptance

- **AA-01:** the release composes and every renderable mesh and material subset in the audited classes is audited, with none skipped.
- **AA-02:** the rule fixtures behave in the run: a grayscale height map is refused and a flat tangent-space normal map is accepted; a shared plane is detected and a recessed one is not.
- **AA-03:** every finding kind the audit reports is shown with at least one image or table in the notebook.
- **AA-04:** the inventory (findings, prims, materials, pairs, attribution and the summary) is written and registered in the run manifest with its sha256.
- **AA-05:** the appearance specification validates against its declared sources with no problem.

## 5. Evidence

The run writes the inventory tables, the summary JSON, the attributed defect figures, the family evidence figures and the executed notebook proof set. The baseline runs on v1.1 and v0.2 are the before evidence the corrected releases are compared with; the same stage on a corrected candidate is its after evidence.

## 6. Revisions

- **v1, 2026-09-27:** first version.
