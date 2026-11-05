# Mission Frames Protocol V1

We calibrate each telescope's body frame from its own labeled geometry and cited masses: boresight and sunward axes from plane and axis fits to named component classes, the center of mass and inertia tensor from the published per-mesh masses, and a shield-shading occlusion sweep that certifies the cold side stays shaded from the finite sun disk across the science elongation window.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The published scene's massed, class-labeled meshes determine a right-handed body frame whose boresight and sunward axes match the documented spacecraft layout, whose derived dimensions agree with cited hardware sizes within tolerance, and whose structure fully shades the cold components from the finite sun disk at every elongation inside the mission window.

## 2. Conditions

- **Inputs:** the published JWST v1.1 and Roman v0.1 scene packages, whose `physics_v1.usda` layers carry `physics:mass` and `physics:componentClass` per mesh from the cited mass budgets; no geometry or mass value is invented.
- **Fits:** plane normals from area-weighted vertex covariance, barrel axes from the distinct covariance eigenvector, signs from named-class centroid geometry; every class selection is a knob, never a hardcoded path.
- **Mass model:** per-mesh mass spread over triangle areas as a thin shell for the center of mass and inertia tensor; the approximation is recorded on the artifact.
- **Sweep:** parallel-ray occlusion of the finite sun disk (center plus limb ring) against the whole massed triangle set, seeded area-weighted samples on the cold classes, elongation grid across each mission window.

## 3. Metrics

- **Mass closure:** summed mesh masses equal the cited budget total within its tolerance.
- **Frame validity:** the derived frame is orthonormal and right-handed, the boresight points from the mirror toward its secondary or away from the bus, the sunward axis points from the cold side toward the shield or array, and the raw sunward-boresight angle is recorded.
- **Dimension agreement:** the mirror-class extent matches the cited hardware dimension within the tolerance knob for each target.
- **Shading:** the unshaded cold-sample fraction is zero at every sweep elongation for each target.

## 4. Acceptance

- All metrics pass or the criterion reports blocked with the measured deficit; a miss is a finding, not a threshold change. The calibration artifact publishes only from a run whose sweep is fully shaded.

## 5. Evidence

- Terminal attempts are sealed under `records/runs/scene_reconstruction/<attempt_id>/`. The calibration artifacts `mission_frames_<target>.json` publish into the run and attempt interface trees and are promoted to `data/calibration/` on canonical main; `release_gate_v1` owns regenerating the scene packages' `coordinate_frames.md` from them at the next release.
