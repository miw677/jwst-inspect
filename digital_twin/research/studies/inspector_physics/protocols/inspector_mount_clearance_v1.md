# Inspector Mount Clearance Protocol V1

We check that no declared sensor mount on the published inspector lies inside the vehicle's geometry and that the vehicle does not block the field of view of any mount, which is the G1-08 acceptance item that no other run of the candidate 10 acceptance covers.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The mount rule of the published inspector places every camera mount at the front of its lens baffle plus the entrance-pupil clearance, so each mount sees open space along its boresight and across its field of view, and the vehicle's own exterior does not enclose it.

## 2. Conditions

- **Geometry:** every visible mesh of the published `inspector_microsat_v2.usd`, composed with instance proxies, triangulated and transformed to the body frame, which is the stage's root frame.
- **Mounts:** the two published camera mounts in `inspector_spec.yaml#camera.mounts` and the thermal mount in `interface/v2/inspector_spec_v1_1.yaml#mounts.thermal_camera`, each with its position, optical axis and up vector in the body frame.
- **Device:** one CUDA device inside a Slurm allocation; NVIDIA Warp builds one BVH over the full triangle set and answers every query on it.

## 3. Metrics

- **Enclosure:** the fraction of Fibonacci-sphere directions from the mount that escape the vehicle without a hit. The exterior meshes are open shells, since the lens apertures cut through the bus, so a generalized winding number is not a valid inside test; it is recorded as a diagnostic beside the prim of the nearest surface.
- **Boresight:** the first-hit distance along the optical axis.
- **Field of view:** the fraction of a square grid of rays spanning the published horizontal and vertical field of view that hits the vehicle, with the nearest hit and the prims hit.

## 4. Acceptance

- **MC-01:** no mount is enclosed; some sphere direction escapes.
- **MC-02:** every boresight escapes the vehicle.
- **MC-03:** the vehicle blocks at most `DT_MOUNT_FOV_BLOCKED_MAX` of any mount's field of view.

## 5. Evidence

- The attempt's `outputs/mount_clearance.json` and `outputs/mount_clearance.csv`, the Slurm log and the accounting record of the job, sealed under `records/runs/inspector_physics/<attempt_id>/`.
