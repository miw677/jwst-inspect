# Inspection Scene

`simple_scene.usd` is the single local scene asset. It is a binary OpenUSD
Crate, matching the container format used by Group 1. It contains a
simple target, a cube inspector, collision geometry, PhysX rigid-body metadata,
an inspection camera, an overview camera, safety guides, and lights.

The inspection camera is rigidly attached to the Inspector. The external
overview camera is reframed at runtime from the selected scene's target centre
and outer range so WebRTC shows the complete inspection volume.

The safety guides are three-dimensional wireframes: a red keep-out sphere and
a green standoff sphere, each drawn as three orthogonal great circles so the
target remains visible. The controlled runtime also draws a bounded blue trail
from the Inspector's sampled world-space positions; the static USD deliberately
contains no prerecorded trajectory.

During a controlled run, the environment also creates a live camera boresight
curve in the in-memory USD stage. It is orange while misaligned and green when
the pointing error is within tolerance. The static `simple_scene.usd` stays
unchanged, so the same runtime visual works with both the simple and Group 1
scene sources.

The scene deliberately has no baked animation. Open it by itself to inspect or
edit the model in Isaac Sim, but run it through
`autonomous/run_autonomous.py` when you want motion. The Python runner binds
`/World/envs/env_0/Inspector`, calls the scripted controller, applies real
world-frame force and torque through PhysX, and records mission telemetry.

The local target is the default. On the workstation,
`--scene-source group1` loads Group 1's complete published scene while this
file supplies only Group 3's inspector and overview camera. The adapter reads
Group 1's authored safety-zone radii and applies them to the same mission,
controller, and evaluation pipeline. The older `--target-usd` option remains
available only for a true target-only replacement in the simple scene.
