#!/usr/bin/env python3
"""W22: every Warp kernel lives in the archived kernels module, because a checkpointed cell body is exec'd.

The collider level-of-detail step declared its ray-cast kernel inline. That cell is guarded by
`%%step_checkpoint`, and the magic runs the body through `exec(compile(...))` so the body's source is never on
disk. Warp needs a kernel's source to build it and refuses outright: "Directly evaluating Warp code defined as a
string using exec() is not supported". The geometry audit already had the answer for its three kernels -- write
them to `src/warp_geometry.py`, import that file, and load the module onto the device -- and this kernel belongs
there for the same second reason: a kernel in a file is a kernel archived with the run that launched it.
"""
KERNEL_OLD = '''    duplicate_of[i] = lowest
    if lowest >= 0:
        wp.atomic_add(per_mesh, m, 1)
\'\'\''''

KERNEL_NEW = '''    duplicate_of[i] = lowest
    if lowest >= 0:
        wp.atomic_add(per_mesh, m, 1)


@wp.kernel
def ray_first_hit(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                  max_t: float, distance: wp.array(dtype=wp.float32), face: wp.array(dtype=wp.int32)):
    """First intersection of one ray with the render triangles: the distance and the triangle, or -1 for a miss.

    The collider level-of-detail study casts one seeded bundle against these triangles on the host side and the same
    bundle against the cooked colliders inside the container, and the difference between the two distances is the
    collider error in metres along a line of sight."""
    i = wp.tid()
    query = wp.mesh_query_ray(mesh, origins[i], directions[i], max_t)
    if query.result:
        distance[i] = query.t
        face[i] = query.face
    else:
        distance[i] = -1.0
        face[i] = -1
\'\'\''''

NOTE_OLD = '''atomic_write_text(warp_kernels_path, GEOMETRY_KERNELS_SCRIPT, producer="8.1 geometry audit", note="Warp kernels for the per-face, per-normal and per-point geometry audit")'''

NOTE_NEW = '''atomic_write_text(warp_kernels_path, GEOMETRY_KERNELS_SCRIPT, producer="8.1 geometry audit", note="Warp kernels for the per-face, per-normal and per-point geometry audit, plus the ray first-hit query the collider level-of-detail reference is measured with")'''

CALLSITE_OLD = '''@wp.kernel
def ray_first_hit(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                  max_t: float, distance: wp.array(dtype=wp.float32), face: wp.array(dtype=wp.int32)):
    """First intersection of one ray with the render triangles: the distance and the triangle, or -1 for a miss."""
    i = wp.tid()
    query = wp.mesh_query_ray(mesh, origins[i], directions[i], max_t)
    if query.result:
        distance[i] = query.t
        face[i] = query.face
    else:
        distance[i] = -1.0
        face[i] = -1

_t_rays = time.perf_counter()'''

CALLSITE_NEW = '''# The kernel this launches is in src/warp_geometry.py with the audit's three, not here: this cell is guarded by
# %%step_checkpoint, whose body is exec'd so that no step line is re-indented, and Warp cannot build a kernel whose
# source is not in a file it can read.
_t_rays = time.perf_counter()'''

LAUNCH_OLD = '''wp.launch(ray_first_hit, dim=int(PHYSICS_LOD_RAYS), device=warp_device,'''

LAUNCH_NEW = '''wp.launch(warp_geometry_mod.ray_first_hit, dim=int(PHYSICS_LOD_RAYS), device=warp_device,'''


def apply(nbk):
    nbk.sub(KERNEL_OLD, KERNEL_NEW)
    nbk.sub(NOTE_OLD, NOTE_NEW)
    nbk.sub(CALLSITE_OLD, CALLSITE_NEW)
    nbk.sub(LAUNCH_OLD, LAUNCH_NEW)
