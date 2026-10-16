"""Explicit Stage 1 Warp traversal of the shared float64 visibility BVH.

One device thread tests one finite ray. The original tree, two-sided intersection tolerances and endpoint
exclusion are retained; storage is O(nodes + triangles + rays), never rays times triangles.
Import this optional native dependency only when the tensor survey backend is requested.
"""
import numpy as np
import torch
import warp as wp


@wp.kernel
def _clear_segments(
    origins: wp.array(dtype=wp.vec3d), targets: wp.array(dtype=wp.vec3d),
    eligible: wp.array2d(dtype=wp.bool), low: wp.array(dtype=wp.vec3d), high: wp.array(dtype=wp.vec3d),
    escapes: wp.array(dtype=wp.int32), starts: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    vertices: wp.array(dtype=wp.vec3d), result: wp.array2d(dtype=wp.bool),
):
    env, sample = wp.tid()
    result[env, sample] = False
    if eligible[env, sample]:
        origin = origins[env]
        delta = targets[sample] - origin
        length = wp.length(delta)
        if length > wp.float64(1.0e-5):
            direction = delta / length
            node = int(0)
            clear = bool(True)
            while node < escapes.shape[0] and clear:
                near = wp.float64(0.0)
                far = length - wp.float64(1.0e-5)
                inside = bool(True)
                for axis in range(3):
                    if wp.abs(direction[axis]) <= wp.float64(1.0e-14):
                        if origin[axis] < low[node][axis] or origin[axis] > high[node][axis]:
                            inside = False
                    else:
                        a = (low[node][axis] - origin[axis]) / direction[axis]
                        b = (high[node][axis] - origin[axis]) / direction[axis]
                        near = wp.max(near, wp.min(a, b))
                        far = wp.min(far, wp.max(a, b))
                if not inside or near > far:
                    node = escapes[node]
                else:
                    for face in range(starts[node], starts[node] + counts[node]):
                        v0 = vertices[3 * face]
                        edge1 = vertices[3 * face + 1] - v0
                        edge2 = vertices[3 * face + 2] - v0
                        cross = wp.cross(direction, edge2)
                        det = wp.dot(edge1, cross)
                        if wp.abs(det) > wp.float64(1.0e-12):
                            offset = origin - v0
                            inv = wp.float64(1.0) / det
                            u = wp.dot(offset, cross) * inv
                            q = wp.cross(offset, edge1)
                            v = wp.dot(q, direction) * inv
                            distance = wp.dot(edge2, q) * inv
                            if (u >= wp.float64(-1.0e-9) and v >= wp.float64(-1.0e-9)
                                    and u + v <= wp.float64(1.0 + 1.0e-9)
                                    and distance > wp.float64(1.0e-5)
                                    and distance < length - wp.float64(1.0e-5)):
                                clear = False
                    node += 1
            result[env, sample] = clear


class TensorTriangleVisibility:
    """Upload the already-built CPU BVH once; subsequent ray queries stay on the supplied device."""

    def __init__(self, visibility, device):
        self.device = torch.device(device)
        nodes = visibility.nodes
        escapes = np.empty(len(nodes), dtype=np.int32)
        starts = np.zeros(len(nodes), dtype=np.int32)
        counts = np.zeros(len(nodes), dtype=np.int32)
        faces = []

        def flatten(index):
            _, _, left, right = nodes[index]
            if right is None:
                starts[index], counts[index] = len(faces), len(left)
                faces.extend(left)
                end = index + 1
            else:
                flatten(left)
                end = flatten(right)
            escapes[index] = end
            return end

        flatten(0)
        wp.init()
        self.arrays = [wp.array(np.asarray([n[0] for n in nodes]), dtype=wp.vec3d, device=str(device)),
                       wp.array(np.asarray([n[1] for n in nodes]), dtype=wp.vec3d, device=str(device)),
                       wp.array(escapes, dtype=wp.int32, device=str(device)),
                       wp.array(starts, dtype=wp.int32, device=str(device)),
                       wp.array(counts, dtype=wp.int32, device=str(device)),
                       wp.array(visibility.triangles[faces].reshape(-1, 3), dtype=wp.vec3d, device=str(device))]

    def clear(self, origins, targets, eligible):
        """Return (N, P) flags for N origins and P fixed targets on the current Torch stream."""
        origins, targets = origins.double().contiguous(), targets.double().contiguous()
        eligible = eligible.contiguous()
        result = torch.empty_like(eligible)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(_clear_segments, dim=tuple(eligible.shape), inputs=[
            wp.from_torch(origins, dtype=wp.vec3d), wp.from_torch(targets, dtype=wp.vec3d),
            wp.from_torch(eligible), *self.arrays, wp.from_torch(result)], device=str(self.device), stream=stream)
        return result
