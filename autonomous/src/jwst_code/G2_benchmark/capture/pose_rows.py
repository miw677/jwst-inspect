"""Capture rows for poses that were never flown: a template capture's camera, optics, lights and lamp mounts placed at
new Inspector body poses, so the Raster (render_flight, randomize) and the RTX renderers (rtx_calibration's session)
render a viewpoint atlas exactly as they render a recorded flight.

A row keeps only what pose readers use (frame_pose, flight_poses, apply_pose_usd): the frame's ids, body pose, camera
mount and world matrix, optics and conventions, the lighting-state hash and every light's world matrix. Fixed lights
keep the template's matrices; lamps under the Inspector ride on the template's body mounts. Every row is read back
through frame_pose before it is returned, so a row that the renderers would refuse is never written.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from G2_benchmark.capture.pose_restore import body_matrix, frame_pose


def quaternion_xyzw(rotation) -> list[float]:
    """XYZW quaternion (w >= 0) of a body-to-world rotation in column-vector convention (v_world = R v_body)."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3) or not np.allclose(r @ r.T, np.eye(3), atol=1e-6) or np.linalg.det(r) <= 0:
        raise ValueError("A body rotation must be a proper 3x3 rotation matrix")
    trace = np.trace(r)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.asarray(q) / np.linalg.norm(q)
    return (q if q[3] >= 0 else -q).tolist()


def pose_rows(template_rows, positions_world_m, rotations, *, capture_run_id: str, atol: float = 1e-6) -> list[dict]:
    """One row per (stage-world body position, body-to-world rotation), frame ids 0..N-1, on the template's mounts."""
    template = template_rows[0]
    reference = frame_pose(template)
    camera_in_body = np.asarray(template["frame"]["camera_in_body_transform"], dtype=np.float64)
    fixed = {path: matrix for path, matrix in reference["lights"].items() if path not in reference["lamps_in_body"]}
    positions, rotations = np.asarray(positions_world_m, dtype=np.float64), np.asarray(rotations, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or rotations.shape != (len(positions), 3, 3):
        raise ValueError("Give (N, 3) positions and (N, 3, 3) rotations")
    rows = []
    for index, (position, rotation) in enumerate(zip(positions, rotations, strict=True)):
        pose = [*map(float, position), *quaternion_xyzw(rotation)]
        body = body_matrix(pose)
        if not np.allclose(body[:3, :3], rotation.T, atol=atol):
            raise ValueError(f"pose {index}: the quaternion does not reproduce the body rotation")
        frame = deepcopy(template["frame"])
        frame.update(frame_id=index, capture_run_id=capture_run_id, body_world_pose_xyzw_gt=pose,
                     camera_world_transform_gt=(camera_in_body @ body).tolist())
        lights = {path: np.asarray(matrix).tolist() for path, matrix in fixed.items()}
        lights.update({path: (mount @ body).tolist() for path, mount in reference["lamps_in_body"].items()})
        row = {"frame": frame, "lighting_state_sha256": template["lighting_state_sha256"],
               "light_world_transforms": lights}
        frame_pose(row, atol=atol)
        rows.append(row)
    return rows
