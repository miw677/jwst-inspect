"""Transport camera roll continuously along the existing clearance route."""

import numpy as np

from .common import knob
from .frames import look_rotation, rotation_quaternion, unit


def transported_rotation(rotation, forward):
    rotation = np.asarray(rotation, dtype=float)
    forward = unit(forward)
    previous = -rotation[:, 2]
    axis = np.cross(previous, forward)
    sine = float(np.linalg.norm(axis))
    cosine = float(np.clip(np.dot(previous, forward), -1.0, 1.0))
    if sine > knob("OBS_CAMERA_TRANSPORT_TOL", 1e-12):
        axis /= sine
        up = rotation[:, 1] * cosine + np.cross(axis, rotation[:, 1]) * sine + axis * np.dot(axis, rotation[:, 1]) * (1 - cosine)
    else:
        up = rotation[:, 1]
    right = unit(np.cross(forward, up))
    return np.column_stack((right, np.cross(right, forward), -forward))


def inverse_follow_pose(eye, target, rotation, source_origin, display_origin, follow_rotation):
    """Map a displayed camera into a new authoritative follow frame without changing its visible pose."""
    source_origin, display_origin = np.asarray(source_origin), np.asarray(display_origin)
    inverse = np.asarray(follow_rotation).T
    return (
        source_origin + inverse @ (np.asarray(eye) - display_origin),
        source_origin + inverse @ (np.asarray(target) - display_origin),
        inverse @ np.asarray(rotation),
    )


def quaternion_blend(first, last, fraction):
    first, last = np.asarray(first), np.asarray(last)
    dot = float(np.dot(first, last))
    if dot < 0:
        last, dot = -last, -dot
    if 1 - dot <= knob("OBS_CAMERA_QUATERNION_BLEND_TOL", 1e-10):
        quaternion = unit((1 - fraction) * first + fraction * last)
    else:
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        quaternion = (np.sin((1 - fraction) * angle) * first + np.sin(fraction * angle) * last) / np.sin(angle)
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class CameraOrientation:
    def __init__(self, route, target0, target1, initial_rotation, final_up):
        count = knob("OBS_CAMERA_ORIENTATION_SAMPLES", 129)
        if count < 3:
            raise ValueError("camera orientation requires at least three samples")
        self.fractions = np.unique(np.r_[np.linspace(0.0, 1.0, count), route.knots])
        rotation = np.asarray(initial_rotation, dtype=float).copy()
        self.rotations = []
        target0, target1 = np.asarray(target0), np.asarray(target1)
        for fraction in self.fractions:
            target = (1 - fraction) * target0 + fraction * target1
            rotation = transported_rotation(rotation, target - route.position(fraction))
            self.rotations.append(rotation)
        final = look_rotation(route.end, target1, final_up, previous_rotation=rotation)
        forward = -rotation[:, 2]
        self.twist = float(np.arctan2(np.dot(forward, np.cross(rotation[:, 1], final[:, 1])), np.dot(rotation[:, 1], final[:, 1])))
        self.rotations = np.asarray(self.rotations)
        self.quaternions = np.asarray([rotation_quaternion(value) for value in self.rotations])

    def position(self, eye, target, fraction):
        fraction = float(np.clip(fraction, 0.0, 1.0))
        index = min(int(np.searchsorted(self.fractions, fraction, side="right") - 1), len(self.fractions) - 2)
        lo, hi = self.fractions[index : index + 2]
        reference = quaternion_blend(self.quaternions[index], self.quaternions[index + 1], (fraction - lo) / (hi - lo))
        forward = unit(np.asarray(target) - eye)
        rotation = transported_rotation(reference, forward)
        twist = self.twist * fraction
        up = rotation[:, 1] * np.cos(twist) + np.cross(forward, rotation[:, 1]) * np.sin(twist)
        right = unit(np.cross(forward, up))
        return np.column_stack((right, np.cross(right, forward), -forward))

    def transport(self, rotation):
        self.rotations = np.asarray(rotation) @ self.rotations
        self.quaternions = np.asarray([rotation_quaternion(value) for value in self.rotations])
