#!/usr/bin/env python3
"""W29: the rotation angle was measured through an arc cosine at its worst-conditioned point.

The angle between two orientations was taken as `2 acos(|q0 . q1|)`. For the angles this step measures, about
5.2e-3 rad, the dot product sits at 1 - 3.3e-6, where `acos` turns one float32 step into 4.6e-5 rad of angle:
0.9 percent of the quantity being measured. The tensor API returns float32, so the measurement carried a
0.9-percent-per-ULP noise floor and the run measured 0.02, 1.06 and 1.48 percent deviations from the closed form
on the three axes, all of them inside two ULPs of nothing.

Two things say the deviation was the arc cosine rather than the body. The angular velocity direction moved
0.0008 degrees inside the y push, which cannot bend a path by one percent. And the measured angle came out
*longer* than the path length of the angular velocity that produced it, which no rotation can do: a geodesic is
the shortest path between two orientations, never a longer one.

The angle is now taken from the vector part of the relative quaternion through `atan2`, which is conditioned the
other way round: the quantity it divides by is `sin(angle/2)`, the thing that is small, rather than `1 - cos` of
it. The float32 storage is unchanged and is now the only quantization left, at about 2e-5 relative rather than
9e-3.

The tolerance is deliberately left where it is by this module. It was set to cover a measurement error this
change removes, so the honest number for it is the one the conditioned measurement produces, and that number
does not exist yet. W30 sets it from the measurement.
"""
TURN_OLD = '''def quaternion_matrix(quaternion):'''

TURN_NEW = '''def turn(q0, q1):
    """Geodesic angle between two orientations, taken where the measurement is conditioned.

    The obvious form, 2 acos(|q0 . q1|), divides the error in the dot product by sin(angle/2), so at the 5e-3 rad
    angles this step measures one float32 step in the dot product is 4.6e-5 rad of angle and the measurement has
    a noise floor near one percent of itself. This form composes the relative quaternion and reads the angle off
    its vector part, whose magnitude is sin(angle/2): the small quantity is measured directly instead of being
    recovered from the second-order dent it makes in a cosine near one.
    """
    w0, v0 = float(q0[0]), np.asarray(q0[1:], dtype=np.float64)
    w1, v1 = float(q1[0]), np.asarray(q1[1:], dtype=np.float64)
    relative_w = w1 * w0 + float(v1 @ v0)
    relative_v = w0 * v1 - w1 * v0 - np.cross(v1, v0)
    return 2.0 * math.atan2(float(np.linalg.norm(relative_v)), abs(relative_w))


def quaternion_matrix(quaternion):'''

POSE_OLD = '''            "rotation_rad": 2.0 * math.acos(min(1.0, abs(float(np.dot(orientation, reference[1])))))}'''

POSE_NEW = '''            "rotation_rad": turn(orientation, reference[1])}'''

ANGLE_OLD = '''        angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))'''

ANGLE_NEW = '''        angle = turn(q0, q1)'''

TOL_OLD = '''PHYSICS_ROTATION_TOL = knob("PHYSICS_ROTATION_TOL", 0.02, float, units="fraction", source_note="tolerance on the rotation angle a torque push produces, held separately and looser than the rate bar because PhysX integrates orientation differently than it integrates position: the angle lands on the continuum half-alpha-t-squared (measured 6.8e-4 to 5.8e-3 across the three axes) rather than on the (1 + 1/n) form that position obeys to 7e-8. The residual grows with the axis' free precession inside the push window, which is a property of Euler's equations rather than of the asset")'''

TOL_NEW = '''PHYSICS_ROTATION_TOL = knob("PHYSICS_ROTATION_TOL", 0.02, float, units="fraction", source_note="tolerance on the rotation angle a torque push produces. Orientation is integrated the way position is, on the (1 + 1/n) fixed-step form, which is what the angle is compared against: the earlier claim that it lands on the continuum form was an artefact of how the angle was measured. It is held separately from the rate bar for two reasons that are both measured rather than assumed. The angle is a geodesic between two orientations while the reference is the integral of a scalar rate, and those coincide only while the angular velocity keeps its direction, which it does not exactly: the torque is applied about a world axis through a tensor that is not diagonal in world axes, and the direction moved is reported per row beside the path length it travelled. And the angle is read out of float32 orientations, which at 5e-3 rad quantizes it near 2e-5 relative even taken through the well-conditioned form. This value still covers the arc-cosine noise floor that W29 removed, and is due to come down to what the conditioned measurement supports")'''


def apply(nbk):
    nbk.sub(TURN_OLD, TURN_NEW)
    nbk.sub(POSE_OLD, POSE_NEW)
    nbk.sub(ANGLE_OLD, ANGLE_NEW)
    nbk.sub(TOL_OLD, TOL_NEW)
