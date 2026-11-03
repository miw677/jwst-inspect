"""Bounded demonstrator control; ideal state, no camera navigation claim."""
import math
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-10:
        raise ValueError('Undefined direction')
    return v / n


def matrix_quaternion(r):
    """All-angle matrix to scalar-first quaternion, including half turns."""
    r = np.asarray(r)
    values = np.array([1 + np.trace(r), 1 + 2*r[0, 0]-np.trace(r),
                       1 + 2*r[1, 1]-np.trace(r), 1 + 2*r[2, 2]-np.trace(r)])
    i = int(np.argmax(values)); s = 2*math.sqrt(max(values[i], 0))
    if i == 0:
        q = [s/4, (r[2, 1]-r[1, 2])/s, (r[0, 2]-r[2, 0])/s, (r[1, 0]-r[0, 1])/s]
    elif i == 1:
        q = [(r[2, 1]-r[1, 2])/s, s/4, (r[0, 1]+r[1, 0])/s, (r[0, 2]+r[2, 0])/s]
    elif i == 2:
        q = [(r[0, 2]-r[2, 0])/s, (r[0, 1]+r[1, 0])/s, s/4, (r[1, 2]+r[2, 1])/s]
    else:
        q = [(r[1, 0]-r[0, 1])/s, (r[0, 2]+r[2, 0])/s, (r[1, 2]+r[2, 1])/s, s/4]
    return unit(q)


def rotation(q):
    w, x, y, z = unit(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def pointing(position, aim, camera_to_body, up=(0, 0, 1)):
    forward = unit(np.asarray(aim)-position)
    up = np.asarray(up, dtype=float)
    if abs(np.dot(forward, up)) > .98:
        up = np.array([0., 1., 0.])
    right = unit(np.cross(forward, up))
    camera_world = np.column_stack((right, np.cross(right, forward), -forward))
    return matrix_quaternion(camera_world @ np.asarray(camera_to_body).T)


def bounded(v, limit):
    return v * min(1., limit/max(np.linalg.norm(v), 1e-12))


def wrench(position, velocity, quaternion, omega_world, goal, aim, camera_to_body,
           mass, inertia_body, cruise=.1, acceleration=.01, angular_acceleration=.03):
    error = np.asarray(goal)-position
    speed = min(cruise, math.sqrt(2*acceleration*np.linalg.norm(error)), .4*np.linalg.norm(error))
    desired_v = error / max(np.linalg.norm(error), 1e-12)*speed
    acc = bounded((desired_v-velocity)*.8, acceleration)
    current = rotation(quaternion)
    desired = rotation(pointing(position, aim, camera_to_body))
    delta = matrix_quaternion(desired @ current.T)
    if delta[0] < 0: delta = -delta
    angle = 2*math.atan2(np.linalg.norm(delta[1:]), delta[0])
    axis = delta[1:]/max(np.linalg.norm(delta[1:]), 1e-12)
    desired_w = bounded(axis*angle*.5, .08)
    alpha = bounded((desired_w-omega_world)*1.2, angular_acceleration)
    iw = current @ inertia_body @ current.T
    torque = iw @ alpha + np.cross(omega_world, iw @ omega_world)
    return mass*acc, torque, angle


def shell_route(start, goal, center, minimum_radius, max_angle_degrees=8):
    """Conservative transport path; every chord stays outside minimum_radius.

    Routes only connect poses outside the enclosing target sphere. A route is
    physical-controller waypoints, never an inspection-viewpoint planner.
    """
    start, goal, center = map(lambda x: np.asarray(x, dtype=float), (start, goal, center))
    a, b = start-center, goal-center
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    if min(ra, rb) < minimum_radius-1e-6:
        raise ValueError('Pose inside conservative transit sphere; explicit mesh route required')
    u, v = unit(a), unit(b)
    angle = math.acos(np.clip(np.dot(u, v), -1, 1))
    n = max(1, math.ceil(angle/math.radians(max_angle_degrees)))
    radius = max(ra, rb, (minimum_radius+.5)/math.cos(math.radians(max_angle_degrees)/2))
    tangent = v-u*np.dot(u, v)
    if np.linalg.norm(tangent) < 1e-8:
        tangent = np.cross(u, [0, 0, 1] if abs(u[2]) < .9 else [0, 1, 0])
    tangent = unit(tangent)
    points = [center+radius*u]
    points += [center+radius*(u*math.cos(angle*i/n)+tangent*math.sin(angle*i/n)) for i in range(1, n+1)]
    points += [goal]
    return points
