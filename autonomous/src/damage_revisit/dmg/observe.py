"""Stage 1 check: which damage sites each instrument resolves from a given inspector pose (no network, truth-side).

This is scorer/planner-side geometry. Its outputs never enter the policy observation directly; the revisit policy
only sees cues (see dmg/cues.py) and its own navigation estimate.
"""
import numpy as np

from . import instruments as I

# Option A body frame: optical camera axes in the body (x right = +X_B, y down = -Z_B, z forward = +Y_B).
R_B_C = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
TARGET_CENTER = np.array([-3.976836681365967, 5.245208740234375e-06, 5.2436418533325195])
SAFE_RADIUS = 14.444008827209473 + 1.7382200551027986 + 2.0      # oa/plant.py keep-out sphere


def rotation(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def geometry(p_body, R_WB, sites, inst):
    """Per site: camera origin, range, incidence (deg), in-frame, footprint px, rule pass (LOS not included)."""
    o = p_body + R_WB @ np.asarray(inst.mount_B)
    P = np.array([s['p'] for s in sites]); N = np.array([s['n'] for s in sites])
    v = P - o; rng = np.linalg.norm(v, axis=1); d = v / rng[:, None]
    d_cam = (R_WB @ R_B_C).T @ d.T
    inc = np.degrees(np.arccos(np.clip(np.abs((-d * N).sum(1)), 0, 1)))   # either face of thin films
    fp = np.array([s['size'] for s in sites]) / (rng * inst.ifov)
    frame = I.in_frame(inst, d_cam.T)
    ok = np.array([I.rule(s['family'], inst, r, f) for s, r, f in zip(sites, rng, fp)])
    return dict(origin=o, range=rng, incidence=inc, in_frame=frame, footprint=fp,
                resolved=frame & ok & (inc <= I.MAX_INCIDENCE_DEG))


def observe(p_body, q_body, sites, occluder, instruments=I.ALL):
    """dict instrument name -> boolean (n_sites,) of sites observable from this pose, LOS checked."""
    R = rotation(q_body); out = {}
    for inst in instruments:
        g = geometry(np.asarray(p_body, float), R, sites, inst)
        idx = np.flatnonzero(g['resolved'])
        res = np.zeros(len(sites), bool)
        if len(idx):
            blocked = occluder.blocked(np.repeat(g['origin'][None], len(idx), 0), np.array([sites[i]['p'] for i in idx]))
            res[idx] = ~blocked
        out[inst.name] = dict(observable=res, range=g['range'], footprint=g['footprint'], in_frame=g['in_frame'],
                              incidence=g['incidence'])
    return out


def look_at_quaternion(p_cam, target, up=np.array([0., 0., 1.])):
    """Body attitude (wxyz) that points body +Y from p_cam at target, image 'down' as close to -up as possible."""
    y = target - p_cam; y = y / np.linalg.norm(y)
    x = np.cross(y, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(y, np.array([1., 0., 0.]))
    x = x / np.linalg.norm(x); z = np.cross(x, y)
    from scipy.spatial.transform import Rotation
    x_, y_, z_, w_ = Rotation.from_matrix(np.c_[x, y, z]).as_quat()   # world-from-body
    return np.array([w_, x_, y_, z_])
