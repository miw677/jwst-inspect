"""Relocalization: a fresh pose fix from one frame's detections, used when the
filter has lost track (after a blackout, or a large error).

known_attitude_position(): with attitude known (star tracker + filter), each
landmark i gives a bearing b_i in the JWST frame and the linear constraint
[b_i]x C = [b_i]x L_i on the camera centre C. RANSAC over 2-landmark samples,
then least squares on the inliers.

pnp_pose(): general 6-DOF fallback (OpenCV SQPnP + RANSAC + LM refine).
"""
import numpy as np

from .geom import skew


def _bearings(cam, uv):
    x = (uv[:, 0] - cam.cx) / cam.fx
    y = (uv[:, 1] - cam.cy) / cam.fy
    d = np.stack([x, y, np.ones_like(x)], axis=1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _solve_centre(B, L):
    A = np.vstack([skew(b) for b in B])
    y = np.concatenate([skew(b) @ l for b, l in zip(B, L)])
    C, *_ = np.linalg.lstsq(A, y, rcond=None)
    return C


def _reproj(cam, R_JC, C, L):
    P_C = (L - C) @ R_JC          # rows: R_JC^T (L - C)
    return cam.project(P_C), P_C[:, 2]


def known_attitude_position(cam, R_JB, L, det, min_conf=0.5, px_thresh=6.0, iters=300, min_inliers=4, rng=None):
    """Returns dict(p_body, inliers, rms_px, sigma_p) or None."""
    rng = np.random.default_rng(0) if rng is None else rng
    conf = np.asarray(det["confidence"]); uv = np.asarray(det["uv_px"])
    idx = np.flatnonzero(conf >= min_conf)
    if len(idx) < max(2, min_inliers):
        return None
    R_JC = R_JB @ cam.R_B_C
    B = _bearings(cam, uv[idx]) @ R_JC.T      # bearings in J
    Ls = L[idx]
    best = None
    for _ in range(iters):
        s = rng.choice(len(idx), 2, replace=False)
        C = _solve_centre(B[s], Ls[s])
        pix, z = _reproj(cam, R_JC, C, Ls)
        err = np.linalg.norm(pix - uv[idx], axis=1)
        inl = np.flatnonzero((z > 0) & (err < px_thresh))
        if best is None or len(inl) > len(best):
            best = inl
    if best is None or len(best) < min_inliers:
        return None
    C = _solve_centre(B[best], Ls[best])
    pix, z = _reproj(cam, R_JC, C, Ls[best])
    err = np.linalg.norm(pix - uv[idx][best], axis=1)
    if not (z > 0).all():
        return None
    rng_m = float(np.median(z))
    rms = float(np.sqrt(np.mean(err ** 2)))
    # Range-direction uncertainty dominates; conservative scalar sigma.
    sigma_p = max(0.05, 3.0 * rng_m * max(rms, 2.0) / cam.fx / np.sqrt(len(best)) * 4.0)
    p_body = C - R_JB @ cam.t_B
    return {"p_body": p_body, "inliers": idx[best], "rms_px": rms, "sigma_p": sigma_p, "range_m": rng_m}


def pnp_pose(cam, L, det, min_conf=0.5, px_thresh=6.0, min_inliers=6):
    import cv2
    conf = np.asarray(det["confidence"]); uv = np.asarray(det["uv_px"])
    idx = np.flatnonzero(conf >= min_conf)
    if len(idx) < min_inliers:
        return None
    ok, rvec, tvec, inl = cv2.solvePnPRansac(L[idx].astype(np.float64), uv[idx].astype(np.float64), cam.K, None,
                                             iterationsCount=500, reprojectionError=px_thresh, confidence=0.999,
                                             flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(L[idx][inl], uv[idx][inl], cam.K, None, rvec, tvec)
    R_CJ, _ = cv2.Rodrigues(rvec)
    R_JC = R_CJ.T
    C = -R_JC @ tvec.ravel()
    R_JB = R_JC @ cam.R_B_C.T
    p_body = C - R_JB @ cam.t_B
    pix, z = _reproj(cam, R_JC, C, L[idx][inl])
    rms = float(np.sqrt(np.mean(np.sum((pix - uv[idx][inl]) ** 2, axis=1))))
    rng_m = float(np.median(z))
    return {"p_body": p_body, "R_JB": R_JB, "inliers": idx[inl], "rms_px": rms,
            "sigma_p": max(0.05, 3.0 * rng_m * max(rms, 2.0) / cam.fx / np.sqrt(len(inl)) * 4.0),
            "sigma_th": max(0.005, 3 * max(rms, 2.0) / cam.fx), "range_m": rng_m}
