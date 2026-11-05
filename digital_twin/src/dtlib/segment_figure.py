"""Segment-scale surface figure of a primary mirror segment from flight WSS OPD products: segment difference, rigid-body removal, unreported-pixel fill, wavefront-to-surface conversion and resampling onto a host segment's tangent frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as splinalg
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates

OPD_UNITS = "Optical path difference (in micrometers)"


def load_opd(path: Path, segment_order: list[str], segment: str) -> dict:
    """The RESULT_PHASE OPD in metres, the PUPIL_MASK and the segment's mask label of one WSS product."""
    from astropy.io import fits

    with fits.open(path) as h:
        phase = h["RESULT_PHASE"]
        units = phase.header.get("XCONTENT")
        if units != OPD_UNITS:
            raise ValueError(f"{Path(path).name}: RESULT_PHASE XCONTENT {units!r}, expected {OPD_UNITS!r}")
        return {"opd_m": phase.data.astype(np.float64) * 1e-6, "mask": h["PUPIL_MASK"].data.astype(int), "label": segment_order.index(segment) + 1,
                "date_obs": f"{h[0].header['DATE-OBS']}T{h[0].header['TIME-OBS']}", "op_type": h[0].header.get("OP_TYPE"), "units": units}


def hexagon_phi0(x, y, step_deg: float) -> dict:
    """Regular-hexagon frame of a planar point set from its support function: edge-normal angle, apothems and centre."""
    phis = np.deg2rad(np.arange(0.0, 60.0, step_deg))
    support = lambda p: float(np.max(x * np.cos(p) + y * np.sin(p)))  # noqa: E731
    score = [sum(support(p + k * np.pi / 3) for k in range(6)) for p in phis]
    phi0 = phis[int(np.argmin(score))]
    normals = phi0 + np.arange(6) * np.pi / 3
    apo = np.array([support(p) for p in normals])
    cx = sum((apo[k] - apo[k + 3]) / 2 * np.cos(normals[k]) for k in range(3)) * 2 / 3
    cy = sum((apo[k] - apo[k + 3]) / 2 * np.sin(normals[k]) for k in range(3)) * 2 / 3
    return {"phi0_deg": float(np.rad2deg(phi0)), "apothems": np.array([support(p) - (cx * np.cos(p) + cy * np.sin(p)) for p in normals]), "centre": (float(cx), float(cy))}


def hexagon_inside(shape, centre_px, phi0_deg: float, apothem_px, guard_px: float) -> np.ndarray:
    """Pixels whose centres lie inside a hexagon given by centre, first edge-normal angle and six apothems, less a guard."""
    gy, gx = np.mgrid[0:shape[0], 0:shape[1]]
    normals = np.deg2rad(phi0_deg) + np.arange(6) * np.pi / 3
    return np.all([(gx - centre_px[0]) * np.cos(n) + (gy - centre_px[1]) * np.sin(n) <= a - guard_px for n, a in zip(normals, apothem_px, strict=True)], axis=0)


def rigid_fit(x_m, y_m, values):
    """Least-squares piston, x slope and y slope of a segment difference, and the residual figure."""
    design = np.stack((np.ones_like(x_m), x_m, y_m), axis=1)
    coeffs, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coeffs, values - design @ coeffs


def _graph_laplacian(region: np.ndarray):
    """Four-neighbour graph Laplacian over the region's pixels, with no coupling across the region boundary."""
    index = -np.ones(region.shape, dtype=np.int64)
    rows, cols = np.nonzero(region)
    index[rows, cols] = np.arange(len(rows))
    a, b = [], []
    for dr, dc in ((0, 1), (1, 0)):
        r2, c2 = rows + dr, cols + dc
        ok = (r2 < region.shape[0]) & (c2 < region.shape[1])
        ok[ok] = region[r2[ok], c2[ok]]
        a.append(index[rows[ok], cols[ok]])
        b.append(index[r2[ok], c2[ok]])
    a, b = np.concatenate(a), np.concatenate(b)
    n = len(rows)
    adjacency = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency, index


def biharmonic_fill(image: np.ndarray, known: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Fill the region's unknown pixels with the discrete biharmonic surface that matches the known pixels, so value and slope stay continuous into the gap."""
    lap, index = _graph_laplacian(region)
    bilap = (lap @ lap).tocsr()
    unknown = region & ~known
    u_idx, k_idx = index[unknown], index[known & region]
    solution = splinalg.spsolve(bilap[u_idx][:, u_idx].tocsc(), -bilap[u_idx][:, k_idx] @ image[known & region])
    out = np.where(known & region, image, np.nan)
    out[unknown] = solution
    return out


def clough_tocher_fill(image: np.ndarray, known: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Fill the region's unknown pixels with the C1 Clough-Tocher interpolant of the known pixels, the comparison fill."""
    kr, kc = np.nonzero(known & region)
    ur, uc = np.nonzero(region & ~known)
    out = np.where(known & region, image, np.nan)
    out[ur, uc] = CloughTocher2DInterpolator(np.stack((kc, kr), axis=1), image[kr, kc])(np.stack((uc, ur), axis=1))
    return out


def extend_nearest(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Copy each region pixel's value to every outside pixel nearest it, so a spline sampler sees no NaN at the segment edge."""
    _, (ir, ic) = distance_transform_edt(~region, return_indices=True)
    return image[ir, ic]


def sample_pupil(image: np.ndarray, centre_px, pitch_m: float, p2_m, p3_m, order: int) -> np.ndarray:
    """Spline samples of a pupil-plane map at pupil offsets from the segment centre, with columns along +V2 and rows along +V3."""
    coords = np.stack((centre_px[1] + np.asarray(p3_m) / pitch_m, centre_px[0] + np.asarray(p2_m) / pitch_m))
    return map_coordinates(image, coords, order=order, mode="nearest")


def tangent_to_pupil(tangent, bitangent, v2, v3, u_m, v_m, edge_scale: float):
    """Pupil offsets (V2, V3) of tangent-plane offsets, scaled from the host segment's apothem to the WSS segment's."""
    return edge_scale * (u_m * float(tangent @ v2) + v_m * float(bitangent @ v2)), edge_scale * (u_m * float(tangent @ v3) + v_m * float(bitangent @ v3))


def pupil_to_tangent(tangent, bitangent, v2, v3, p2_m: float, p3_m: float, edge_scale: float) -> tuple[float, float]:
    """Tangent-plane offset of a pupil offset, the inverse of tangent_to_pupil."""
    matrix = np.array([[tangent @ v2, bitangent @ v2], [tangent @ v3, bitangent @ v3]], dtype=np.float64)
    u, v = np.linalg.solve(matrix, np.array([p2_m, p3_m]) / edge_scale)
    return float(u), float(v)
