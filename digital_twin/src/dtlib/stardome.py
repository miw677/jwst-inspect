"""Star-dome alignment: Gaia cone fetch, star-blob extraction from rendered fields, and the azimuthal offset solve.

The dome texture is an equirectangular star map in J2000 equatorial coordinates whose azimuthal alignment about the
celestial pole is unknown until measured. A rendered field of the dome alone, a Gaia cone around the field centre, and
a one-dimensional offset search with binary image-convention flips recover that offset with a measured residual.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import time
from pathlib import Path

import numpy as np  # centroiding and the solve
import requests  # Gaia TAP fetch
from scipy import ndimage  # connected-component star extraction

from dtlib import flightstate

GAIA_MANIFEST_FIELDS = ("dataset", "path", "bytes", "sha256", "source", "retrieved_at_utc", "rows")


def fetch_gaia_cone(
    *,
    tap_url: str,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    mag_limit: float,
    max_rows: int,
    dataset: str,
    out_csv: Path,
    raw_dir: Path,
    manifest_csv: Path,
    timeout_s: float,
) -> np.recarray:
    """Fetch a Gaia DR3 cone as CSV through the TAP sync endpoint, caching under a manifest; returns ra, dec, and magnitude columns."""
    if out_csv.exists() and manifest_csv.exists():
        rows = [row for row in csv.DictReader(manifest_csv.open(encoding="utf-8")) if row["path"] == str(out_csv)]
        if rows:
            age_h = (time.time() - out_csv.stat().st_mtime) / 3600
            print(f"[GAIA cache hit] dataset={dataset} path={out_csv} retrieved_at={rows[-1]['retrieved_at_utc']} age_h={age_h:.2f} rows={rows[-1]['rows']}", flush=True)
            return np.genfromtxt(out_csv, delimiter=",", names=True)
    # A radius of 180 degrees or more means the whole sky; TAP refuses a degenerate circle, so the cone clause drops.
    cone_clause = f"1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra_deg},{dec_deg},{radius_deg})) AND " if radius_deg < 180.0 else ""
    adql = (
        f"SELECT TOP {int(max_rows)} source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source "
        f"WHERE {cone_clause}phot_g_mean_mag < {mag_limit} ORDER BY phot_g_mean_mag ASC"
    )
    retrieved_at = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[GAIA fetch] dataset={dataset} url={tap_url} center=({ra_deg},{dec_deg}) radius_deg={radius_deg} mag<{mag_limit} retrieved_at={retrieved_at}", flush=True)
    response = requests.get(tap_url, params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=timeout_s)
    response.raise_for_status()
    if "source_id" not in response.text[:200]:
        raise RuntimeError(f"Gaia TAP response carries no table header: {response.text[:300]}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{dataset}.csv"
    raw_path.write_text(response.text, encoding="utf-8")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text(response.text, encoding="utf-8")
    table = np.genfromtxt(out_csv, delimiter=",", names=True)
    write_header = not manifest_csv.exists()
    with manifest_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GAIA_MANIFEST_FIELDS))
        if write_header:
            writer.writeheader()
        digest = hashlib.sha256(out_csv.read_bytes()).hexdigest()
        writer.writerow({"dataset": dataset, "path": str(out_csv), "bytes": out_csv.stat().st_size, "sha256": digest, "source": f"{tap_url} (ADQL cone {ra_deg},{dec_deg},{radius_deg}, G<{mag_limit})", "retrieved_at_utc": retrieved_at, "rows": int(table.size)})
    print(f"[GAIA fetched] dataset={dataset} rows={int(table.size)} csv={out_csv}", flush=True)
    return table


def extract_star_blobs(luma: np.ndarray, *, threshold_percentile: float, min_pixels: int, top_n: int) -> np.ndarray:
    """Return the brightest blob centroids of a luminance frame as rows of column, row, and flux."""
    threshold = np.percentile(luma, threshold_percentile)
    mask = luma > threshold
    labels, count = ndimage.label(mask)
    if count == 0:
        raise RuntimeError(f"no blobs above the {threshold_percentile} percentile; the field is empty or the threshold is wrong")
    sizes = ndimage.sum_labels(np.ones_like(luma), labels, index=np.arange(1, count + 1))
    fluxes = ndimage.sum_labels(luma, labels, index=np.arange(1, count + 1))
    keep = np.nonzero(sizes >= min_pixels)[0] + 1
    if keep.size == 0:
        raise RuntimeError(f"no blob reached {min_pixels} pixels; stars are unresolved at this resolution")
    centroids = np.asarray(ndimage.center_of_mass(luma, labels, index=keep), dtype=np.float64)
    order = np.argsort(fluxes[keep - 1])[::-1][:top_n]
    return np.column_stack((centroids[order][:, 1], centroids[order][:, 0], fluxes[keep - 1][order]))


def pixel_directions(blobs: np.ndarray, *, width: int, height: int, focal_mm: float, aperture_mm: tuple[float, float], position: np.ndarray, look_at: np.ndarray, up: np.ndarray, flip_u: bool, flip_v: bool) -> np.ndarray:
    """Map blob pixel centroids to world unit directions through the recorded pinhole camera, with binary convention flips."""
    forward = flightstate.unit(np.asarray(look_at, dtype=np.float64) - np.asarray(position, dtype=np.float64))
    right = flightstate.unit(np.cross(forward, np.asarray(up, dtype=np.float64)))
    cam_up = np.cross(right, forward)
    u = (blobs[:, 0] + 0.5) / width - 0.5
    v = (blobs[:, 1] + 0.5) / height - 0.5
    if flip_u:
        u = -u
    if not flip_v:
        v = -v
    x = u * aperture_mm[0] / focal_mm
    y = v * aperture_mm[1] / focal_mm
    directions = forward[None, :] + x[:, None] * right[None, :] + y[:, None] * cam_up[None, :]
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def rotate_about_pole(directions: np.ndarray, offset_deg: float) -> np.ndarray:
    """Rotate equatorial unit vectors about the celestial pole by an offset in degrees."""
    c, s = np.cos(np.radians(offset_deg)), np.sin(np.radians(offset_deg))
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return directions @ rotation.T


def match_error_deg(observed: np.ndarray, catalog: np.ndarray) -> float:
    """Median angular distance from each observed direction to its nearest catalog direction, in degrees."""
    dots = np.clip(observed @ catalog.T, -1.0, 1.0)
    return float(np.degrees(np.median(np.arccos(dots.max(axis=1)))))


def solve_offset(
    *,
    observed_by_convention: dict[tuple[bool, bool], np.ndarray],
    catalog_dirs: np.ndarray,
    coarse_step_deg: float,
    refine_span_deg: float,
    refine_step_deg: float,
) -> dict:
    """Search image conventions and the azimuthal offset; return the best fit with its residual and the runner-up gap."""
    coarse = np.arange(0.0, 360.0, coarse_step_deg)
    best = None
    for (flip_u, flip_v), observed in observed_by_convention.items():
        errors = np.array([match_error_deg(rotate_about_pole(observed, offset), catalog_dirs) for offset in coarse])
        index = int(np.argmin(errors))
        fine = np.arange(coarse[index] - refine_span_deg, coarse[index] + refine_span_deg + refine_step_deg, refine_step_deg)
        fine_errors = np.array([match_error_deg(rotate_about_pole(observed, offset), catalog_dirs) for offset in fine])
        fine_index = int(np.argmin(fine_errors))
        candidate = {
            "flip_u": flip_u,
            "flip_v": flip_v,
            "offset_deg": float(fine[fine_index] % 360.0),
            "median_error_deg": float(fine_errors[fine_index]),
            "coarse_runner_up_deg": float(np.partition(errors, 1)[1]),
        }
        if best is None or candidate["median_error_deg"] < best["median_error_deg"]:
            best = candidate
    return best


def wahba_rotation(observed: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The proper rotation taking observed unit vectors onto reference unit vectors in the least-squares sense."""
    attitude_profile = reference.T @ observed
    u, _, vt = np.linalg.svd(attitude_profile)
    return u @ np.diag([1.0, 1.0, float(np.linalg.det(u) * np.linalg.det(vt))]) @ vt


def _verify(rotation: np.ndarray, observed: np.ndarray, catalog_dirs: np.ndarray, radius_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-catalog match of rotated observations: match index per observation and its angular distance, unmatched as -1."""
    mapped = observed @ rotation.T
    dots = np.clip(mapped @ catalog_dirs.T, -1.0, 1.0)
    nearest = np.argmax(dots, axis=1)
    distances = np.degrees(np.arccos(dots[np.arange(len(mapped)), nearest]))
    matched = distances <= radius_deg
    return np.where(matched, nearest, -1), distances


def solve_rotation(
    *,
    observed: np.ndarray,
    catalog_dirs: np.ndarray,
    triangle_dirs: np.ndarray,
    side_tol_deg: float,
    min_side_deg: float,
    verify_radius_deg: float,
    max_triangles: int,
    refine_rounds: int,
    seed: int,
    progress=None,
) -> dict:
    """Solve the full texture-to-catalog rotation by triangle voting against a bright reference set, verified and Wahba-refined.

    Triangle side matching is chirality-blind, so a mirrored image produces no consensus here; the caller runs both
    parities and reports which mapping wins.
    """
    observed = np.asarray(observed, dtype=np.float64)
    gram = np.clip(triangle_dirs @ triangle_dirs.T, -1.0, 1.0)
    distances = np.degrees(np.arccos(gram))
    upper_i, upper_j = np.triu_indices(len(triangle_dirs), k=1)
    pair_d = distances[upper_i, upper_j]
    order = np.argsort(pair_d)
    pair_d, pair_i, pair_j = pair_d[order], upper_i[order], upper_j[order]

    rng = np.random.default_rng(seed)
    triangles = [tri for tri in __import__("itertools").combinations(range(len(observed)), 3)]
    rng.shuffle(triangles)
    best = {"matches": -1}
    tried = 0
    for tri in triangles:
        a, b, c = (observed[k] for k in tri)
        sides = np.degrees(np.arccos(np.clip([np.dot(a, b), np.dot(b, c), np.dot(a, c)], -1, 1)))
        if sides.min() < min_side_deg:
            continue
        tried += 1
        if tried > max_triangles:
            break
        # Anchor on the longest observed side and search the catalog pair index inside the tolerance window.
        anchor = int(np.argmax(sides))
        ordered = [(tri[0], tri[1], tri[2]), (tri[1], tri[2], tri[0]), (tri[0], tri[2], tri[1])][anchor]
        d_long = sides[anchor]
        lo = int(np.searchsorted(pair_d, d_long - side_tol_deg))
        hi = int(np.searchsorted(pair_d, d_long + side_tol_deg))
        o1, o2, o3 = (observed[k] for k in ordered)
        s13 = float(np.degrees(np.arccos(np.clip(np.dot(o1, o3), -1, 1))))
        s23 = float(np.degrees(np.arccos(np.clip(np.dot(o2, o3), -1, 1))))
        for slot in range(lo, hi):
            for p, q in ((pair_i[slot], pair_j[slot]), (pair_j[slot], pair_i[slot])):
                third = np.nonzero((np.abs(distances[p] - s13) <= side_tol_deg) & (np.abs(distances[q] - s23) <= side_tol_deg))[0]
                for r in third:
                    rotation = wahba_rotation(np.vstack((o1, o2, o3)), np.vstack((triangle_dirs[p], triangle_dirs[q], triangle_dirs[r])))
                    match_index, match_distance = _verify(rotation, observed, catalog_dirs, verify_radius_deg)
                    matches = int((match_index >= 0).sum())
                    if matches > best["matches"]:
                        best = {"matches": matches, "rotation": rotation, "seed_triangle": list(tri)}
                        if progress is not None:
                            progress(matches=matches, tried=tried)
    if best["matches"] < 3:
        return {"matches": int(max(best["matches"], 0)), "consensus": False}
    rotation = best["rotation"]
    for _ in range(refine_rounds):
        match_index, match_distance = _verify(rotation, observed, catalog_dirs, verify_radius_deg)
        matched = match_index >= 0
        if matched.sum() < 3:
            break
        rotation = wahba_rotation(observed[matched], catalog_dirs[match_index[matched]])
    match_index, match_distance = _verify(rotation, observed, catalog_dirs, verify_radius_deg)
    matched = match_index >= 0
    quat = flightstate.quat_wxyz_from_matrix(rotation)
    # Decompose against the pure pole-spin hypothesis: the closest rotation about +z and the residual tilt beyond it.
    spin_deg = float(np.degrees(np.arctan2(rotation[1, 0] - rotation[0, 1], rotation[0, 0] + rotation[1, 1])) % 360.0)
    pole_tilt_deg = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))))
    return {
        "consensus": True,
        "matches": int(matched.sum()),
        "observed_count": int(len(observed)),
        "matched_fraction": float(matched.mean()),
        "median_matched_deg": float(np.median(match_distance[matched])),
        "max_matched_deg": float(np.max(match_distance[matched])),
        "rotation_rows": rotation.tolist(),
        "quat_wxyz": quat.tolist(),
        "equivalent_pole_spin_deg": spin_deg,
        "pole_tilt_deg": pole_tilt_deg,
        "seed_triangle": best["seed_triangle"],
        "triangles_tried": tried,
    }
