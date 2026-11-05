"""Catalog-epoch astrometry and observer-dependent apparent sky directions."""

from __future__ import annotations

import erfa
import numpy as np

from .common import knob

CATALOG_DTYPE = np.dtype(
    [
        ("catalog", "u1"),
        ("source_id", "i8"),
        ("epoch_jyear", "f8"),
        ("ra_rad", "f8"),
        ("dec_rad", "f8"),
        ("parallax_mas", "f8"),
        ("parallax_error_mas", "f8"),
        ("pmra_cosdec_mas_yr", "f8"),
        ("pmdec_mas_yr", "f8"),
        ("radial_velocity_km_s", "f8"),
        ("magnitude", "f8"),
        ("flux", "f8"),
        ("blue_magnitude", "f8"),
        ("red_magnitude", "f8"),
        ("ruwe", "f8"),
    ]
)


def geometric_directions(records, jd_tdb, observer_barycentric_m, au_m):
    records = np.asarray(records)
    observer = np.asarray(observer_barycentric_m, dtype=np.float64) / au_m
    if observer.shape != (3,) or not np.isfinite(observer).all():
        raise ValueError("observer position must be a finite barycentric vector")
    px = records["parallax_mas"]
    error = records["parallax_error_mas"]
    distance_supported = np.isfinite(px) & np.isfinite(error) & (px > 0) & (error > 0)
    distance_supported &= np.divide(px, error, out=np.zeros_like(px), where=error > 0) >= knob("OBS_SKY_PARALLAX_MIN_SNR", 5.0)
    distance_supported &= (records["catalog"] != 0) | (np.isfinite(records["ruwe"]) & (records["ruwe"] <= knob("OBS_SKY_GAIA_MAX_RUWE", 1.4)))
    pm_supported = np.isfinite(records["pmra_cosdec_mas_yr"]) & np.isfinite(records["pmdec_mas_yr"])
    rv_supported = np.isfinite(records["radial_velocity_km_s"])
    mas_to_rad = np.pi / (180 * 3600 * 1000)
    pmra = np.where(pm_supported, records["pmra_cosdec_mas_yr"], 0.0) * mas_to_rad / np.cos(records["dec_rad"])
    pmdec = np.where(pm_supported, records["pmdec_mas_yr"], 0.0) * mas_to_rad
    elapsed = (jd_tdb - 2451545.0) / 365.25 + 2000 - records["epoch_jyear"]
    directions = erfa.pmpx(
        records["ra_rad"],
        records["dec_rad"],
        pmra,
        pmdec,
        np.where(distance_supported, px / 1000, 0.0),
        np.where(rv_supported, records["radial_velocity_km_s"], 0.0),
        elapsed,
        observer,
    )
    if not np.isfinite(directions).all():
        raise ValueError("astrometric propagation returned nonfinite directions")
    return directions, {
        "distance_supported": distance_supported,
        "proper_motion_supported": pm_supported,
        "radial_velocity_supported": rv_supported,
        "zero_radial_velocity_approximation": distance_supported & ~rv_supported,
    }


def motion_parameters(records):
    # ERFA eraPmpx adaptation; original copyright and BSD terms are retained in vendor/erfa/pmpx.c.
    records = np.asarray(records)
    _, flags = geometric_directions(records, 2451545.0, np.zeros(3), erfa.DAU)
    ra = records["ra_rad"]
    dec = records["dec_rad"]
    sr = np.sin(ra)
    cr = np.cos(ra)
    sd = np.sin(dec)
    cd = np.cos(dec)
    p = np.column_stack((cr * cd, sr * cd, sd))
    pr = np.where(flags["proper_motion_supported"], records["pmra_cosdec_mas_yr"], 0.0) * erfa.DAS2R / 1000 / cd
    pd = np.where(flags["proper_motion_supported"], records["pmdec_mas_yr"], 0.0) * erfa.DAS2R / 1000
    pxr = np.where(flags["distance_supported"], records["parallax_mas"], 0.0) * erfa.DAS2R / 1000
    rv = np.where(flags["radial_velocity_supported"], records["radial_velocity_km_s"], 0.0)
    w = erfa.DAYSEC * erfa.DJM / erfa.DAU * rv * pxr
    motion = np.column_stack((-pr * p[:, 1] - pd * sd * cr + w * p[:, 0], pr * p[:, 0] - pd * sd * sr + w * p[:, 1], pd * cd + w * p[:, 2]))
    parameters = np.column_stack((p, motion, pxr, records["epoch_jyear"]))
    return parameters, flags


def apparent_directions(
    geometric, observer_position_m, observer_velocity_m_s, body_positions_m, body_velocities_m_s, body_gm, body_radii_m, sun_index, au_m, speed_of_light_m_s
):
    geometric = np.asarray(geometric, dtype=np.float64)
    observer = np.asarray(observer_position_m, dtype=np.float64) / au_m
    velocity = np.asarray(observer_velocity_m_s, dtype=np.float64) / speed_of_light_m_s
    if np.linalg.norm(velocity) >= 1 or not np.isfinite(velocity).all():
        raise ValueError("physical observer velocity is invalid")
    positions = np.asarray(body_positions_m, dtype=np.float64) / au_m
    velocities = np.asarray(body_velocities_m_s, dtype=np.float64) * 86400 / au_m
    offsets = positions - observer
    distances = np.linalg.norm(offsets, axis=1)
    radius = np.asarray(body_radii_m, dtype=np.float64) / au_m
    if np.any(distances <= radius):
        raise ValueError("apparent sky observer is inside an occulting body")
    bodies = np.zeros(len(positions), dtype=erfa.dt_eraLDBODY)
    bodies["bm"] = np.asarray(body_gm) / body_gm[sun_index]
    bodies["dl"] = np.arcsin(radius / distances) ** 2 / 2
    bodies["pv"]["p"] = positions
    bodies["pv"]["v"] = velocities
    flat = geometric.reshape(-1, 3)
    result = np.empty_like(flat)
    batch = knob("OBS_SKY_ASTROMETRY_BATCH", 8192)
    for start in range(0, len(flat), batch):
        directions = flat[start : start + batch]
        # Light encounters the farthest projected mass first on its way to the observer.
        order = np.argsort(-(directions @ offsets.T), axis=1)
        bent = erfa.ldn(bodies[order], observer, directions)
        result[start : start + batch] = erfa.ab(bent, velocity, distances[sun_index], np.sqrt(1 - np.dot(velocity, velocity)))
    if not np.isfinite(result).all():
        raise ValueError("apparent astrometry returned nonfinite directions")
    return result.reshape(geometric.shape)


def occulted(directions, observer_position_m, body_positions_m, body_radii_m):
    offsets = np.asarray(body_positions_m) - np.asarray(observer_position_m)
    distances = np.linalg.norm(offsets, axis=1)
    radii = np.asarray(body_radii_m)
    if np.any(distances <= radii):
        raise ValueError("sky observer is inside a body")
    cosine = np.sqrt(1 - (radii / distances) ** 2)
    return np.any(np.asarray(directions) @ (offsets / distances[:, None]).T >= cosine, axis=-1)
