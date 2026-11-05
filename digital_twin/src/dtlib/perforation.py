"""Sunshield perforation with debris spray: an impactor drawn from a severity band, the hole and spray read from the CP2 perforation run, through-hole and deposit sites across the layer stack, the CP3 hot spot re-solved at the scene's own hole, and the LWIR scene built from the CP3 layer temperatures."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path

import cupy as cp  # spot solve inputs on the device
import numpy as np  # host geometry
import pandas as pd  # CP2 and CP3 tables

from dtlib import damage_layer as dl
from dtlib import film_spot as fs
from dtlib import lwir_sensor as ls
from dtlib import thermal_mc as tm
from programs.anomaly_surface import EPS, MARGIN, grow_patch

INCH_M = 0.0254  # exact definition of the inch
SPRAY_PERCENTILE = float(os.environ.get("DT_PERF_SPRAY_PERCENTILE", "90"))  # mass percentile of the CP2 r90 footprint; the footprint check proves it matches the run's table
FOOTPRINT_RTOL = float(os.environ.get("DT_PERF_FOOTPRINT_RTOL", "1e-6"))  # relative agreement that counts a rebuilt CP2 footprint row as reproduced


def band_impactor(samples: pd.DataFrame, band: dict, rng: np.random.Generator) -> dict:
    """One impactor drawn uniformly from the environment samples whose energy lies inside the band's k interval."""
    lo, hi = (float(v) for v in band["energy_k_interval_j"])
    pool = samples[(samples.energy_j >= lo) & (samples.energy_j <= hi)].reset_index(drop=True)
    if pool.empty:
        raise RuntimeError(f"no environment sample has an energy inside band {band['id']} [{lo}, {hi}] J")
    row = pool.iloc[int(rng.integers(len(pool)))]
    return {"band": band["id"], "band_energy_j": float(band["energy_j"]), "band_interval_j": [lo, hi], "pool": int(len(pool)), "global_id": int(row.global_id), "energy_j": float(row.energy_j),
            "speed_ms": float(row.speed_kms) * 1e3, "mass_kg": float(row.mass_g) * 1e-3, "density_kgm3": float(row.density_g_cm3) * 1e3, "diameter_m": float(row.diameter_um) * 1e-6,
            "incidence_deg": float(row.incidence_deg), "pool_diameter_um_p05_p50_p95": [float(v) for v in np.percentile(pool.diameter_um, [5, 50, 95])]}


def band_draws(samples: pd.DataFrame, band: dict, draws: int, rng: np.random.Generator) -> pd.DataFrame:
    """A seeded sample of impactors drawn uniformly with replacement from the environment samples whose energy lies inside the band's k interval."""
    lo, hi = (float(v) for v in band["energy_k_interval_j"])
    pool = samples[(samples.energy_j >= lo) & (samples.energy_j <= hi)].reset_index(drop=True)
    if pool.empty:
        raise RuntimeError(f"no environment sample has an energy inside band {band['id']} [{lo}, {hi}] J")
    picked = pool.iloc[rng.integers(len(pool), size=draws)].reset_index(drop=True)
    return pd.DataFrame({"band": band["id"], "draw": np.arange(draws), "pool": len(pool), "global_id": picked.global_id.astype(int), "energy_j": picked.energy_j.astype(float),
                         "speed_ms": picked.speed_kms.astype(float) * 1e3, "mass_kg": picked.mass_g.astype(float) * 1e-3, "density_kgm3": picked.density_g_cm3.astype(float) * 1e3,
                         "diameter_m": picked.diameter_um.astype(float) * 1e-6, "incidence_deg": picked.incidence_deg.astype(float)})


def draw_impactor(row: pd.Series, band: dict) -> dict:
    """One distribution draw in the impactor record the scene and truth carry."""
    return {"band": band["id"], "band_energy_j": float(band["energy_j"]), "band_interval_j": [float(v) for v in band["energy_k_interval_j"]], "pool": int(row.pool), "draw": int(row.draw), "global_id": int(row.global_id),
            "energy_j": float(row.energy_j), "speed_ms": float(row.speed_ms), "mass_kg": float(row.mass_kg), "density_kgm3": float(row.density_kgm3), "diameter_m": float(row.diameter_m), "incidence_deg": float(row.incidence_deg)}


def cp2_envelope(scenarios: pd.DataFrame, ladder: pd.DataFrame) -> dict:
    """The speed, film thickness, incidence and projectile-to-film ranges the CP2 film cases simulated."""
    films = scenarios[scenarios.kind == "film"]
    return {"speed_ms": [float(films.speed.min()), float(films.speed.max())], "thickness_m": [float(films.thickness.min()), float(films.thickness.max())],
            "incidence_deg": [float(films.angle_deg.min()), float(films.angle_deg.max())], "dp_over_t": [float(ladder.dp_over_t.min()), float(ladder.dp_over_t.max())]}


def extrapolation_flags(draws: pd.DataFrame, envelope: dict, film_m: float, rtol: float = 1e-9) -> pd.DataFrame:
    """Per draw, whether its speed, the film thickness, its incidence or its projectile-to-film ratio lies outside the CP2 envelope, and whether any does."""
    def outside(values, bounds):
        lo, hi = bounds
        return (values < lo * (1 - rtol) - rtol) | (values > hi * (1 + rtol) + rtol)
    flags = pd.DataFrame({"speed_extrapolated": outside(draws.speed_ms.to_numpy(), envelope["speed_ms"]),
                          "thickness_extrapolated": np.full(len(draws), bool(outside(np.asarray([film_m]), envelope["thickness_m"])[0])),
                          "incidence_extrapolated": outside(draws.incidence_deg.to_numpy(), envelope["incidence_deg"]),
                          "ratio_extrapolated": outside(draws.diameter_m.to_numpy() / film_m, envelope["dp_over_t"])})
    flags["extrapolated"] = flags.any(axis=1)
    return flags


def hole_ladder(holes: pd.DataFrame) -> pd.DataFrame:
    """The CP2 hole ladder over projectile-to-film ratio, keeping the finest resolution at each ratio."""
    best = holes.sort_values("layers").groupby("dp_over_t", as_index=False).last()
    return best.sort_values("dp_over_t").reset_index(drop=True)


def hole_diameter(ladder: pd.DataFrame, dp_over_t: float, dp_m: float) -> dict:
    """Hole diameter from the simulated dh/dp, linear in log projectile-to-film ratio, held at the end value outside the ladder and flagged."""
    x = np.log(ladder.dp_over_t.to_numpy(dtype=float))
    ratio = float(np.interp(math.log(dp_over_t), x, ladder.dh_over_dp.to_numpy(dtype=float)))
    lo, hi = float(ladder.dp_over_t.min()), float(ladder.dp_over_t.max())
    nearest = ladder.iloc[int(np.argmin(np.abs(x - math.log(dp_over_t))))]
    return {"dp_over_t": dp_over_t, "dh_over_dp": ratio, "dh_m": ratio * dp_m, "ladder_range": [lo, hi], "outside_ladder": not lo <= dp_over_t <= hi,
            "nearest_case": str(nearest["name"]), "nearest_laboratory": str(nearest["laboratory"]), "nearest_laboratory_dh_over_dp": float(nearest["laboratory_dh_over_dp"]),
            "nearest_rel_error": float(nearest["rel_error"]), "laboratory_dh_m_at_nearest": float(nearest["laboratory_dh_over_dp"]) * dp_m,
            "rule": "simulated dh/dp of the CP2 ladder, linear in log(dp/t), held at the end value outside the ladder"}


def spray_case(spray: pd.DataFrame, dp_over_t: float) -> pd.Series:
    """The CP2 spray case nearest in log projectile-to-film ratio."""
    return spray.iloc[int(np.argmin(np.abs(np.log(spray.dp_over_t.to_numpy(dtype=float)) - math.log(dp_over_t))))]


def spray_footprint(case: pd.Series, footprint: pd.DataFrame, projectile_mass_kg: float, gap_m: float) -> dict:
    """Debris deposit on the next layer by the CP2 rule: the run's composition scales the debris to the drawn projectile, the run's r90 is interpolated linearly in gap between its tabulated gaps, and r90 holds the percentile of the mass."""
    rows = footprint[footprint.name == case["name"]].sort_values("gap_m")
    gaps, radii = rows.gap_m.to_numpy(dtype=float), rows.r90_m.to_numpy(dtype=float)
    if not gaps.min() <= gap_m <= gaps.max():
        raise RuntimeError(f"gap {gap_m:.4g} m lies outside the CP2 footprint gaps {gaps.tolist()} of case {case['name']}")
    frac = SPRAY_PERCENTILE / 100.0
    debris = projectile_mass_kg / float(case.projectile_mass_frac)
    r90 = float(np.interp(gap_m, gaps, radii))
    return {"case": str(case["name"]), "case_dp_over_t": float(case.dp_over_t), "gap_m": gap_m, "debris_mass_kg": debris, "projectile_mass_frac": float(case.projectile_mass_frac),
            "speed_p50_ms": float(case.speed_p50_ms), "speed_p90_ms": float(case.speed_p90_ms), "angle_p50_deg": float(case.angle_p50_deg), "angle_p90_deg": float(case.angle_p90_deg),
            "r90_m": r90, "areal_kg_m2": frac * debris / (math.pi * r90**2), "mass_percentile": SPRAY_PERCENTILE, "table_gaps_m": gaps.tolist(), "table_r90_m": radii.tolist(),
            "rule": "debris mass = projectile mass / CP2 projectile mass fraction; r90 linear in gap between the CP2 footprint rows; areal = percentile share of the mass over the r90 disc"}


def footprint_check(spray: pd.DataFrame, footprint: pd.DataFrame) -> dict:
    """Rebuild the areal density of every CP2 footprint row from its spray mass and tabulated r90, and report how far r90 departs from proportionality to the gap."""
    rows = []
    for row in footprint.itertuples():
        case = spray[spray.name == row.name].iloc[0]
        areal = SPRAY_PERCENTILE / 100.0 * float(case.debris_mass_kg) / (math.pi * float(row.r90_m) ** 2)
        rows.append({"name": row.name, "gap_m": float(row.gap_m), "r90_m": float(row.r90_m), "r90_over_gap": float(row.r90_m) / float(row.gap_m), "areal_rel_error": abs(areal / float(row.areal_kg_m2) - 1)})
    table = pd.DataFrame(rows)
    spread = table.groupby("name").r90_over_gap.agg(lambda v: float(v.max() / v.min() - 1))
    worst = float(table.areal_rel_error.max())
    return {"rows": table, "worst_rel_error": worst, "tolerance": FOOTPRINT_RTOL, "reproduced": worst <= FOOTPRINT_RTOL, "r90_over_gap_spread_max": float(spread.max())}


def uniform_field(case: str, extent_m: float, cell_m: float, residue_radius_m: float = 0.0) -> dl.DamageField:
    """A flat damage field: no relief, intact everywhere except impactor residue inside the residue radius."""
    half = int(math.ceil(extent_m / cell_m))
    axis = (np.arange(2 * half + 1) - half) * cell_m
    r = np.hypot(axis[:, None], axis[None, :])
    layer_class = np.full(r.shape, dl.LAYERS.index("intact_coating"), dtype=np.int64)
    layer_class[r <= residue_radius_m] = dl.LAYERS.index("impactor_residue")
    counts = {name: int(np.count_nonzero(layer_class == code)) for code, name in enumerate(dl.LAYERS)}
    return dl.DamageField(case=case, height_m=np.zeros(r.shape), cell_m=cell_m, extent_m=extent_m, layer_class=layer_class, rule="flat_film", metrics={"class_cells": counts})


def ring_aligned_cell(extent_m: float, ring_radius_m: float, rings_inside: int) -> float:
    """Map cell that puts one micro-mesh ring exactly on the given radius, so a cut there follows a circle."""
    multiple = extent_m / ring_radius_m
    if abs(multiple - round(multiple)) > 1e-9:
        raise ValueError(f"extent {extent_m} must be an integer multiple of the ring radius {ring_radius_m}")
    return extent_m / (round(multiple) * rings_inside) * (1 + 1e-12) / dl.MESH_CELL_FRACTION


def ray_hit(faces, origin, direction, forward_only: bool = False) -> dict | None:
    """Nearest crossing of the line through origin along direction with a mesh's non-hole triangles, either side of the origin unless forward_only."""
    keep = ~np.isin(faces.tri_face, list(faces.holes))
    tri = faces.tri_world[keep]
    d = np.asarray(direction, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(d, e2)
    det = (e1 * p).sum(axis=1)
    ok = np.abs(det) > EPS
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - tri[:, 0]
    u = (s * p).sum(axis=1) * inv
    q = np.cross(s, e1)
    v = (q * d).sum(axis=1) * inv
    t = (e2 * q).sum(axis=1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    if forward_only:
        hit &= t > EPS
    if not hit.any():
        return None
    idx = np.flatnonzero(hit)[np.argmin(np.abs(t[hit]))]
    tri_index = np.flatnonzero(keep)[idx]
    return {"face": int(faces.tri_face[tri_index]), "triangle": int(tri_index), "point": o + t[idx] * d, "t": float(t[idx])}


def site_at_point(faces, point, direction, disc_diameter_m: float, max_faces: int) -> dict:
    """A host patch on another mesh at the point where the line through a site meets it, grown to hold the damage disc with the composer's margin."""
    hit = ray_hit(faces, point, direction)
    if hit is None:
        raise RuntimeError(f"the line through {np.round(point, 6).tolist()} along {np.round(direction, 6).tolist()} misses {faces.prim.GetPath()}")
    face = hit["face"]
    normal = faces.face_normal[face]
    corners = faces.tri_world[hit["triangle"]]
    tangent = corners[1] - corners[0]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    frame = (hit["point"], tangent, np.cross(normal, tangent), normal)
    required = disc_diameter_m / 2 / MARGIN / faces.units
    patch, evaluation = grow_patch(faces, face, frame, required, max_faces)
    evaluation["required_radius"] = required
    return {"faces": faces, "seed_face": face, "frame": frame, "patch": patch, "evaluation": evaluation, "line_t": hit["t"]}


def table_values(path: Path) -> dict:
    """Value column of a CP3 inputs table keyed by its label, parsed as Python literals."""
    frame = pd.read_csv(path)
    return {row.value: ast.literal_eval(row.number) if isinstance(row.number, str) and row.number[:1] in "[{(" else float(row.number) for row in frame.itertuples()}


def cp3_spot_inputs(tables: Path) -> dict:
    """Every input of the CP3 spot solve as the CP3 run recorded it."""
    spot, base = table_values(tables / "spot_inputs.csv"), table_values(tables / "inputs.csv")
    bracket = pd.read_csv(tables / "spot_bracket.csv")
    r4k, *rrr = spot["sheet resistance per side at 4.2 K (ohm/sq) and RRR"]
    t_perf_mm, t_spot_mm = spot["perforated and spot film thickness (mm)"]
    films = [{"film": f"Tuttle measured, RRR {x}", "r_warm": r4k * x, "rrr": x} for x in rrr] + [{"film": f"Sheldahl ceiling, RRR {x}", "r_warm": float(spot["sheet resistance ceiling per side (ohm/sq)"]), "rrr": x} for x in rrr]
    vda_alpha, vda_eps = base["VDA absorptance, emittance"]
    backgrounds = {float(a): sorted(float(v) for v in g.background_k.unique()) for a, g in bracket.groupby("alpha_si")}
    return {"irradiance_w_m2": float(base["solar irradiance at JWST (W/m2)"]), "si_alpha": [float(v) for v in base["Si side absorptance bracket"]], "si_emittance": float(base["Si side emittance"]),
            "vda_alpha": float(vda_alpha), "vda_emittance": float(vda_eps), "t_perf_m": t_perf_mm * 1e-3, "t_spot_m": t_spot_mm * 1e-3, "films": films, "lorenz": float(spot["Lorenz number (W ohm/K2)"]),
            "kapton_k": float(spot["Kapton conductivity (W/m K)"]), "sides": int(spot["aluminium sides"]), "sun_half_rad": math.radians(float(spot["solar half-angle at JWST (arcsec)"]) / 3600),
            "eps_spot": float(spot["spot layer effective emittance to its neighbours"]), "backgrounds_k": backgrounds, "speed_ms": float(spot["impact speed (km/s)"]) * 1e3,
            "density_kgm3": float(spot["meteoroid density (kg/m3)"]), "centre_gap_in": [float(v) for v in base["centre gap (in)"]]}


def film_conductance(inp: dict, film: dict):
    """Sheet conductance of one CP3 film case as a function of temperature on the device."""
    return lambda t: fs.sheet_conductance(t, film["r_warm"], film["rrr"], inp["lorenz"], inp["sides"], inp["kapton_k"], inp["t_spot_m"], xp=cp)


def spot_domain(inp: dict, knobs: dict) -> float:
    """CP3's grid radius: the domain multiple of the longest healing length over its films and backgrounds."""
    healing = [math.sqrt(float(fs.sheet_conductance(t, f["r_warm"], f["rrr"], inp["lorenz"], inp["sides"], inp["kapton_k"], inp["t_spot_m"])) / (4 * tm.SIGMA * inp["eps_spot"] * t**3))
               for f in inp["films"] for pair in inp["backgrounds_k"].values() for t in pair]
    return knobs["domain_lengths"] * max(healing)


def spot_profile(inp: dict, hole_d_m: float, gap_m: float, alpha: float, film: dict, t_inf: float, knobs: dict, r_domain: float) -> dict:
    """One traced and solved spot on the layer below a hole, by the CP3 functions and inputs."""
    hole_r = hole_d_m / 2
    edges = fs.radial_grid(hole_r, r_domain, knobs)
    lower, _upper, trace = fs.trace_admitted(hole_r, gap_m, inp["sun_half_rad"], alpha, inp["vda_alpha"], edges, knobs)
    temp, balance = fs.solve_spot(edges, lower * inp["irradiance_w_m2"] * math.pi * hole_r**2, film_conductance(inp, film), inp["eps_spot"], t_inf, knobs)
    rise = cp.asnumpy(temp - t_inf)
    rc = 0.5 * (edges[1:] + edges[:-1])
    return {"rc_m": rc, "rise_k": rise, "peak_rise_k": float(rise[0]), "r_half_m": float(rc[np.argmax(rise < 0.5 * rise[0])]), "r_tenth_m": float(rc[np.argmax(rise < 0.1 * rise[0])]),
            "trace": _scalars(trace), "balance": _scalars(balance), "cells": len(rc), "alpha": alpha, "film": film["film"], "background_k": float(t_inf), "gap_m": gap_m, "hole_d_m": hole_d_m}


def _scalars(record: dict) -> dict:
    """The scalar entries of a solver record as plain Python numbers."""
    return {k: float(v) for k, v in record.items() if np.ndim(v) == 0 and isinstance(v, (int, float, np.number, cp.ndarray))}


class CellTemperatures:
    """CP3 patch temperatures looked up by layer and in-plane cell, with the CP3 stack frame and numbering proven against its table."""

    def __init__(self, scene: str, membrane_prims: list[str], table: pd.DataFrame, patch_m: float):
        layers = tm.load_meshes(scene, membrane_prims)
        self.frame = tm.stack_frame(layers[0][0])
        self.patch_m = patch_m
        tri_patch, areas, _normals, layer_of, centres, n_patch = tm.patches(layers, self.frame, patch_m)
        area = np.bincount(tri_patch, areas, minlength=n_patch)
        table = table.sort_values("patch").reset_index(drop=True)
        self.check = {"patches": int(n_patch), "table_patches": int(len(table)), "area_max_rel_error": float(np.max(np.abs(area / table.area_m2.to_numpy() - 1))) if n_patch == len(table) else float("inf"),
                      "layers": int(layer_of.max()) + 1}
        c, e1, e2, _ = self.frame
        cells = np.floor(np.c_[(centres - c) @ e1, (centres - c) @ e2] / patch_m).astype(np.int64)
        temps = table.temperature_k.to_numpy()
        self.keys, self.values, self.patch_ids, self.cells = {}, {}, {}, {}
        for layer in range(self.check["layers"]):
            m = layer_of == layer
            key = self._key(cells[m])
            order = np.argsort(key)
            self.keys[layer + 1] = key[order]
            self.values[layer + 1] = temps[tri_patch[m]][order]
            self.patch_ids[layer + 1] = tri_patch[m][order]
            self.cells[layer + 1] = cells[m][order]

    @staticmethod
    def _key(cells: np.ndarray) -> np.ndarray:
        return cells[:, 0] * (1 << 32) + cells[:, 1]

    def uv(self, points: np.ndarray) -> np.ndarray:
        """In-plane coordinates of world points in the CP3 stack frame."""
        c, e1, e2, _ = self.frame
        return np.c_[(points - c) @ e1, (points - c) @ e2]

    def lookup(self, layer: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Temperature of the CP3 patch whose cell holds each point, and whether such a patch exists."""
        key = self._key(np.floor(self.uv(points) / self.patch_m).astype(np.int64))
        keys, values = self.keys[layer], self.values[layer]
        idx = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
        found = keys[idx] == key
        return np.where(found, values[idx], np.nan), found

    def lookup_patch(self, layer: int, points: np.ndarray, nearest_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CP3 patch id of the cell holding each point, or of the nearest cell centre of the layer within nearest_m when no cell holds it (a coated copy's edge triangle overhanging its layer); -1 beyond that, with the exact-hit mask and the in-plane distance to the cell used."""
        from scipy.spatial import cKDTree

        uv = self.uv(points)
        key = self._key(np.floor(uv / self.patch_m).astype(np.int64))
        keys, ids = self.keys[layer], self.patch_ids[layer]
        idx = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
        exact = keys[idx] == key
        patch = np.where(exact, ids[idx], -1)
        dist = np.zeros(len(points))
        if (~exact).any():
            centres = (self.cells[layer] + 0.5) * self.patch_m
            d, j = cKDTree(centres).query(uv[~exact])
            near = d <= nearest_m
            patch[np.flatnonzero(~exact)[near]] = ids[j[near]]
            dist[~exact] = d
        return patch, exact, dist


def planck_band(temp_k: np.ndarray, config: ls.LwirConfig, nodes: int) -> np.ndarray:
    """Band radiance by the Gauss-Legendre rule the camera inverts with, W m^-2 sr^-1."""
    lam, wgt = ls.gauss_legendre(config.band_m, nodes)
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1e-3)[..., None]
    spectral = 2 * ls.PLANCK_H * ls.LIGHT_C**2 / lam**5 / np.expm1(ls.PLANCK_H * ls.LIGHT_C / (lam * ls.BOLTZMANN_K * t))
    return (spectral * wgt).sum(axis=-1)


def subpixel_rays(position, look_at, up, focal_m: float, pitch_m: float, nx: int, ny: int, rows: np.ndarray, cols: np.ndarray, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole rays on a samples-by-samples grid inside every pixel of a block, in the frame dtlib.lwir.camera_rays uses, ordered pixel by pixel."""
    f = np.asarray(look_at, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    jj, ii = np.meshgrid(rows, cols, indexing="ij")
    oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
    px = ((ii[..., None, None] + ox) - (nx - 1) / 2) * pitch_m
    py = ((ny - 1) / 2 - (jj[..., None, None] + oy)) * pitch_m
    d = f * focal_m + px[..., None] * r + py[..., None] * u
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    return np.broadcast_to(np.asarray(position, dtype=np.float64), d.shape), d


def disc_points(frame, radius: float, across: int) -> np.ndarray:
    """Points of a square grid, across points per diameter, that lie strictly inside a disc in a site's tangent plane, in the frame's units."""
    centre, tangent, bitangent, _ = (np.asarray(v, dtype=np.float64) for v in frame)
    offsets = ((np.arange(across) + 0.5) / across * 2 - 1) * radius
    a, b = np.meshgrid(offsets, offsets, indexing="ij")
    keep = np.hypot(a, b) < radius
    return centre + a[keep][:, None] * tangent + b[keep][:, None] * bitangent


def containing_triangle(points_xy: np.ndarray, tri_xy: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Index of a triangle holding each 2D point, or -1 when none does."""
    a, b, c = tri_xy[None, :, 0], tri_xy[None, :, 1], tri_xy[None, :, 2]
    p = points_xy[:, None, :]
    v0, v1, v2 = c - a, b - a, p - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    s = (d11 * d20 - d01 * d21) / den
    t = (d00 * d21 - d01 * d20) / den
    inside = (s >= -tol) & (t >= -tol) & (s + t <= 1 + tol)
    return np.where(inside.any(axis=1), inside.argmax(axis=1), -1)


def project(position, look_at, up, point, focal_m: float, pitch_m: float, nx: int, ny: int) -> tuple[float, float]:
    """Pixel column and row of a world point in the pinhole camera dtlib.lwir.camera_rays builds."""
    f = np.asarray(look_at, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    v = np.asarray(point, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    depth = float(v @ f)
    return focal_m * float(v @ r) / depth / pitch_m + (nx - 1) / 2, (ny - 1) / 2 - focal_m * float(v @ u) / depth / pitch_m
