"""Write one isolated damage USD layer per anomaly: a true-scale micro-mesh patch displaced from a physics height map over its host surface, with one measured material per damage layer class."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cupy as cp  # surface maps, top-particle sorts and height sampling on the allocated GPU
import numpy as np  # host-side mesh topology and USD array bridging
from cupyx.scipy.ndimage import map_coordinates  # bilinear sampling of the height and slope maps
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSemantics, UsdShade, Vt  # author the isolated layer

from dtlib import spectral  # measured n and k to linear RGB by CIE integration, the scene's own material rule
from dtlib import sph_crater as sc  # the CP1b surface-map and crater-metric functions, imported unchanged
from programs.anomaly_surface import _locate, substrate_material  # barycentric host lookup and the OmniPBR measured-material author

# Damage layer classes in stacking order; the code is the value stored in a class map.
LAYERS = ("intact_coating", "delaminated_coating", "exposed_substrate", "spall", "impactor_residue")
EMPTY = -1
MESH_CELL_FRACTION = float(os.environ.get("DT_DAMAGE_MESH_CELL_FRACTION", "1.0"))  # micro-mesh vertex spacing over the physics map cell
MAP_ORDER = int(os.environ.get("DT_DAMAGE_MAP_ORDER", "1"))  # spline order sampling the height and slope maps at the mesh vertices
EJECTA_SPEED_FRAC = float(os.environ.get("DT_SPH_EJECTA_SPEED_FRAC", "0.02"))  # the CP1b ejecta cut, read under the same name so the maps agree
DAMAGE_PERCENTILE = float(os.environ.get("DT_DAMAGE_DIAMETER_PERCENTILE", "95"))  # radius percentile enclosing the damaged cells, the CP1b coating_damage convention
SPALL_RTOL = float(os.environ.get("DT_DAMAGE_SPALL_RTOL", "1e-9"))  # relative tolerance for a particle sitting at the run's tension cutoff
REPRO_RTOL = float(os.environ.get("DT_DAMAGE_REPRO_RTOL", "1e-6"))  # relative agreement that counts a rebuilt metric as an exact reproduction
REPRO_CELLS = float(os.environ.get("DT_DAMAGE_REPRO_CELLS", "1.0"))  # largest rebuilt-minus-table length difference accepted, in map cells, the map's own resolution
REPRO_INTERPOLATE = os.environ.get("DT_DAMAGE_REPRO_INTERPOLATE", "1") == "1"  # the executed CP1b notebook read the profile with bin interpolation
GEOMETRY_EPS = float(os.environ.get("G1_12S_GEOMETRY_EPS", "1e-9"))
AREA_TOLERANCE_M2 = float(os.environ.get("G1_12S_AREA_TOLERANCE_M2", "1e-8"))
LAST_DUMP_FIELDS = ("x", "v", "rho", "e", "p", "p_min", "p_max", "material_type", "time", "sml", "total_plastic_strain")
FIRST_DUMP_FIELDS = ("x", "material_type", "sml")


@dataclass
class DamageField:
    """A physics damage field on a square surface map: displacement along the surface normal and a layer class per cell."""

    case: str
    height_m: np.ndarray
    cell_m: float
    extent_m: float
    layer_class: np.ndarray
    rule: str
    metrics: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.height_m.shape[0])


def _top_particles(x, y, z, mask, extent, cell):
    """Index of the highest masked particle in each map cell, or -1 where a cell is empty, sorted on the GPU."""
    nb = 2 * int(round(extent / cell)) + 1
    sel = cp.flatnonzero(mask & (cp.abs(x) < extent) & (cp.abs(y) < extent))
    ix = cp.clip(cp.rint(x[sel] / cell).astype(cp.int64) + nb // 2, 0, nb - 1)
    iy = cp.clip(cp.rint(y[sel] / cell).astype(cp.int64) + nb // 2, 0, nb - 1)
    flat = ix * nb + iy
    order = cp.lexsort(cp.stack((z[sel], flat.astype(cp.float64))))
    sorted_flat = flat[order]
    last = cp.concatenate((sorted_flat[1:] != sorted_flat[:-1], cp.asarray([True])))
    top = cp.full(nb * nb, -1, dtype=cp.int64)
    top[sorted_flat[last]] = sel[order][last]
    return top.reshape(nb, nb)


def field_from_sph(run_dir: Path, converter: Path, scenario: dict, metrics_row: dict, materials: list[str], substrate: str,
                   coating: list[str], coating_thickness_m: float, rule: str) -> DamageField:
    """Rebuild a CP1b crater's surface displacement map from its first and last dumps exactly as the run measured it, check it against the run's metrics table, and classify each cell into a damage layer."""
    run_dir = Path(run_dir)
    dumps = sorted(run_dir.glob("impact.0*.h5"))
    if len(dumps) < 2:
        raise FileNotFoundError(f"{run_dir} holds {len(dumps)} dumps; a first and a last dump are required")
    d0 = sc.read_h5(dumps[0], converter, fields=FIRST_DUMP_FIELDS)
    d1 = sc.read_h5(dumps[-1], converter, fields=LAST_DUMP_FIELDS)
    if not np.array_equal(d0["material_type"], d1["material_type"]):
        raise RuntimeError(f"{run_dir}: particle order changed between {dumps[0].name} and {dumps[-1].name}")
    ids = {name: index for index, name in enumerate(materials)}
    target_ids = [ids[substrate], *[ids[name] for name in coating]]
    extent, cell = float(metrics_row["extent"]), float(metrics_row["cell"])
    mat = cp.asarray(d1["material_type"])
    x0, x1 = cp.asarray(d0["x"]), cp.asarray(d1["x"])
    mask0 = cp.isin(cp.asarray(d0["material_type"]), cp.asarray(target_ids))
    hmap0 = sc.surface_map(x0[:, 0], x0[:, 1], x0[:, 2], mask0, extent, cell, xp=cp)
    mask1 = cp.asarray(sc.surface_mask(d1["x"], d1["v"], d1["material_type"], target_ids, 0.0, EJECTA_SPEED_FRAC * float(scenario["speed"])))
    height = sc.surface_map(x1[:, 0], x1[:, 1], x1[:, 2], mask1, extent, cell, xp=cp) - hmap0
    if not bool(cp.all(cp.isfinite(height))):
        raise RuntimeError(f"{run_dir}: the surface map has {int(cp.count_nonzero(~cp.isfinite(height)))} empty cells inside the uniform-spacing region")
    r, profile = sc.radial_profile(height, extent, cell, int(extent / cell), xp=cp)
    rebuilt = sc.crater_metrics(cp.asnumpy(r), cp.asnumpy(profile), ref=0.0, interpolate=REPRO_INTERPOLATE)
    interpolated = sc.crater_metrics(cp.asnumpy(r), cp.asnumpy(profile), ref=0.0, interpolate=True)
    check = {}
    for key in ("depth", "diameter_at_level", "rim_height", "rim_diameter"):
        difference = float(rebuilt[key]) - float(metrics_row[key])
        relative = abs(difference) / max(abs(float(metrics_row[key])), GEOMETRY_EPS)
        check[key] = {"rebuilt": float(rebuilt[key]), "run_table": float(metrics_row[key]), "difference_m": difference, "difference_cells": difference / cell, "relative_error": relative,
                      "exact": relative <= REPRO_RTOL, "within_resolution": abs(difference) <= REPRO_CELLS * cell}
    failed = {key: row for key, row in check.items() if not row["within_resolution"]}
    if failed:
        raise RuntimeError(f"{run_dir}: rebuilt crater metrics differ from the run table by more than DT_DAMAGE_REPRO_CELLS={REPRO_CELLS} map cells: {failed}")
    # the class of a cell is read from the particle that forms its surface in the last dump; ejecta of any material are left out, as the run's own surface mask leaves out target ejecta
    v1 = cp.asarray(d1["v"])
    ejecta = (x1[:, 2] > 0.0) & (v1[:, 2] > EJECTA_SPEED_FRAC * float(scenario["speed"]))
    top = _top_particles(x1[:, 0], x1[:, 1], x1[:, 2], ~ejecta, extent, cell)
    filled = top >= 0
    top_safe = cp.where(filled, top, 0)
    top_mat = mat[top_safe]
    p_min = cp.asarray(d1["p_min"])
    floor_pa = float(metrics_row["be_tension_min_gpa"]) * 1e9
    at_cutoff = p_min[top_safe] <= floor_pa * (1 - SPALL_RTOL)
    substrate_top = top_mat == ids[substrate]
    classes = cp.full(height.shape, EMPTY, dtype=cp.int8)
    if rule == "coating_particles":
        if not coating:
            raise ValueError("the coating_particles rule needs a run that carries coating particles")
        moved = cp.linalg.norm(x1 - x0, axis=1)[top_safe] > coating_thickness_m
        coating_top = cp.isin(top_mat, cp.asarray([ids[name] for name in coating]))
        classes[coating_top & ~moved] = LAYERS.index("intact_coating")
        classes[coating_top & moved] = LAYERS.index("delaminated_coating")
        classes[substrate_top & ~at_cutoff] = LAYERS.index("exposed_substrate")
        classes[substrate_top & at_cutoff] = LAYERS.index("spall")
        classes[filled & ~coating_top & ~substrate_top] = LAYERS.index("impactor_residue")
    elif rule == "excavation":
        # a bare-substrate run carries no coating, so the coating is gone only where the surface was dug below its original level by more than the film thickness
        excavated = height < -coating_thickness_m
        classes[substrate_top & ~excavated] = LAYERS.index("intact_coating")
        classes[substrate_top & excavated & ~at_cutoff] = LAYERS.index("exposed_substrate")
        classes[substrate_top & excavated & at_cutoff] = LAYERS.index("spall")
        classes[filled & ~substrate_top] = LAYERS.index("impactor_residue")
    else:
        raise ValueError(f"unknown damage classification rule {rule!r}")
    classes[~filled] = EMPTY
    nb = height.shape[0]
    centres = (cp.arange(nb) - nb // 2) * cell
    gx, gy = cp.meshgrid(centres, centres, indexing="ij")
    radius = cp.hypot(gx, gy)
    damaged = (classes > LAYERS.index("intact_coating")) & (radius <= extent)
    damage_diameter = float(2 * cp.percentile(radius[damaged], DAMAGE_PERCENTILE)) if bool(cp.any(damaged)) else 0.0
    counts = {name: int(cp.count_nonzero(classes == code)) for code, name in enumerate(LAYERS)}
    counts["empty"] = int(cp.count_nonzero(classes == EMPTY))
    outer = cp.asnumpy(profile)[cp.asnumpy(r) > 0.8 * float(cp.asnumpy(r).max())]
    metrics = {**{key: float(value) for key, value in rebuilt.items()}, "damage_diameter_m": damage_diameter, "damage_diameter_percentile": DAMAGE_PERCENTILE,
               "interpolated": {key: float(value) for key, value in interpolated.items()}, "repro_interpolate": REPRO_INTERPOLATE,
               "relief_diameter_m": float(rebuilt["rim_diameter"]), "outer_level_m": float(np.nanmedian(outer)), "edge_max_abs_m": float(max(cp.abs(height[0]).max(), cp.abs(height[-1]).max(), cp.abs(height[:, 0]).max(), cp.abs(height[:, -1]).max())),
               "cells": int(nb * nb), "class_cells": counts, "tension_floor_pa": floor_pa, "coating_thickness_m": coating_thickness_m, "repro_check": check, "profile_r_m": cp.asnumpy(r).tolist(), "profile_m": cp.asnumpy(profile).tolist()}
    print(f"[damage field] case={scenario['name']} rule={rule} map={nb}x{nb} cell_m={cell:.4g} extent_m={extent:.4g} depth_m={rebuilt['depth']:.4g} relief_d_m={rebuilt['rim_diameter']:.4g} damage_d_m={damage_diameter:.4g} classes={counts}", flush=True)
    return DamageField(case=scenario["name"], height_m=cp.asnumpy(height), cell_m=cell, extent_m=extent, layer_class=cp.asnumpy(classes), rule=rule, metrics=metrics,
                       provenance={"run_dir_name": run_dir.name, "first_dump": dumps[0].name, "last_dump": dumps[-1].name, "time_s": float(np.ravel(d1["time"])[0]), "materials": materials,
                                   "substrate": substrate, "coating": coating, "ejecta_speed_frac": EJECTA_SPEED_FRAC})


def _boundary_ring(loop_xy, loop_world, angles):
    """Points where rays from the site at the given angles leave the patch boundary, in the tangent plane and in world space."""
    starts, ends = loop_xy, np.roll(loop_xy, -1, axis=0)
    edges = ends - starts
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]  # noqa: E731
    denominator = cross(directions[:, None], edges[None])
    safe = np.where(np.abs(denominator) > GEOMETRY_EPS, denominator, np.nan)
    t = cross(starts[None], edges[None]) / safe
    u = cross(starts[None], directions[:, None]) / safe
    hits = np.where((t > 0) & (u >= -1e-12) & (u <= 1 + 1e-12), t, np.inf)
    nearest = np.argmin(hits, axis=1)
    distance = hits[np.arange(len(angles)), nearest]
    if not np.all(np.isfinite(distance)):
        raise RuntimeError("a ray from the site never leaves the patch boundary")
    fraction = np.clip(u[np.arange(len(angles)), nearest], 0.0, 1.0)
    world = loop_world[nearest] + fraction[:, None] * (np.roll(loop_world, -1, axis=0)[nearest] - loop_world[nearest])
    return directions * distance[:, None], world, distance


def _sample(grid, x_m, y_m, cell, order=1):
    """Spline samples, bilinear at order 1, of a map whose cells sit on lattice points centred on the site."""
    nb = grid.shape[0]
    coords = cp.stack((cp.asarray(x_m) / cell + nb // 2, cp.asarray(y_m) / cell + nb // 2))
    return cp.asnumpy(map_coordinates(cp.asarray(grid, dtype=cp.float64), coords, order=order, mode="nearest"))


EDGE_RULES = ("ramp", "map_to_boundary")


def displaced_disc(field: DamageField, faces, frame, evaluation, mesh_cell_fraction: float | None = None, map_order: int | None = None, cut_radius_m: float = 0.0, edge_rule: str = "ramp"):
    """Polar micro-mesh over the patch: the outer ring follows the host patch boundary, the inner rings sample the physics map at its own cell spacing, and every vertex is displaced along the site normal; faces inside cut_radius_m are left out as a through-hole."""
    if edge_rule not in EDGE_RULES:
        raise ValueError(f"edge_rule must be one of {EDGE_RULES}, received {edge_rule!r}")
    units = faces.units
    center, tangent, bitangent, normal = (np.asarray(v, dtype=np.float64) for v in frame)
    fraction = MESH_CELL_FRACTION if mesh_cell_fraction is None else float(mesh_cell_fraction)
    order = MAP_ORDER if map_order is None else int(map_order)
    spacing = field.cell_m * fraction / units
    r_map = field.extent_m / units
    if r_map >= evaluation["inscribed_radius"]:
        raise RuntimeError(f"the physics map radius {field.extent_m:.4g} m reaches the patch boundary (inscribed {evaluation['inscribed_radius'] * units:.4g} m); grow the patch rather than clip the map")
    loop_xy, loop = evaluation["loop_xy"], evaluation["loop"]
    n_theta = max(3, math.ceil(2 * math.pi * r_map / spacing))
    angles = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
    angles = np.sort(np.concatenate((angles, np.arctan2(loop_xy[:, 1], loop_xy[:, 0]))))
    angles = angles[np.concatenate(([True], np.diff(angles) > GEOMETRY_EPS))]
    n = len(angles)
    outer_xy, outer_world, boundary_r = _boundary_ring(loop_xy, faces.weld_position[loop], angles)
    if not np.all(boundary_r > r_map):
        raise RuntimeError("the physics map disc crosses the patch boundary")
    n_r = max(1, math.ceil(r_map / spacing))
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    rings = [outer_xy] + [directions * (r_map * (1 - k / n_r)) for k in range(n_r)]
    xy = np.concatenate(rings + [np.zeros((1, 2))])
    faces_out = []
    for ring in range(len(rings) - 1):
        a, b = ring * n, (ring + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces_out.extend(((a + i, a + j, b + j), (a + i, b + j, b + i)))
    last, center_index = (len(rings) - 1) * n, len(xy) - 1
    for i in range(n):
        faces_out.append((last + i, last + (i + 1) % n, center_index))
    faces_out = np.asarray(faces_out, dtype=np.int64)
    face_xy = xy[faces_out]
    signed = ((face_xy[:, 1, 0] - face_xy[:, 0, 0]) * (face_xy[:, 2, 1] - face_xy[:, 0, 1]) - (face_xy[:, 2, 0] - face_xy[:, 0, 0]) * (face_xy[:, 1, 1] - face_xy[:, 0, 1])) / 2
    area_error = abs(float(signed.sum()) - evaluation["polygon_area"]) * units**2
    if np.any(signed <= 0) or area_error > AREA_TOLERANCE_M2:
        raise RuntimeError(f"micro-mesh invalid: inverted or degenerate faces={int(np.count_nonzero(signed <= 0))} projected_area_error_m2={area_error:.3g} tolerance={AREA_TOLERANCE_M2}")
    # heights and slopes come from the physics map inside its disc and fall linearly to zero across the strip to the host boundary
    x_m, y_m = xy[:, 0] * units, xy[:, 1] * units
    inside = np.hypot(xy[:, 0], xy[:, 1]) <= r_map * (1 + 1e-12)
    z_m, gx, gy = np.zeros(len(xy)), np.zeros(len(xy)), np.zeros(len(xy))
    slope_x, slope_y = np.gradient(field.height_m, field.cell_m, field.cell_m)
    if edge_rule == "map_to_boundary":
        # a map that spans the whole host patch carries its own relief to the patch boundary, so no strip is invented
        half_m = (field.size // 2) * field.cell_m
        if half_m < float(boundary_r.max()) * units:
            raise RuntimeError(f"map half-width {half_m:.4g} m does not reach the patch boundary {float(boundary_r.max()) * units:.4g} m; map_to_boundary needs a map that spans the patch")
        inside = np.ones(len(xy), dtype=bool)
    z_m[inside] = _sample(field.height_m, x_m[inside], y_m[inside], field.cell_m, order)
    gx[inside] = _sample(slope_x, x_m[inside], y_m[inside], field.cell_m, order)
    gy[inside] = _sample(slope_y, x_m[inside], y_m[inside], field.cell_m, order)
    if edge_rule == "ramp":
        z_m[:n] = 0.0
    which, weights = _locate(xy, evaluation["tri_xy"])
    triangles = evaluation["triangles"]
    surface = np.einsum("pk,pkd->pd", weights, faces.tri_world[triangles][which])
    surface[:n] = outer_world
    world = surface + (z_m / units)[:, None] * normal
    corners = faces.tri_corner[triangles][which]
    centroid_xy = face_xy.mean(axis=1) * units
    nb = field.size
    ix = np.rint(centroid_xy[:, 0] / field.cell_m).astype(np.int64) + nb // 2
    iy = np.rint(centroid_xy[:, 1] / field.cell_m).astype(np.int64) + nb // 2
    in_map = (np.hypot(centroid_xy[:, 0], centroid_xy[:, 1]) <= field.extent_m) & (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    face_class = np.full(len(faces_out), LAYERS.index("intact_coating"), dtype=np.int64)
    face_class[in_map] = field.layer_class[ix[in_map], iy[in_map]]
    cut = np.zeros(len(faces_out), dtype=bool)
    if cut_radius_m > 0:
        if cut_radius_m >= field.extent_m:
            raise RuntimeError(f"cut radius {cut_radius_m:.4g} m reaches the physics map radius {field.extent_m:.4g} m")
        cut = np.hypot(centroid_xy[:, 0], centroid_xy[:, 1]) < cut_radius_m
    faces_out, face_class, face_xy = faces_out[~cut], face_class[~cut], face_xy[~cut]
    if np.any(face_class == EMPTY):
        raise RuntimeError(f"{int(np.count_nonzero(face_class == EMPTY))} micro-mesh faces fall on empty map cells")
    # the strip's shading slope is the azimuthal mean edge height over each ray's run, so cell-scale noise at the map edge is not smeared across centimetre-long faces
    edge_mean_m = float(z_m[n:2 * n].mean())
    if edge_rule == "ramp":
        ramp_slope = -edge_mean_m / ((boundary_r - r_map) * units)
        ramp = {"inner_radius_m": field.extent_m, "boundary_radius_min_m": float(boundary_r.min() * units), "boundary_radius_max_m": float(boundary_r.max() * units),
                "edge_height_mean_m": edge_mean_m, "edge_height_max_abs_m": float(np.abs(z_m[n:2 * n]).max()), "shading_slope_max_abs": float(np.abs(ramp_slope).max()), "strip_faces": 2 * n,
                "rule": "outside the physics map the relief is not resolved; heights fall linearly from the map edge to zero at the host patch boundary, and the strip shades with the host normal tilted by the azimuthal mean edge slope"}
    else:
        ramp_slope = np.zeros(n)
        ramp = {"inner_radius_m": field.extent_m, "boundary_radius_min_m": float(boundary_r.min() * units), "boundary_radius_max_m": float(boundary_r.max() * units),
                "edge_height_mean_m": edge_mean_m, "boundary_height_max_abs_m": float(np.abs(z_m[:n]).max()), "rim_step_max_m": float(np.abs(z_m[:n]).max()), "strip_faces": 2 * n,
                "rule": "the map spans the host patch; every vertex, the boundary ring included, takes the map's height and slope, so the boundary ring stands off the host's neighbouring faces by its own height (rim_step_max_m)"}
    return {"xy": xy, "world": world, "z_m": z_m, "gx": gx, "gy": gy, "faces": faces_out, "face_class": face_class, "corners": corners, "weights": weights, "n_theta": n, "n_rings": n_r,
            "tri_xy": evaluation["tri_xy"], "tri_corner": faces.tri_corner[triangles],
            "spacing_m": spacing * units, "mesh_cell_fraction": fraction, "map_order": order, "projected_area_error_m2": area_error, "ramp": ramp, "angles": angles, "ramp_slope": ramp_slope,
            "cut_faces": int(cut.sum()), "cut_radius_m": float(cut_radius_m), "edge_rule": edge_rule}


def face_host_corners(xy, micro_faces, tri_xy, tri_corner):
    """Host face-varying corner indices of the patch triangle holding each micro-face's centroid, and each micro corner's barycentric weights in that one triangle, extended affinely past its edges."""
    xy = np.asarray(xy, dtype=np.float64)
    micro_faces = np.asarray(micro_faces, dtype=np.int64)
    which, _ = _locate(xy[micro_faces].mean(axis=1), tri_xy)
    a = np.asarray(tri_xy, dtype=np.float64)[which]
    d = xy[micro_faces] - a[:, None, 0]
    v0, v1 = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    w1 = (d[..., 0] * v1[:, None, 1] - d[..., 1] * v1[:, None, 0]) / det[:, None]
    w2 = (v0[:, None, 0] * d[..., 1] - v0[:, None, 1] * d[..., 0]) / det[:, None]
    return np.asarray(tri_corner)[which], np.stack((1.0 - w1 - w2, w1, w2), axis=-1)


def carry_face_varying(values, host_corners, weights):
    """Face-varying values of the micro-mesh, one per micro corner, interpolated inside its face's own host triangle so a face lying in one host triangle shades exactly as the host there."""
    v = np.asarray(values, dtype=np.float64)[host_corners]
    return np.einsum("fck,fkd->fcd", weights, v)


def _copy_semantics(host, patch):
    """Give the patch every semantic attribute the host carries, with the same value, and the class labels API the capture reads."""
    copied = []
    for attribute in host.GetAttributes():
        name = attribute.GetName()
        if name.startswith("semantic") and attribute.HasAuthoredValue():
            patch.CreateAttribute(name, attribute.GetTypeName(), custom=attribute.IsCustom()).Set(attribute.Get())
            copied.append(name)
    labels = host.GetAttribute("semantics:labels:class").Get() if host.GetAttribute("semantics:labels:class") else None
    if not labels:
        raise RuntimeError(f"host {host.GetPath()} carries no semantics:labels:class")
    UsdSemantics.LabelsAPI.Apply(patch, "class").CreateLabelsAttr().Set(labels)
    return copied, [str(v) for v in labels]


def layer_material_colour(table: Path, cmf, illuminant, formula_samples=None) -> dict:
    """Linear RGB of a measured n and k table by CIE integration, the rule the scene's measured materials use."""
    return spectral.reflectance_to_linear_rgb(spectral.read_nk(Path(table), formula_samples=formula_samples), cmf, illuminant)


def write_damage_layer(layer_path: Path, source_stage: Path, field: DamageField, faces, frame, patch, evaluation, anomaly_key: str, family: str,
                       layer_materials: dict[str, dict], cmf, illuminant, allow_unsourced: tuple[str, ...] = (), custom_data: dict | None = None,
                       mesh_cell_fraction: float | None = None, map_order: int | None = None, cut_radius_m: float = 0.0, subtree_name: str | None = None, edge_rule: str = "ramp") -> dict:
    """Author one isolated damage layer over a composed source stage: the micro-mesh under its own subtree beside the host, the host patch faces as holes, and one measured material per damage class."""
    layer_path = Path(layer_path)
    layer_path.parent.mkdir(parents=True, exist_ok=True)
    if layer_path.exists():
        layer_path.unlink()
    layer = Sdf.Layer.CreateNew(str(layer_path))
    session = Sdf.Layer.CreateAnonymous("damage_compose")
    session.subLayerPaths = [str(layer_path), str(source_stage)]
    stage = Usd.Stage.Open(session)
    stage.SetEditTarget(Usd.EditTarget(layer))
    host = stage.GetPrimAtPath(faces.prim.GetPath())
    parent = host.GetParent()
    if host.IsInstanceProxy() or parent.IsInstanceProxy() or parent.IsInstance():
        raise RuntimeError(f"host {host.GetPath()} sits inside an instance; a damage subtree cannot be authored beside it")
    disc = displaced_disc(field, faces, frame, evaluation, mesh_cell_fraction=mesh_cell_fraction, map_order=map_order, cut_radius_m=cut_radius_m, edge_rule=edge_rule)
    units = faces.units
    parent_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(parent), dtype=np.float64)
    inverse = np.linalg.inv(parent_matrix)
    site_parent = (np.r_[np.asarray(frame[0], dtype=np.float64), 1.0] @ inverse)[:3]
    points_parent = (np.c_[disc["world"], np.ones(len(disc["world"]))] @ inverse)[:, :3]
    local = points_parent - site_parent
    root_path = parent.GetPath().AppendChild(subtree_name or f"Damage_{anomaly_key}")
    root = UsdGeom.Xform.Define(stage, root_path)
    root.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*site_parent.tolist()))
    root.GetPrim().CreateAttribute("anomaly:instance_id", Sdf.ValueTypeNames.String, custom=True).Set(anomaly_key)
    root.GetPrim().CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token, custom=True).Set(family)
    mesh = UsdGeom.Mesh.Define(stage, root_path.AppendChild("Patch"))
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in local.tolist()])
    mesh.CreateFaceVertexCountsAttr([3] * len(disc["faces"]))
    mesh.CreateFaceVertexIndicesAttr(disc["faces"].ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr().Set("none")
    source = UsdGeom.Mesh(host)
    mesh.CreateDoubleSidedAttr().Set(bool(source.GetDoubleSidedAttr().Get()))
    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
    mesh.CreateExtentAttr().Set(extent)
    _, _, _, normal = (np.asarray(v, dtype=np.float64) for v in frame)
    tangent, bitangent = np.asarray(frame[1], dtype=np.float64), np.asarray(frame[2], dtype=np.float64)
    # each micro-face reads the host's face-varying normals and UVs inside the one host triangle holding it, so it shades as the host there
    host_corners, host_weights = face_host_corners(disc["xy"], disc["faces"], disc["tri_xy"], disc["tri_corner"])
    source_normals = source.GetNormalsAttr().Get()
    if source_normals:
        if source.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying:
            raise ValueError(f"unsupported host normal interpolation: {source.GetNormalsInterpolation()}")
        world_normals = np.asarray(source_normals, dtype=np.float64) @ np.linalg.inv(faces.matrix[:3, :3]).T
        smooth = carry_face_varying(world_normals, host_corners, host_weights)
    else:
        smooth = np.broadcast_to(normal, (*disc["faces"].shape, 3)).copy()
    smooth /= np.linalg.norm(smooth, axis=-1, keepdims=True)
    # the physics slope tilts the host shading normal, so flat cells shade exactly as the host and the bowl shades by its own relief
    vertex = disc["faces"]
    corner_normals = smooth - disc["gx"][vertex][..., None] * tangent - disc["gy"][vertex][..., None] * bitangent
    n = disc["n_theta"]
    if disc["edge_rule"] == "ramp":
        radial = np.cos(disc["angles"])[:, None] * tangent + np.sin(disc["angles"])[:, None] * bitangent
        strip_faces = np.arange(len(vertex)) < 2 * n
        strip_vertex = vertex[strip_faces]
        corner_normals[strip_faces] = smooth[strip_faces] - np.tile(disc["ramp_slope"], 2)[strip_vertex][..., None] * np.tile(radial, (2, 1))[strip_vertex]
    corner_normals /= np.linalg.norm(corner_normals, axis=-1, keepdims=True)
    parent_normals = corner_normals.reshape(-1, 3) @ parent_matrix[:3, :3].T
    parent_normals /= np.linalg.norm(parent_normals, axis=1, keepdims=True)
    mesh.CreateNormalsAttr([Gf.Vec3f(*v) for v in parent_normals.tolist()])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    st = UsdGeom.PrimvarsAPI(host).GetPrimvar("st")
    if st and st.HasValue():
        if st.GetInterpolation() != "faceVarying":
            raise ValueError(f"unsupported host UV interpolation: {st.GetInterpolation()}")
        uv = carry_face_varying(np.asarray(st.ComputeFlattened(), dtype=np.float64), host_corners, host_weights).reshape(-1, 2)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", st.GetTypeName(), UsdGeom.Tokens.faceVarying).Set([Gf.Vec2f(*v) for v in uv.tolist()])
    host_material = faces.material(next(iter(patch)))
    if not host_material:
        raise RuntimeError(f"host surface has no material: {host.GetPath()}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(host_material)
    copied, labels = _copy_semantics(host, mesh.GetPrim())
    mesh.GetPrim().CreateAttribute("anomaly:instance_id", Sdf.ValueTypeNames.String, custom=True).Set(anomaly_key)
    mesh.GetPrim().CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token, custom=True).Set(family)
    material_records, unsourced = {"intact_coating": {"path": str(host_material.GetPath()), "basis": "the host's own bound measured material, so intact cells shade exactly as the host"}}, {}
    for code, name in enumerate(LAYERS):
        members = np.flatnonzero(disc["face_class"] == code).tolist()
        if name == "intact_coating" or not members:
            continue
        spec = layer_materials.get(name)
        if spec is None:
            if name not in allow_unsourced:
                raise RuntimeError(f"{len(members)} faces of class {name} have no measured material; source its optical constants or declare the class unsourced")
            unsourced[name] = len(members)
            continue
        colour = layer_material_colour(spec["table"], cmf, illuminant, spec.get("formula_samples"))
        path = str(root_path.AppendChild("Looks").AppendChild("".join(part.title() for part in name.split("_"))))
        material = substrate_material(stage, path, colour["rgb_linear"], float(spec["roughness"]), Path(spec["table"]).name, float(spec["metallic"]))
        material.GetPrim().CreateAttribute("damage:layerClass", Sdf.ValueTypeNames.Token, custom=True).Set(name)
        subset = UsdGeom.Subset.Define(stage, mesh.GetPath().AppendChild(f"{''.join(part.title() for part in name.split('_'))}Faces"))
        subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
        subset.CreateIndicesAttr().Set(members)
        subset.CreateFamilyNameAttr().Set(UsdShade.Tokens.materialBind)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
        material_records[name] = {"path": path, "table": Path(spec["table"]).name, "table_sha256": hashlib.sha256(Path(spec["table"]).read_bytes()).hexdigest(), "rgb_linear": [float(v) for v in colour["rgb_linear"]],
                                  "roughness": float(spec["roughness"]), "roughness_basis": spec.get("roughness_basis"), "metallic": float(spec["metallic"]), "faces": len(members), "shader": "OmniPBR.mdl"}
    if len(material_records) > 1:
        UsdGeom.Subset.SetFamilyType(mesh, UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
    removed = sorted(int(face) for face in patch)
    holes, host_change = override_host_faces(stage, host.GetPath(), source, removed)
    layer.customLayerData = {"anomaly_instance_id": anomaly_key, "family": family, "physics_case": field.case, "subtree_root": str(root_path), "host_prim": str(host.GetPath()), **(custom_data or {})}
    layer.documentation = f"Isolated damage layer {anomaly_key}: {family} on {host.GetPath()}, from physics case {field.case}"
    layer.Save()
    counts = {name: int(np.count_nonzero(disc["face_class"] == code)) for code, name in enumerate(LAYERS)}
    record = {"layer": layer_path.name, "layer_sha256": hashlib.sha256(layer_path.read_bytes()).hexdigest(), "subtree_root": str(root_path), "patch_prim": str(mesh.GetPath()), "host_prim": str(host.GetPath()),
              "host_hole_faces": removed, "host_holes_after": holes, "host_change": host_change, "host_material": str(host_material.GetPath()), "vertices": int(len(local)), "faces": int(len(disc["faces"])), "n_theta": disc["n_theta"],
              "n_rings": disc["n_rings"], "vertex_spacing_m": disc["spacing_m"], "mesh_cell_fraction": disc["mesh_cell_fraction"], "map_order": disc["map_order"], "faces_per_class": counts, "faces_without_measured_optics": unsourced, "materials": material_records,
              "projected_area_error_m2": disc["projected_area_error_m2"], "ramp": disc["ramp"], "max_displacement_m": float(np.abs(disc["z_m"]).max()), "min_displacement_m": float(disc["z_m"].min()),
              "site_translate_parent": site_parent.tolist(), "local_extent_m": float(np.abs(local).max() * units), "points_precision": "float32 relative to a double-precision site translate",
              "float32_step_at_local_extent_m": float(np.spacing(np.float32(np.abs(local).max())) * units), "semantic_attributes": copied, "semantic_class_labels": labels, "units_m": units,
              "cut_faces": disc["cut_faces"], "cut_radius_m": disc["cut_radius_m"], "edge_rule": disc["edge_rule"]}
    print(f"[damage layer] key={anomaly_key} layer={layer_path.name} subtree={root_path} vertices={record['vertices']} faces={record['faces']} spacing_m={record['vertex_spacing_m']:.4g} classes={counts} host_holes={removed} host_change={host_change} unsourced={unsourced}", flush=True)
    return record


def covers_every_face(mesh: UsdGeom.Mesh, faces) -> bool:
    """True when the host's existing holes and the given faces together hole every face of the mesh."""
    count = len(mesh.GetFaceVertexCountsAttr().Get() or [])
    return count > 0 and len(set(int(f) for f in (mesh.GetHoleIndicesAttr().Get() or [])) | set(int(f) for f in faces)) >= count


def override_host_faces(stage: Usd.Stage, host_path: Sdf.Path, source: UsdGeom.Mesh, removed: list[int]) -> tuple[list[int], str]:
    """Hole the replaced faces on the host, or hide the host when the replacement covers every face; returns the hole list and which change was authored."""
    holes = sorted(set(list(source.GetHoleIndicesAttr().Get() or []) + list(removed)))
    over = UsdGeom.Mesh(stage.OverridePrim(host_path))
    # a mesh whose every face is a hole has no topology the RTX renderer accepts ("Invalid mesh topology ... Geometry will be ignored")
    if covers_every_face(source, removed):
        over.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        return [], "hidden"
    over.CreateHoleIndicesAttr().Set(holes)
    return holes, "holes"


def layer_isolation(layer_path: Path, subtree_root: str, host_prim: str, host_properties: tuple[str, ...] = ("holeIndices", "visibility")) -> dict:
    """Every opinion in a damage layer sits under its subtree, except empty ancestor overs and the named host properties."""
    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    root, host = Sdf.Path(subtree_root), Sdf.Path(host_prim)
    inside, outside, violations = [], [], []

    def visit(path):
        if not path.IsPrimPath():
            return
        spec = layer.GetPrimAtPath(path)
        if path.HasPrefix(root):
            inside.append(str(path))
            return
        outside.append(str(path))
        names = [prop.name for prop in spec.properties]
        if path == host:
            extra = sorted(set(names) - set(host_properties))
            if extra or spec.specifier != Sdf.SpecifierOver:
                violations.append({"path": str(path), "specifier": str(spec.specifier), "properties": names})
        elif not (root.HasPrefix(path) or host.HasPrefix(path)) or names or spec.specifier != Sdf.SpecifierOver or spec.variantSets:
            violations.append({"path": str(path), "specifier": str(spec.specifier), "properties": names})

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return {"layer": Path(layer_path).name, "subtree_root": subtree_root, "specs_inside": len(inside), "specs_outside": outside, "violations": violations, "sublayers": list(layer.subLayerPaths),
            "status": "PASS" if not violations and not list(layer.subLayerPaths) else "FAIL"}


def _value_digest(value) -> str:
    """Digest of a composed attribute value, array bytes where the value is an array."""
    if value is None:
        return "none"
    try:
        array = np.asarray(value)
        if array.dtype != object and array.size > 1:
            return hashlib.sha256(array.tobytes()).hexdigest()
    except (TypeError, ValueError):
        pass
    return hashlib.sha256(repr(value).encode()).hexdigest()


def _like(original, array: np.ndarray):
    """An expected value in the shape the composed attribute holds: the original's dtype, and the original's array type when the digest reads its repr."""
    array = np.asarray(array, dtype=np.asarray(original).dtype)
    return type(original)(array.tolist()) if array.size <= 1 else array


def realized_expectation(healthy: Usd.Stage, path: Sdf.Path, name: str, host_holes: dict[str, list[int]]):
    """The value an attribute takes when a declared host's hole faces are removed from its topology instead of listed as holes, read from the healthy composition; None when the attribute is not part of that realization."""
    prim = healthy.GetPrimAtPath(path)
    subset = prim.IsA(UsdGeom.Subset)
    host_path = prim.GetParent().GetPath() if subset else path
    if str(host_path) not in host_holes:
        return None
    host = UsdGeom.Mesh(healthy.GetPrimAtPath(host_path))
    counts = np.asarray(host.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    removed = np.unique(np.r_[np.asarray(host.GetHoleIndicesAttr().Get() or [], dtype=np.int64), np.asarray(host_holes[str(host_path)], dtype=np.int64)])
    keep = np.ones(len(counts), dtype=bool)
    keep[removed] = False
    corners = np.repeat(keep, counts)
    value = prim.GetAttribute(name).Get()
    if subset:
        if name != "indices" or UsdGeom.Subset(prim).GetElementTypeAttr().Get() != UsdGeom.Tokens.face or value is None:
            return None
        members = np.asarray(value, dtype=np.int64)
        return _like(value, (np.cumsum(keep) - 1)[members[keep[members]]])
    if name == "holeIndices":
        return Vt.IntArray([])
    if value is None:
        return None
    if name == "faceVertexCounts":
        return _like(value, counts[keep])
    if name == "faceVertexIndices":
        return _like(value, np.asarray(value)[corners])
    if name == "normals":
        interpolation = host.GetNormalsInterpolation()
    elif name.startswith("primvars:"):
        primvar = UsdGeom.Primvar(prim.GetAttribute(name.removesuffix(":indices")))
        if not primvar or (primvar.IsIndexed() and not name.endswith(":indices")):
            return None  # an indexed primvar keeps its value table; its indices attribute carries the change
        interpolation = primvar.GetInterpolation()
    else:
        return None
    if interpolation == UsdGeom.Tokens.faceVarying:
        return _like(value, np.asarray(value)[corners])
    if interpolation == UsdGeom.Tokens.uniform:
        return _like(value, np.asarray(value)[keep])
    return None


def composed_diff(healthy_stage: Path, damaged_stage: Path, subtree_roots: list[str], host_holes: dict[str, list[int]]) -> dict:
    """Compare every prim, attribute value and relationship of the healthy and damaged compositions: damaged-only prims must sit under a damage subtree and the only changed values the declared host holes."""
    healthy, damaged = Usd.Stage.Open(str(healthy_stage)), Usd.Stage.Open(str(damaged_stage))
    roots = [Sdf.Path(p) for p in subtree_roots]
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    healthy_paths = {prim.GetPath() for prim in healthy.Traverse(predicate)}
    damaged_paths = {prim.GetPath() for prim in damaged.Traverse(predicate)}
    added = sorted(str(p) for p in damaged_paths - healthy_paths)
    stray = [p for p in added if not any(Sdf.Path(p).HasPrefix(r) for r in roots)]
    missing = sorted(str(p) for p in healthy_paths - damaged_paths)
    changed, label_prims, attributes = [], 0, 0
    for path in sorted(healthy_paths & damaged_paths):
        a, b = healthy.GetPrimAtPath(path), damaged.GetPrimAtPath(path)
        if a.GetTypeName() != b.GetTypeName() or a.IsActive() != b.IsActive():
            changed.append({"path": str(path), "what": "type or active"})
        names_a = {attr.GetName() for attr in a.GetAttributes()}
        names_b = {attr.GetName() for attr in b.GetAttributes()}
        if names_a != names_b:
            changed.append({"path": str(path), "what": "attribute set", "added": sorted(names_b - names_a), "removed": sorted(names_a - names_b)})
        if any(name.startswith("semantic") for name in names_a):
            label_prims += 1
        for name in sorted(names_a & names_b):
            attributes += 1
            va, vb = a.GetAttribute(name).Get(), b.GetAttribute(name).Get()
            if _value_digest(va) == _value_digest(vb):
                continue
            if name == "holeIndices" and str(path) in host_holes:
                expected = sorted(set(list(va or [])) | set(host_holes[str(path)]))
                if sorted(int(v) for v in vb) == expected:
                    continue
            if name == "visibility" and str(path) in host_holes and vb == UsdGeom.Tokens.invisible and covers_every_face(UsdGeom.Mesh(a), host_holes[str(path)]):
                continue
            realized = realized_expectation(healthy, path, name, host_holes)
            if realized is not None and _value_digest(realized) == _value_digest(vb):
                continue
            changed.append({"path": str(path), "what": f"attribute {name}"})
        for rel in a.GetRelationships():
            other = b.GetRelationship(rel.GetName())
            if not other or list(rel.GetTargets()) != list(other.GetTargets()):
                changed.append({"path": str(path), "what": f"relationship {rel.GetName()}"})
    return {"healthy_prims": len(healthy_paths), "damaged_prims": len(damaged_paths), "added_prims": len(added), "added_outside_subtrees": stray, "missing_prims": missing,
            "attributes_compared": attributes, "label_prims_compared": label_prims, "changed_outside_declared": changed, "declared_host_hole_changes": {k: len(v) for k, v in host_holes.items()},
            "status": "PASS" if not stray and not missing and not changed else "FAIL"}
