"""Sunshield tear scene: the pd_tear_v1 peridynamic film re-solved for the recorded tear at design tension and for a tear arrested at a rip-stop strip, the cut and its opening read from the solved bonds and displacement, written through both layer-1 meshes as one film, with the camera-line and see-through tests."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import cupy as cp  # ray casts and buffer counts on the allocated GPU
import numpy as np  # host geometry and USD array bridging
import warp as wp  # the pd_membrane kernels, launched step by step
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # author the isolated cut layers

from dtlib import damage_layer as dl
from dtlib import pd_membrane as pm
from programs.anomaly_surface import EPS, MARGIN, _locate, grow_patch
from programs.anomaly_visibility import _segment_hits

RAY_CHUNK = int(os.environ.get("DT_TEAR_RAY_CHUNK", "4096"))  # triangles per GPU block in the ray casts, sized so rays times block stays inside the slice budget
RAY_BATCH = int(os.environ.get("DT_TEAR_RAY_BATCH", "512"))  # rays per GPU batch in the ray casts
AREA_RTOL = float(os.environ.get("DT_TEAR_AREA_RTOL", "1e-6"))  # relative agreement of the cut mesh area with the patch area less the opening


def lattice(sheet, e_pa: float, rho: float, thickness: float, tear_energy: float, knobs: dict) -> dict:
    """Bond constants, explicit step, damping and wave crossing of one sheet, by the expressions pd_membrane.Sheet.run uses."""
    c, s0 = pm.lattice_constants(e_pa, thickness, sheet.h, sheet.offsets, tear_energy)
    v0 = sheet.h**2 * thickness
    k_bond = c * v0 * v0
    mass = rho * v0
    ksum = float(sum(k_bond * 2.0 / (sheet.h * np.hypot(*o)) for o in sheet.offsets)) * float(sheet.w_host.max())
    dt = knobs["dt_frac"] * np.sqrt(2.0 * mass / ksum)
    wave = np.sqrt(e_pa / rho)
    crossing = sheet.nx * sheet.h / wave
    return {"c": c, "s0": s0, "k_bond": k_bond, "mass": mass, "dt": dt, "crossing": crossing, "damp": 1.0 / (knobs["damping_crossings"] * crossing)}


def _step(sheet, k: dict, load: float, snag: float) -> None:
    """One explicit step under traction loading, with the pd_membrane kernels."""
    wp.launch(pm._bond_forces, dim=len(sheet.x0), inputs=[sheet.x, sheet.u, sheet.w, sheet.nx, sheet.ny, sheet.off, sheet.broken, k["k_bond"], k["s0"], sheet.f], device=sheet.device)
    wp.launch(pm._integrate, dim=len(sheet.x0), inputs=[sheet.x, sheet.u, sheet.v, sheet.f, sheet.fext, sheet.fsnag, sheet.w, sheet.fixed, k["mass"], k["dt"], k["damp"], 0.0, load, snag], device=sheet.device)


def arrest_run(sheet, e_pa: float, rho: float, thickness: float, tear_energy: float, strain_target: float, knobs: dict, snag_knobs: dict, snag_max_n: float, stop_half_m: float, log=None) -> dict:
    """The pd_tear_v1 snag run, step for step, until the tear passes the strip's near edge; the snag is then held at that force, released to zero and the film settles under the design tension alone."""
    if sheet.loading != "traction":
        raise ValueError("the arrest run applies the design tension as an edge traction")
    k = lattice(sheet, e_pa, rho, thickness, tear_energy, knobs)
    n_ramp, n_hold = int(snag_knobs["ramp_crossings"] * k["crossing"] / k["dt"]), int(snag_knobs["hold_crossings"] * k["crossing"] / k["dt"])
    stress_target = e_pa * strain_target / (1 - 1 / 3)
    load = stress_target * thickness
    rows, arrest = [], None
    for step in range(n_ramp + n_hold):
        ramp = min(1.0, (step + 1) / n_ramp)
        snag = snag_max_n * max(0.0, (step - n_ramp) / max(n_hold, 1))
        _step(sheet, k, stress_target * ramp * thickness, snag)
        if step % snag_knobs["record_every"] == 0 or step == n_ramp + n_hold - 1:
            row = {"phase": "snag_ramp", "step": step, "time_s": step * k["dt"], "snag_n": snag, "crack_half_m": sheet.crack_half_length(snag_knobs["damage_onset"])}
            rows.append(row)
            if log is not None:
                log(row)
            if row["crack_half_m"] > stop_half_m:
                arrest = {"step": step, "snag_n": snag}
                break
    if arrest is None:
        raise RuntimeError(f"the tear never passed {stop_half_m} m within the snag ramp to {snag_max_n} N")
    n_settle, n_release = int(knobs["hold_crossings"] * k["crossing"] / k["dt"]), int(knobs["ramp_crossings"] * k["crossing"] / k["dt"])
    held = None
    phases = (("snag_hold", n_settle, lambda i: arrest["snag_n"]), ("snag_release", n_release, lambda i: arrest["snag_n"] * (1 - (i + 1) / n_release)), ("settle", n_settle, lambda i: 0.0))
    step = arrest["step"]
    for name, count, force in phases:
        for i in range(count):
            step += 1
            snag = force(i)
            _step(sheet, k, load, snag)
            if i % snag_knobs["record_every"] == 0 or i == count - 1:
                row = {"phase": name, "step": step, "time_s": step * k["dt"], "snag_n": snag, "crack_half_m": sheet.crack_half_length(snag_knobs["damage_onset"])}
                rows.append(row)
                if log is not None:
                    log(row)
        if name == "snag_hold":
            held = sheet.u.numpy().astype(np.float64).copy()
    return {"rows": rows, "arrest": arrest, "u_snag_held": held, "lattice": k, "steps": step + 1, "n_ramp": n_ramp, "n_hold": n_hold, "n_settle": n_settle, "n_release": n_release}


def static_run(sheet, e_pa: float, rho: float, thickness: float, tear_energy: float, strain_target: float, knobs: dict) -> dict:
    """The pd_tear_v1 design-tension run (pd_membrane.Sheet.run) and the settled displacement it leaves."""
    rows, info = sheet.run(e_pa, rho, thickness, tear_energy, strain_target, knobs)
    return {"rows": rows, "info": {k: v for k, v in info.items() if k != "frames"}, "u": sheet.u.numpy().astype(np.float64)}


def cut_from_bonds(sheet, u_tear: np.ndarray) -> dict:
    """Cut extent from where every broken bond crosses the slit plane, the displacement of the two face rows along it, and the bonds broken off that plane with their largest distance from it."""
    nx, ny, h = sheet.nx, sheet.ny, sheet.h
    broken = sheet.broken.numpy()
    lower, upper = ny // 2 - 1, ny // 2
    xy = sheet.x0.astype(np.float64)
    ix, iy = np.arange(len(xy)) % nx, np.arange(len(xy)) // nx
    crossings, off_plane, off_reach = [], 0, 0.0
    for kk, (oi, oj) in enumerate(sheet.offsets):
        jx, jy = ix + oi, iy + oj
        ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
        j = np.where(ok, jy * nx + jx, 0)
        hit = (broken[:, kk] == 1) & ok
        cross = hit & (np.sign(xy[:, 1]) != np.sign(xy[j, 1]))
        t = xy[cross, 1] / (xy[cross, 1] - xy[j[cross], 1])
        crossings.append(xy[cross, 0] + t * (xy[j[cross], 0] - xy[cross, 0]))
        same = hit & ~cross
        off_plane += int(np.count_nonzero(same))
        if same.any():
            off_reach = max(off_reach, float(np.abs(np.r_[xy[same, 1], xy[j[same], 1]]).max()))
    xc = np.sort(np.concatenate(crossings))
    if not len(xc):
        raise RuntimeError("no bond across the slit plane is broken")
    largest_gap = float(np.diff(xc).max()) if len(xc) > 1 else 0.0
    x_min, x_max = float(xc[0]), float(xc[-1])
    # the faces are the nearest rows outside every bond broken off the slit plane, so a crack that wanders between rows inside that band is measured whole
    rows_y = xy[np.arange(ny) * nx, 1]
    upper = int(np.flatnonzero(rows_y > off_reach + 1e-12)[0])
    lower = int(np.flatnonzero(rows_y < -off_reach - 1e-12)[-1])
    x = xy[lower * nx + np.arange(nx), 0]
    columns = np.flatnonzero((x > x_min) & (x < x_max))
    u = u_tear.reshape(ny, nx, 2)
    return {"x": x, "columns": columns, "crossings": int(len(xc)), "largest_crossing_gap_m": largest_gap, "contiguous": largest_gap <= h * (1 + 1e-6), "x_min_m": x_min, "x_max_m": x_max,
            "centre_m": 0.5 * (x_min + x_max), "half_m": 0.5 * (x_max - x_min), "half_rule": "half the span between the outermost points where broken bonds cross the slit plane",
            "top": u[upper], "bottom": u[lower], "cod_m": u[upper, :, 1] - u[lower, :, 1], "face_rows_y_m": [float(rows_y[lower]), float(rows_y[upper])],
            "face_rule": "opening between the nearest node rows outside every bond broken off the slit plane", "off_plane_broken_bonds": off_plane, "off_plane_reach_m": off_reach, "spacing_m": h}


class TearField:
    """Displacement the tear adds to the healthy film, sampled bilinearly on the side of the slit plane a point lies on."""

    def __init__(self, sheet, u_tear: np.ndarray, cut: dict):
        self.h, self.nx, self.ny = sheet.h, sheet.nx, sheet.ny
        self.g0 = float(sheet.x0[0, 0])
        self.u = u_tear.reshape(self.ny, self.nx, 2)
        self.centre, self.half = cut["centre_m"], cut["half_m"]
        self.lower_y, self.upper_y = cut["face_rows_y_m"]
        self.half_side = float(np.abs(sheet.x0).max())

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Displacement at tear-frame points; points between the cut's face rows take the face row on their side, so the broken band never mixes into either face, while beyond the tips, where the film is whole, they take the mean of both."""
        xt = np.atleast_1d(np.asarray(x, dtype=np.float64))
        yt = np.atleast_1d(np.asarray(y, dtype=np.float64))
        upper, lower = self._side(xt, np.maximum(yt, self.upper_y)), self._side(xt, np.minimum(yt, self.lower_y))
        between = (yt < self.upper_y) & (yt > self.lower_y) & (np.abs(xt) >= self.half)
        return np.where(between[:, None], 0.5 * (upper + lower), np.where((yt >= 0)[:, None], upper, lower))

    def _side(self, xt: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Bilinear sample of the nodal field at tear-frame points."""
        xs = xt + self.centre
        if np.any(np.abs(xs) > self.half_side) or np.any(np.abs(ys) > self.half_side):
            raise RuntimeError(f"a sample lies outside the solved sheet of half-side {self.half_side} m")
        fx, fy = (xs - self.g0) / self.h, (ys - self.g0) / self.h
        i0 = np.clip(np.floor(fx).astype(np.int64), 0, self.nx - 2)
        j0 = np.clip(np.floor(fy).astype(np.int64), 0, self.ny - 2)
        tx, ty = (fx - i0)[:, None], (fy - j0)[:, None]
        u = self.u
        return (1 - tx) * (1 - ty) * u[j0, i0] + tx * (1 - ty) * u[j0, i0 + 1] + (1 - tx) * ty * u[j0 + 1, i0] + tx * ty * u[j0 + 1, i0 + 1]


def face_functions(cut: dict) -> tuple:
    """Upper- and lower-face displacement along the cut in tear coordinates, closing at both tips onto the mean of the face rows at the first intact column."""
    x = cut["x"] - cut["centre_m"]
    cols = cut["columns"]
    half = cut["half_m"]
    left, right = cols[0] - 1, cols[-1] + 1
    if left < 0 or right >= len(x):
        raise RuntimeError("the cut reaches the sheet edge")
    tip_left = 0.5 * (cut["top"][left] + cut["bottom"][left])
    tip_right = 0.5 * (cut["top"][right] + cut["bottom"][right])
    knots = np.concatenate(([-half], x[cols], [half]))
    top = np.vstack((tip_left, cut["top"][cols], tip_right))
    bottom = np.vstack((tip_left, cut["bottom"][cols], tip_right))
    if np.any(np.diff(knots) <= 0):
        raise RuntimeError("the face-row columns do not lie strictly inside the cut")

    def along(table):
        return lambda q: np.stack([np.interp(q, knots, table[:, a]) for a in (0, 1)], axis=1)
    return along(top), along(bottom)


def cut_mesh(cut: dict, field: TearField, faces, frame, evaluation, ring_margin_m: float, spacing_m: float) -> dict:
    """Tangent-plane micro-mesh of a host patch with the tear cut out: elliptic rings around the opening out to the ring margin beyond the tips, joined to the patch boundary, every vertex moved by the solved displacement and laid on the host surface."""
    units = faces.units
    half = cut["half_m"]
    top_fn, bottom_fn = face_functions(cut)
    n_nu = 2 * max(2, math.ceil(math.pi * half / spacing_m))
    nu = 2 * np.pi * np.arange(n_nu) / n_nu
    x0 = half * np.cos(nu)
    upper_face = np.sin(nu) > 1e-12
    d0 = np.where(upper_face[:, None], top_fn(x0), bottom_fn(x0))
    ring0 = np.stack((x0, np.zeros_like(x0)), axis=1) + d0
    b_outer = math.sqrt((half + ring_margin_m) ** 2 - half**2)
    n_rings = max(1, math.ceil(b_outer / spacing_m))
    minor = np.linspace(spacing_m, b_outer, n_rings)
    rings_ref, rings = [], [ring0]
    for b in minor:
        mu = math.asinh(b / half)
        ref = np.stack((half * math.cosh(mu) * np.cos(nu), half * math.sinh(mu) * np.sin(nu)), axis=1)
        rings_ref.append(ref)
        rings.append(ref + field.sample(ref[:, 0], ref[:, 1]))
    outer_ref = rings_ref[-1]
    loop_xy, loop = evaluation["loop_xy"], evaluation["loop"]
    theta = np.arctan2(outer_ref[:, 1], outer_ref[:, 0])
    angles = np.sort(np.concatenate((theta, np.arctan2(loop_xy[:, 1], loop_xy[:, 0]))))
    angles = angles[np.concatenate(([True], np.diff(angles) > dl.GEOMETRY_EPS))]
    boundary_xy, boundary_world, boundary_r = dl._boundary_ring(loop_xy, faces.weld_position[loop], angles)
    reach = np.interp(np.mod(theta + np.pi, 2 * np.pi), np.mod(angles + np.pi, 2 * np.pi), boundary_r, period=2 * np.pi)
    if not np.all(reach * units > np.hypot(outer_ref[:, 0], outer_ref[:, 1]) * (1 + 1e-9)):
        raise RuntimeError(f"the elliptic rings reach the patch boundary (inscribed {evaluation['inscribed_radius'] * units:.4g} m, ring semi-major {half + ring_margin_m:.4g} m); grow the patch")
    # vertices: boundary ring, then rings outer to inner, the opening ring last
    m = len(boundary_xy)
    stack = [boundary_xy * units] + rings[::-1]
    xy_m = np.concatenate(stack)
    ring_start = {}
    offset = m
    for k in range(n_rings, -1, -1):
        ring_start[k] = offset
        offset += n_nu
    tris = []
    for k in range(n_rings):
        a, b = ring_start[k], ring_start[k + 1]
        for j in range(n_nu):
            jn = (j + 1) % n_nu
            tris.append((a + j, b + jn, a + jn))
            tris.append((a + j, b + j, b + jn))
    # zipper the outer elliptic ring onto the boundary ring by angle
    a0 = ring_start[n_rings]
    a_ang = np.unwrap(theta)
    a_ang = a_ang - a_ang[0] + theta[0]
    b_raw = np.arctan2(boundary_xy[:, 1], boundary_xy[:, 0])
    start = int(np.argmin(np.mod(b_raw - theta[0], 2 * np.pi)))
    order = np.roll(np.arange(m), -start)
    b_ang = theta[0] + np.mod(b_raw[order] - theta[0], 2 * np.pi)
    i = j = 0
    while i < n_nu or j < m:
        a_next = a_ang[i + 1] if i + 1 < n_nu else a_ang[0] + 2 * np.pi
        b_next = b_ang[j + 1] if j + 1 < m else b_ang[0] + 2 * np.pi
        ai, ain = a0 + i % n_nu, a0 + (i + 1) % n_nu
        bj, bjn = int(order[j % m]), int(order[(j + 1) % m])
        if i < n_nu and (j >= m or a_next <= b_next):
            tris.append((ai, bj, ain))
            i += 1
        else:
            tris.append((ai, bj, bjn))
            j += 1
    tris = np.asarray(tris, dtype=np.int64)
    p = xy_m[tris]
    signed = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    if np.any(signed <= 0):
        bad = np.flatnonzero(signed <= 0)[:4]
        raise RuntimeError(f"cut mesh invalid: {int(np.count_nonzero(signed <= 0))} inverted or degenerate faces of {len(tris)}; first {tris[bad].tolist()} at {np.round(p[bad], 9).tolist()} (boundary {m}, ring starts {ring_start})")
    o = xy_m[ring_start[0]:ring_start[0] + n_nu]
    opening_area = 0.5 * float(np.sum(o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]))
    patch_area = evaluation["polygon_area"] * units**2
    area_error = abs(float(signed.sum()) + opening_area - patch_area) / patch_area
    if area_error > AREA_RTOL:
        raise RuntimeError(f"cut mesh area {signed.sum():.9g} m2 plus opening {opening_area:.3g} m2 differs from the patch {patch_area:.9g} m2 by {area_error:.3g} relative")
    which, weights = _locate(xy_m / units, evaluation["tri_xy"])
    triangles = evaluation["triangles"]
    world = np.einsum("pk,pkd->pd", weights, faces.tri_world[triangles][which])
    world[:m] = boundary_world
    inside_sheet = np.all(np.abs(boundary_xy[:, 0] * units + field.centre) <= field.half_side) and np.all(np.abs(boundary_xy[:, 1] * units) <= field.half_side)
    boundary_field = field.sample(boundary_xy[:, 0] * units, boundary_xy[:, 1] * units) if inside_sheet else None
    cod = (d0[1:n_nu // 2, 1] - d0[n_nu - 1:n_nu // 2:-1, 1])
    return {"xy_m": xy_m, "world": world, "faces": tris, "corners": faces.tri_corner[triangles][which], "weights": weights, "n_nu": n_nu, "n_rings": n_rings, "boundary_vertices": m,
            "xy": xy_m / units, "tri_xy": evaluation["tri_xy"], "tri_corner": faces.tri_corner[triangles],
            "ring_start": ring_start, "opening_ring": (ring_start[0], ring_start[0] + n_nu), "opening_area_m2": opening_area, "opening_x_m": x0[1:n_nu // 2], "opening_cod_m": cod,
            "cod_max_m": float(cod.max()), "cod_min_m": float(cod.min()), "half_m": half, "ring_margin_m": ring_margin_m, "ring_spacing_m": spacing_m, "outer_semi_major_m": half + ring_margin_m,
            "area_rel_error": area_error, "patch_area_m2": patch_area, "faces_count": len(tris), "vertices": len(xy_m),
            "displacement_max_m": float(np.abs(np.concatenate([r - q for r, q in zip(rings[1:], rings_ref, strict=False)])).max()) if rings_ref else 0.0,
            "boundary_displacement_dropped_max_m": float(np.abs(boundary_field).max()) if boundary_field is not None else None,
            "rule": "opening ring at the cut, upper and lower faces moved by their solved face-row displacement; elliptic rings sampled from the solved field on their own side of the slit plane; the patch boundary keeps the host vertices"}


def write_cut_layer(layer_path: Path, source_stage: Path, faces, frame, patch, mesh: dict, anomaly_key: str, family: str, custom_data: dict | None = None) -> dict:
    """Author one isolated cut layer over a composed source stage: the cut micro-mesh under its own subtree beside the host, with the host's material, normals, UVs and semantics, and the host patch faces as holes."""
    layer_path = Path(layer_path)
    layer_path.parent.mkdir(parents=True, exist_ok=True)
    if layer_path.exists():
        layer_path.unlink()
    layer = Sdf.Layer.CreateNew(str(layer_path))
    session = Sdf.Layer.CreateAnonymous("cut_compose")
    session.subLayerPaths = [str(layer_path), str(source_stage)]
    stage = Usd.Stage.Open(session)
    stage.SetEditTarget(Usd.EditTarget(layer))
    host = stage.GetPrimAtPath(faces.prim.GetPath())
    parent = host.GetParent()
    if host.IsInstanceProxy() or parent.IsInstanceProxy() or parent.IsInstance():
        raise RuntimeError(f"host {host.GetPath()} sits inside an instance; a cut subtree cannot be authored beside it")
    units = faces.units
    parent_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(parent), dtype=np.float64)
    inverse = np.linalg.inv(parent_matrix)
    site_parent = (np.r_[np.asarray(frame[0], dtype=np.float64), 1.0] @ inverse)[:3]
    local = (np.c_[mesh["world"], np.ones(len(mesh["world"]))] @ inverse)[:, :3] - site_parent
    root_path = parent.GetPath().AppendChild(f"Damage_{anomaly_key}")
    root = UsdGeom.Xform.Define(stage, root_path)
    root.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*site_parent.tolist()))
    root.GetPrim().CreateAttribute("anomaly:instance_id", Sdf.ValueTypeNames.String, custom=True).Set(anomaly_key)
    root.GetPrim().CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token, custom=True).Set(family)
    out = UsdGeom.Mesh.Define(stage, root_path.AppendChild("Patch"))
    out.CreatePointsAttr([Gf.Vec3f(*v) for v in local.tolist()])
    out.CreateFaceVertexCountsAttr([3] * len(mesh["faces"]))
    out.CreateFaceVertexIndicesAttr(mesh["faces"].ravel().tolist())
    out.CreateSubdivisionSchemeAttr().Set("none")
    source = UsdGeom.Mesh(host)
    out.CreateDoubleSidedAttr().Set(bool(source.GetDoubleSidedAttr().Get()))
    out.CreateExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(out, Usd.TimeCode.Default()))
    normal = np.asarray(frame[3], dtype=np.float64)
    # each micro-face reads the host's face-varying normals and UVs inside the one host triangle holding it, so the film shades as the host outside the opening
    host_corners, host_weights = dl.face_host_corners(mesh["xy"], mesh["faces"], mesh["tri_xy"], mesh["tri_corner"])
    source_normals = source.GetNormalsAttr().Get()
    if source_normals:
        if source.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying:
            raise ValueError(f"unsupported host normal interpolation: {source.GetNormalsInterpolation()}")
        world_normals = np.asarray(source_normals, dtype=np.float64) @ np.linalg.inv(faces.matrix[:3, :3]).T
        smooth = dl.carry_face_varying(world_normals, host_corners, host_weights)
    else:
        smooth = np.broadcast_to(normal, (*mesh["faces"].shape, 3)).copy()
    parent_normals = smooth.reshape(-1, 3) @ parent_matrix[:3, :3].T
    parent_normals /= np.linalg.norm(parent_normals, axis=1, keepdims=True)
    out.CreateNormalsAttr([Gf.Vec3f(*v) for v in parent_normals.tolist()])
    out.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    st = UsdGeom.PrimvarsAPI(host).GetPrimvar("st")
    if st and st.HasValue():
        if st.GetInterpolation() != "faceVarying":
            raise ValueError(f"unsupported host UV interpolation: {st.GetInterpolation()}")
        uv = dl.carry_face_varying(np.asarray(st.ComputeFlattened(), dtype=np.float64), host_corners, host_weights).reshape(-1, 2)
        UsdGeom.PrimvarsAPI(out).CreatePrimvar("st", st.GetTypeName(), UsdGeom.Tokens.faceVarying).Set([Gf.Vec2f(*v) for v in uv.tolist()])
    host_material = faces.material(next(iter(patch)))
    if not host_material:
        raise RuntimeError(f"host surface has no material: {host.GetPath()}")
    UsdShade.MaterialBindingAPI.Apply(out.GetPrim()).Bind(host_material)
    copied, labels = dl._copy_semantics(host, out.GetPrim())
    out.GetPrim().CreateAttribute("anomaly:instance_id", Sdf.ValueTypeNames.String, custom=True).Set(anomaly_key)
    out.GetPrim().CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token, custom=True).Set(family)
    removed = sorted(int(f) for f in patch)
    holes, host_change = dl.override_host_faces(stage, host.GetPath(), source, removed)
    layer.customLayerData = {"anomaly_instance_id": anomaly_key, "family": family, "subtree_root": str(root_path), "host_prim": str(host.GetPath()), **(custom_data or {})}
    layer.documentation = f"Isolated cut layer {anomaly_key}: {family} through {host.GetPath()}"
    layer.Save()
    record = {"layer": layer_path.name, "layer_sha256": hashlib.sha256(layer_path.read_bytes()).hexdigest(), "subtree_root": str(root_path), "patch_prim": str(out.GetPath()), "host_prim": str(host.GetPath()),
              "host_hole_faces": removed, "host_holes_after": holes, "host_change": host_change, "host_material": str(host_material.GetPath()), "vertices": int(len(local)), "faces": int(len(mesh["faces"])), "n_nu": mesh["n_nu"], "n_rings": mesh["n_rings"],
              "ring_spacing_m": mesh["ring_spacing_m"], "opening_area_m2": mesh["opening_area_m2"], "cod_max_m": mesh["cod_max_m"], "site_translate_parent": site_parent.tolist(), "local_extent_m": float(np.abs(local).max() * units),
              "points_precision": "float32 relative to a double-precision site translate", "float32_step_at_local_extent_m": float(np.spacing(np.float32(np.abs(local).max())) * units),
              "semantic_attributes": copied, "semantic_class_labels": labels, "units_m": units}
    print(f"[tear layer] key={anomaly_key} layer={layer_path.name} subtree={root_path} vertices={record['vertices']} faces={record['faces']} opening_m2={mesh['opening_area_m2']:.4g} cod_max_m={mesh['cod_max_m']:.4g} host_holes={len(removed)}", flush=True)
    return record


def ray_hit(faces, origin, direction, forward_only: bool = False) -> dict | None:
    """Nearest crossing of the line through origin along direction with a mesh's non-hole triangles, either side of the origin unless forward_only (dtlib.perforation)."""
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


def copy_site(copy_faces, film_frame, disc_diameter_m: float, max_faces: int) -> dict:
    """The coated copy's patch where the film normal through the film site meets it, with the film's tear direction carried into the copy's tangent plane and grown to hold the same disc (dtlib.perforation site_at_point)."""
    hit = ray_hit(copy_faces, film_frame[0], film_frame[3])
    if hit is None:
        raise RuntimeError(f"the film normal through {np.round(film_frame[0], 6).tolist()} misses {copy_faces.prim.GetPath()}")
    face = hit["face"]
    normal = copy_faces.face_normal[face]
    tangent = np.asarray(film_frame[1], dtype=np.float64) - (np.asarray(film_frame[1]) @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    frame = (hit["point"], tangent, np.cross(normal, tangent), normal)
    required = disc_diameter_m / 2 / MARGIN / copy_faces.units
    patch, evaluation = grow_patch(copy_faces, face, frame, required, max_faces)
    evaluation["required_radius"] = required
    return {"faces": copy_faces, "seed_face": face, "frame": frame, "patch": patch, "evaluation": evaluation, "offset_along_normal_m": hit["t"] * copy_faces.units,
            "normal_dot": float(normal @ np.asarray(film_frame[3]))}


def self_clear(meshes, site_point, position, tolerance_units: float) -> tuple[bool, list]:
    """Whether the host film's own meshes leave the site visible from a camera position, with each mesh's first crossing distance in scene units."""
    origin = np.asarray(position, dtype=np.float64)
    distance = float(np.linalg.norm(site_point - origin))
    crossings, clear = [], True
    for faces in meshes:
        hit = ray_hit(faces, origin, (site_point - origin) / distance, forward_only=True)
        crossings.append(None if hit is None else hit["t"])
        clear &= hit is None or hit["t"] >= distance - tolerance_units
    return clear, crossings


def readback_triangles(stage, patch_prim: str) -> tuple[np.ndarray, np.ndarray]:
    """World vertices and triangles of a written cut mesh read back through composition."""
    prim = stage.GetPrimAtPath(patch_prim)
    mesh = UsdGeom.Mesh(prim)
    local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    world = (np.c_[local, np.ones(len(local))] @ np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=np.float64))[:, :3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
    return world, world[faces]


def opening_samples(ring_world: np.ndarray, fractions: int) -> tuple[np.ndarray, np.ndarray]:
    """Points strictly inside the opening, across each pair of facing ring vertices, with the area each carries."""
    n = len(ring_world)
    top = ring_world[1:n // 2]
    bottom = ring_world[n - 1:n // 2:-1]
    centre = 0.5 * (top + bottom)
    along = np.linalg.norm(np.gradient(centre, axis=0), axis=1)
    width = np.linalg.norm(top - bottom, axis=1)
    f = (np.arange(fractions) + 0.5) / fractions
    points = top[:, None, :] + f[None, :, None] * (bottom - top)[:, None, :]
    weights = np.repeat((width * along / fractions)[:, None], fractions, axis=1)
    return points.reshape(-1, 3), weights.ravel()


def see_through(camera, points: np.ndarray, weights: np.ndarray, layer1_triangles: np.ndarray, behind_triangles: np.ndarray, behind_prims: np.ndarray, reach_units: float) -> dict:
    """Follow camera rays through the opening samples: a ray that meets either cut layer-1 mesh is blocked, and a clear ray reports the first surface behind layer 1."""
    camera = np.asarray(camera, dtype=np.float64)
    direction = points - camera
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    origins = np.repeat(camera[None], len(points), axis=0)
    ends = points + direction * reach_units

    def batched(a, b, triangles):
        parts = [_segment_hits(a[s:s + RAY_BATCH], b[s:s + RAY_BATCH], triangles, RAY_CHUNK) for s in range(0, len(a), RAY_BATCH)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    hit1, _ = batched(origins, ends, layer1_triangles)
    clear = ~np.isfinite(hit1)
    census = {}
    if clear.any():
        dist, which = batched(points[clear], ends[clear], behind_triangles)
        for d, w, a in zip(dist, which, weights[clear], strict=True):
            key = str(behind_prims[w]) if np.isfinite(d) and w >= 0 else "open_space"
            census[key] = census.get(key, 0.0) + float(a)
    total, clear_area = float(weights.sum()), float(weights[clear].sum())
    return {"samples": int(len(points)), "clear_samples": int(clear.sum()), "opening_area_m2": total, "clear_area_m2": clear_area, "clear_fraction": clear_area / total if total else 0.0, "behind_area_m2": census}


def layer1_prims(layer1_meshes: dict) -> dict:
    """The truth fields naming every layer-1 host a tear cuts and the replacement patch on each."""
    return {"prims": [mesh["prim"] for mesh in layer1_meshes.values()], "anomaly_prims": [mesh["anomaly_prim"] for mesh in layer1_meshes.values()]}


def behind_pixels(root: Path, view: str, prefixes: list[str], centre_px, radius_px: float) -> dict:
    """Pixels inside a disc around the projected tear whose instance belongs to a prim behind layer 1, from a capture's raw instance buffer."""
    import json

    root = Path(root)
    sidecar = json.loads((root / f"{view}.sidecar.json").read_text(encoding="utf-8"))
    labels = json.loads((root / sidecar["labels_json"]).read_text(encoding="utf-8"))["annotators"]["instance_id_segmentation"]["idToLabels"]
    ids = cp.asarray(np.load(root / sidecar["buffers"]["instance_id_segmentation"]["path"], allow_pickle=False))
    values = [int(k) for k, path in labels.items() if any(path == p or path.startswith(p + "/") for p in prefixes)]
    mask = cp.isin(ids, cp.asarray(values, dtype=ids.dtype)) if values else cp.zeros(ids.shape, dtype=bool)
    height, width = ids.shape
    yy, xx = cp.ogrid[:height, :width]
    u, v = (float(c) for c in centre_px)
    disc = (xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2 <= float(radius_px) ** 2
    return {"disc_pixels": int(cp.count_nonzero(disc)), "behind_pixels": int(cp.count_nonzero(mask & disc)), "radius_px": float(radius_px)}
