"""Surface detail at a declared physical scale: metres per texture unit measured from the bound meshes, tileable seam and crinkle height fields, tangent-space normal maps and roughness maps, generated on the device when one is granted."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

from dtlib.thinfilm import array_module


def _filters(xp: Any) -> Any:
    if xp is np:
        from scipy import ndimage
        return ndimage
    from cupyx.scipy import ndimage
    return ndimage


def _to_host(array: Any) -> np.ndarray:
    return array.get() if hasattr(array, "get") else np.asarray(array)


def _mesh_uv_ratio(mesh: UsdGeom.Mesh, xp: Any, faces: np.ndarray | None = None) -> tuple[float, float] | None:
    """World area and texture area of one mesh, or of the given faces of it, fan-triangulated; None when the mesh carries no usable st."""
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
    if not points or not counts or not indices or not primvar or not primvar.HasValue():
        return None
    st = np.asarray(primvar.ComputeFlattened(), dtype=np.float64)
    interpolation = primvar.GetInterpolation()
    world = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    pts = pts @ world[:3, :3] + world[3, :3]
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if interpolation == UsdGeom.Tokens.faceVarying:
        if len(st) != len(indices):
            return None
        uv_index = np.arange(len(indices))
    elif interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        if len(st) != len(pts):
            return None
        uv_index = indices
    else:
        return None
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    selected = np.ones(len(counts), dtype=bool)
    if faces is not None:
        selected[:] = False
        selected[np.asarray(faces, dtype=np.int64)] = True
    tri_a, tri_b, tri_c = [], [], []
    for size in np.unique(counts[(counts >= 3) & selected]):
        face_starts = starts[(counts == size) & selected]
        for corner in range(1, int(size) - 1):
            tri_a.append(face_starts)
            tri_b.append(face_starts + corner)
            tri_c.append(face_starts + corner + 1)
    if not tri_a:
        return None
    a, b, c = (np.concatenate(v) for v in (tri_a, tri_b, tri_c))
    p = xp.asarray(pts)
    t = xp.asarray(st)
    ia, ib, ic = (xp.asarray(indices[v]) for v in (a, b, c))
    ua, ub, uc = (xp.asarray(uv_index[v]) for v in (a, b, c))
    world_area = float(0.5 * xp.linalg.norm(xp.cross(p[ib] - p[ia], p[ic] - p[ia]), axis=1).sum())
    e1, e2 = t[ub] - t[ua], t[uc] - t[ua]
    uv_area = float(0.5 * xp.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())
    return world_area, uv_area


def metres_per_uv(stage: Usd.Stage, material_path: str, *, device: bool = False) -> dict[str, Any]:
    """The distribution over bound meshes of sqrt(world area / texture area), the metres one texture unit spans on the surface."""
    xp = array_module(device)
    ratios, skipped, meshes = [], 0, 0
    for prim in stage.Traverse():
        # a GeomSubset bound to the material is measured over its own faces of its parent mesh
        subset = prim.GetTypeName() == "GeomSubset"
        if not prim.IsA(UsdGeom.Mesh) and not subset:
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material or str(material.GetPath()) != material_path:
            continue
        meshes += 1
        if subset:
            faces = UsdGeom.Subset(prim).GetIndicesAttr().Get()
            areas = _mesh_uv_ratio(UsdGeom.Mesh(prim.GetParent()), xp, np.asarray(faces)) if faces and prim.GetParent().IsA(UsdGeom.Mesh) else None
        else:
            areas = _mesh_uv_ratio(UsdGeom.Mesh(prim), xp)
        if areas is None or areas[1] <= 0.0 or areas[0] <= 0.0:
            skipped += 1
            continue
        ratios.append(math.sqrt(areas[0] / areas[1]))
    if not ratios:
        raise ValueError(f"no mesh bound to {material_path}, nor any subset of one, carries a usable st primvar ({meshes} bound, {skipped} skipped)")
    values = np.asarray(ratios)
    return {
        "material": material_path,
        "meshes_bound": meshes,
        "meshes_measured": len(ratios),
        "meshes_skipped": skipped,
        "median_m": float(np.median(values)),
        "p25_m": float(np.percentile(values, 25)),
        "p75_m": float(np.percentile(values, 75)),
        "min_m": float(values.min()),
        "max_m": float(values.max()),
    }


def seam_height(size: int, period_px: float, width_px: float, *, device: bool = False) -> Any:
    """A tileable grid of raised-cosine troughs, depth one, at the given period and full width in pixels."""
    if period_px <= 0.0 or width_px <= 0.0:
        raise ValueError(f"period and width must be positive, got {period_px} and {width_px}")
    xp = array_module(device)
    coords = xp.arange(size, dtype=xp.float64)
    phase = xp.mod(coords, period_px)
    distance = xp.minimum(phase, period_px - phase)
    profile = xp.where(distance < width_px / 2.0, 0.5 * (1.0 + xp.cos(2.0 * xp.pi * distance / width_px)), 0.0)
    return -xp.maximum(profile[None, :], profile[:, None])


def cell_grid_colour(size: int, *, pitch_px: tuple[float, float], cell_px: tuple[float, float], clip_px: float, cell_rgb: tuple[float, float, float], gap_rgb: tuple[float, float, float], supersample: int = 4, device: bool = False) -> np.ndarray:
    """A tileable sRGB colour map of rectangular cells on a gap colour, the long side along u, both corners of one long side cropped, the cropped side alternating from one row of cells to the next."""
    (pitch_u, pitch_v), (cell_u, cell_v) = pitch_px, cell_px
    if not (0.0 < cell_u < pitch_u and 0.0 < cell_v < pitch_v):
        raise ValueError(f"cells {cell_px} px must sit inside their pitch {pitch_px} px with a gap left over")
    if not 0.0 <= clip_px < min(cell_u, cell_v) / 2.0:
        raise ValueError(f"corner crop {clip_px} px must be under half the cell's short side {min(cell_u, cell_v)} px")
    xp = array_module(device)
    # sub-pixel samples averaged in linear light, so a gap under a pixel wide renders as a thin line rather than aliasing
    coords = (xp.arange(size * supersample, dtype=xp.float64) + 0.5) / supersample
    u, v = xp.meshgrid(coords, coords)
    local_u, local_v = xp.mod(u, pitch_u), xp.mod(v, pitch_v)
    row = xp.floor(u / pitch_u).astype(xp.int64)
    # a row is the cells sharing one span along u; its cropped long side faces the other way from its neighbours'
    edge_v = xp.where(row % 2 == 0, local_v, cell_v - local_v)
    inside = (local_u < cell_u) & (local_v < cell_v)
    cropped = (local_u + edge_v < clip_px) | ((cell_u - local_u) + edge_v < clip_px)
    cell = (inside & ~cropped).astype(xp.float64)
    share = cell.reshape(size, supersample, size, supersample).mean(axis=(1, 3))[..., None]
    linear = share * xp.asarray(cell_rgb, dtype=xp.float64) + (1.0 - share) * xp.asarray(gap_rgb, dtype=xp.float64)
    encoded = xp.where(linear <= 0.0031308, 12.92 * linear, 1.055 * xp.power(xp.clip(linear, 0.0, 1.0), 1.0 / 2.4) - 0.055)
    return _to_host(xp.rint(xp.clip(encoded, 0.0, 1.0) * 255.0).astype(xp.uint8))


def crinkle_height(size: int, correlation_px: float, seed: int, *, device: bool = False) -> Any:
    """Tileable Gaussian-correlated relief of unit standard deviation, seeded from the project seed."""
    if correlation_px <= 0.0:
        raise ValueError(f"correlation length must be positive, got {correlation_px}")
    xp = array_module(device)
    rng = xp.random.default_rng(seed) if xp is np else xp.random.RandomState(seed)
    noise = rng.standard_normal((size, size)) if xp is np else rng.standard_normal((size, size), dtype=xp.float64)
    field = _filters(xp).gaussian_filter(noise, sigma=correlation_px, mode="wrap")
    field = field - field.mean()
    return field / field.std()


def height_to_normal(height: Any, strength: float) -> np.ndarray:
    """Tangent-space normal map, +Y up, encoded to eight-bit RGB from the height gradient scaled by strength."""
    xp = array_module(not isinstance(height, np.ndarray))
    gy, gx = xp.gradient(height)
    nx, ny, nz = -strength * gx, strength * gy, xp.ones_like(height)
    norm = xp.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = xp.stack([nx / norm, ny / norm, nz / norm], axis=-1)
    return _to_host(xp.clip(xp.rint((rgb * 0.5 + 0.5) * 255.0), 0, 255).astype(xp.uint8))


def decode_normal(rgb: np.ndarray) -> np.ndarray:
    """Unit tangent-space normals from an eight-bit map."""
    normal = np.asarray(rgb[..., :3], dtype=np.float64) / 255.0 * 2.0 - 1.0
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def blend_normals(base_rgb: np.ndarray, detail_rgb: np.ndarray) -> np.ndarray:
    """Whiteout blend of two tangent-space maps of equal size: xy add, z multiply, renormalise."""
    if base_rgb.shape[:2] != detail_rgb.shape[:2]:
        raise ValueError(f"maps differ in size: {base_rgb.shape[:2]} against {detail_rgb.shape[:2]}")
    a, b = decode_normal(base_rgb), decode_normal(detail_rgb)
    blended = np.stack([a[..., 0] + b[..., 0], a[..., 1] + b[..., 1], a[..., 2] * b[..., 2]], axis=-1)
    blended /= np.linalg.norm(blended, axis=-1, keepdims=True)
    return np.clip(np.rint((blended * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def roughness_field(size: int, mean: float, log_sigma: float, correlation_px: float, seed: int, *, device: bool = False) -> np.ndarray:
    """Tileable lognormal roughness whose mean is the configured roughness, clipped to [0, 1] and encoded to eight bits."""
    if not 0.0 < mean < 1.0 or log_sigma < 0.0:
        raise ValueError(f"mean must lie in (0, 1) and log_sigma be non-negative, got {mean} and {log_sigma}")
    xp = array_module(device)
    field = crinkle_height(size, correlation_px, seed, device=device)
    median = mean / math.exp(0.5 * log_sigma**2)
    values = xp.clip(median * xp.exp(log_sigma * field), 0.0, 1.0)
    return _to_host(xp.rint(values * 255.0).astype(xp.uint8))


def period_px(period_m: float, metres_per_texture_unit: float, size: int) -> float:
    """Pixels per physical period in a map that spans one texture unit."""
    if period_m <= 0.0 or metres_per_texture_unit <= 0.0:
        raise ValueError(f"period and scale must be positive, got {period_m} and {metres_per_texture_unit}")
    return size * period_m / metres_per_texture_unit


def tile_period(period_m: float, metres_per_texture_unit: float, size: int) -> dict[str, Any]:
    """The seam period a repeating one-unit tile can carry: a whole number of periods per tile, one at most when the physical period exceeds the tile."""
    per_tile = max(1, round(metres_per_texture_unit / period_m))
    return {
        "configured_m": float(period_m),
        "periods_per_tile": int(per_tile),
        "effective_m": float(metres_per_texture_unit / per_tile),
        "period_px": float(size / per_tile),
        "scale_limited": bool(period_m > metres_per_texture_unit),
    }


def write_png(path: Path, array: np.ndarray) -> Path:
    """Atomic eight-bit PNG write of an RGB or single-channel array."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(np.asarray(array)).save(temporary)
    temporary.replace(path)
    return path
