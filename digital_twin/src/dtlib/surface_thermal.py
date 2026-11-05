"""Per-face surface thermal states of published target scenes for the inspector LWIR cameras: every visible triangle of a release in its scene frame with a temperature and a band emittance on each side, built from a sealed thermal record and read back with numpy alone."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA_V1 = "surface-thermal-state-v1"
SCHEMA = "surface-thermal-state-v2"
FIELDS = ("tris", "temperature_front_k", "temperature_back_k", "emittance_front", "emittance_back", "body")
FIELDS_V2 = FIELDS + ("temperature_front_low_k", "temperature_front_high_k", "temperature_back_low_k", "temperature_back_high_k", "source_front", "source_back", "prim")
# per-side source of a v2 state; the first three are the only codes allowed to leave a side without a temperature, and each says why no camera outside sees it
SOURCE_CODES = {
    0: ("exempt_closed_interior", "the inner side of a closed solid, which no camera outside the solid sees"),
    1: ("exempt_sealed", "a surface sealed inside another solid, whose infrared rays end unresolved"),
    2: ("exempt_cavity", "a side of a cavity sealed at the traced resolution, whose infrared never leaves it"),
    3: ("cp3_membrane_cell", "the CP3 run of record's membrane cell temperature, a fixed set point"),
    4: ("cp3_core_profile", "the CP3 core profile band temperature, a fixed set point"),
    5: ("set_point", "a body held at its sourced set point"),
    6: ("solved", "steady radiative equilibrium of the side's patch"),
    7: ("solved_with_leak", "radiative equilibrium with the blanket's through-thickness leak to its body's sourced interior"),
    8: ("solved_with_power", "radiative equilibrium with sourced internal power or electrical draw"),
    9: ("in_plane_conduction", "a side no source reaches, merged with an edge-adjacent patch of the same prim in the isothermal limit of in-plane conduction"),
    10: ("floor_knob", "a reached side held at the target's floor knob, its heater power reported"),
}
EXEMPT_CODES = (0, 1, 2)


def fan_triangles(prim, cache) -> tuple[np.ndarray, np.ndarray]:
    """World-space fan triangles of one mesh in stage units with hole faces left out, and the polygon each triangle came from."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    points = mesh.GetPointsAttr().Get()
    if not len(counts) or points is None or np.any(counts < 3):
        return np.zeros((0, 3, 3)), np.zeros(0, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    fans = counts - 2
    face = np.repeat(np.arange(len(counts)), fans)
    step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
    base = offsets[face]
    corner = np.stack((base, base + step, base + step + 1), axis=1)
    keep = ~np.isin(face, np.asarray(mesh.GetHoleIndicesAttr().Get() or [], dtype=np.int64))
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    local = np.asarray(points, dtype=np.float64)
    world = (np.c_[local, np.ones(len(local))] @ matrix)[:, :3]
    return world[indices[corner[keep]]], face[keep]


def face_materials(prim, n_faces: int) -> np.ndarray:
    """Name of the material bound to every polygon of a mesh, the mesh's own binding overridden by its material-bind subsets."""
    from pxr import UsdGeom, UsdShade

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    names = np.full(n_faces, material.GetPath().name if material else "", dtype=object)
    for subset in UsdGeom.Subset.GetGeomSubsets(UsdGeom.Imageable(prim)):
        if subset.GetFamilyNameAttr().Get() not in (None, "materialBind"):
            continue
        bound, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
        ids = np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64)
        names[ids[ids < n_faces]] = bound.GetPath().name if bound else ""
    return names


def scene_faces(scene: str | Path, roots: list[str] | None = None) -> dict:
    """Every visible mesh triangle of a scene in stage units, with its owner prim and bound material, in traversal order."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(scene))
    cache = UsdGeom.XformCache()
    tris, owners, materials = [], [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        path = str(prim.GetPath())
        if roots is not None and not any(path == r or path.startswith(r + "/") for r in roots):
            continue
        block, face = fan_triangles(prim, cache)
        if not len(block):
            continue
        tris.append(block)
        owners.extend([path] * len(block))
        materials.append(face_materials(prim, len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()))[face])
    return {"tris": np.concatenate(tris), "owner": np.asarray(owners).astype(str), "material": np.concatenate(materials).astype(str),
            "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)), "up_axis": str(UsdGeom.GetStageUpAxis(stage))}


def under(owner: np.ndarray, prims: list[str]) -> np.ndarray:
    """Triangles owned by any of the prims or their descendants."""
    return np.logical_or.reduce([np.char.startswith(owner, p + "/") | (owner == p) for p in prims]) if prims else np.zeros(len(owner), dtype=bool)


def geometry_digest(scene: str | Path, roots: list[str]) -> dict[str, str]:
    """sha256 of the world triangles under each root, so two releases can be shown to carry the same thermal geometry."""
    faces = scene_faces(scene, roots)
    out = {}
    for root in roots:
        m = under(faces["owner"], [root])
        out[root] = hashlib.sha256(np.ascontiguousarray(faces["tris"][m], dtype=np.float64).tobytes()).hexdigest()
    return out


def identity_digests(scene: str | Path, roots: list[str]) -> dict[str, dict[str, str]]:
    """sha256 of the world triangles and of the per-face bound material names under each root, so a release that keeps the geometry but rebinds a material is still flagged."""
    faces = scene_faces(scene, roots)
    out = {}
    for root in roots:
        m = under(faces["owner"], [root])
        out[root] = {"geometry": hashlib.sha256(np.ascontiguousarray(faces["tris"][m], dtype=np.float64).tobytes()).hexdigest(),
                     "binding": hashlib.sha256("\n".join(faces["material"][m]).encode("utf-8")).hexdigest()}
    return out


def stack_normal(scene: str | Path, first_layer: str) -> np.ndarray:
    """Normal of the CP3 stack frame of a sunshield's first layer, pointing away from its Sun side."""
    from dtlib import thermal_mc as tm

    return np.asarray(tm.stack_frame(tm.load_meshes(str(scene), [first_layer])[0][0])[3])


def normals(tris: np.ndarray) -> np.ndarray:
    """Unit geometric normal of each triangle by its winding."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def jwst_state(scene: str | Path, cp3_root: Path, thermal_config: Path, core_bands: int, log=print) -> dict:
    """JWST surface state from the CP3 run of record at its reference case: membrane cells, the bus and telescope-side boundaries, and the tower and telescope-side blanket core profile, every other body unknown."""
    import pandas as pd
    import yaml

    from dtlib import perforation as pf
    from dtlib import thermal_mc as tm

    cfg = yaml.safe_load(Path(thermal_config).read_text(encoding="utf-8"))
    tables = Path(cp3_root) / "outputs/tables"
    membranes, copies = cfg["membranes"]["prims"], cfg["membranes"]["coated_copies"]
    layer_of = {prim: i + 1 for i, prim in enumerate(membranes)} | {copies[0]: 1, copies[1]: 2}
    patch_m = json.loads((Path(cp3_root) / "outputs/figures/layer_maps.sidecar.json").read_text(encoding="utf-8"))["patch_m"]
    reference = pd.read_parquet(tables / "reference_temperatures.parquet")
    cells = pf.CellTemperatures(str(scene), membranes, reference, patch_m)
    if cells.check["patches"] != cells.check["table_patches"]:
        raise RuntimeError(f"the CP3 patch numbering does not rebuild on {scene}: {cells.check}")
    log(f"[jwst state] CP3 cells rebuilt on {scene}: {cells.check}")
    spot_in = pf.cp3_spot_inputs(tables)
    bracket = pd.read_csv(tables / "bracket.csv")
    case = {k: float(bracket[k].max()) for k in ("bus_k", "bus_eps", "cold_k", "cold_eps", "top_k", "core_eps", "alpha_si")}
    row = bracket[np.logical_and.reduce([np.isclose(bracket[k], v) for k, v in case.items()])]
    if len(row) != 1:
        raise RuntimeError(f"the bracket holds {len(row)} rows at the hottest end of every input, expected exactly one: {case}")
    l1_ref = float(reference.loc[reference.layer == 1, "temperature_k"].max())
    if not np.isclose(l1_ref, float(row.L1_max.iloc[0]), rtol=0, atol=1e-6):
        raise RuntimeError(f"reference_temperatures layer 1 maximum {l1_ref} K is not the bracket's hottest-case L1_max {float(row.L1_max.iloc[0])} K")
    log(f"[jwst state] reference case is the bracket's hottest row: {case}; layer 1 maximum {l1_ref:.3f} K matches")
    f = scene_faces(scene)
    tris, owner = f["tris"], f["owner"]
    centroid = tris.mean(axis=1)
    layer = np.zeros(len(tris), dtype=np.int64)
    for root, value in layer_of.items():
        layer[under(owner, [root])] = value
    temp = np.full(len(tris), np.nan)
    for value in range(1, max(layer_of.values()) + 1):
        m = layer == value
        t, found = cells.lookup(value, centroid[m])
        temp[m] = np.where(found, t, np.nan)
    body = np.where(layer > 0, 1, 0)
    eps_sun = np.ones(len(tris))
    eps_space = np.ones(len(tris))
    si = (layer >= 1) & (layer <= 2)
    vda = layer >= 3
    eps_sun[si], eps_space[si] = spot_in["si_emittance"], spot_in["vda_emittance"]
    eps_sun[vda], eps_space[vda] = spot_in["vda_emittance"], spot_in["vda_emittance"]
    bus_cfg, cold_cfg = cfg["boundaries"][0], cfg["boundaries"][1]
    for index, (prims, k, eps) in enumerate(((bus_cfg["prims"], case["bus_k"], case["bus_eps"]), (cold_cfg["prims"], case["cold_k"], case["cold_eps"])), start=2):
        m = (layer == 0) & under(owner, prims)
        temp[m], eps_sun[m], eps_space[m], body[m] = k, eps, eps, index
    # the core profile of the CP3 notebook, rebuilt from the same meshes: the tower axis by SVD, its base nearer the bus, bands of distance from the base
    core = cfg["core_profile"]
    frame = cells.frame
    c0, nrm = frame[0], frame[3]
    last = tm.load_meshes(str(scene), [membranes[-1]])[0][0]
    h_last = float(np.median((last - c0) @ nrm))
    tower_pts = np.concatenate([p for p, _ in tm.load_meshes(str(scene), [core["axis_body"]])])
    t_centre = tower_pts.mean(axis=0)
    t_axis = np.linalg.svd(tower_pts - t_centre, full_matrices=False)[2][0]
    t_coord = (tower_pts - t_centre) @ t_axis
    bus_pts = np.concatenate([p for p, _ in tm.load_meshes(str(scene), bus_cfg["prims"])])
    bus_coord = float((bus_pts.mean(axis=0) - t_centre) @ t_axis)
    if abs(bus_coord - t_coord.min()) > abs(bus_coord - t_coord.max()):
        t_axis, t_coord = -t_axis, -t_coord
    t_base, t_length = t_centre + t_coord.min() * t_axis, float(np.ptp(t_coord))
    edges = np.r_[np.linspace(0.0, t_length, core_bands + 1), np.inf]
    mids = np.minimum(0.5 * (edges[:-1] + edges[1:]), t_length)
    band_k = case["bus_k"] + (case["top_k"] - case["bus_k"]) * np.clip(mids / t_length, 0.0, 1.0)
    core_known = 0
    for b in core["bodies"]:
        m = (layer == 0) & under(owner, [b["prim"]])
        if b["side"] == "telescope":
            m &= (centroid - c0) @ nrm > h_last
        dist = (centroid[m] - t_base) @ t_axis if b["distance"] == "axial" else np.linalg.norm(centroid[m] - t_base, axis=1)
        k = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, len(band_k) - 1)
        idx = np.flatnonzero(m)
        temp[idx], eps_sun[idx], eps_space[idx], body[idx] = band_k[k], case["core_eps"], case["core_eps"], 4
        core_known += len(idx)
    log(f"[jwst state] core profile over {t_length:.3f} m in {core_bands} bands from {case['bus_k']} K to {case['top_k']} K at emittance {case['core_eps']}: {core_known} triangles")
    n = normals(tris)
    sunward = n @ -np.asarray(nrm) > 0
    state = {
        "tris": tris * f["meters_per_unit"],
        "temperature_front_k": temp.copy(),
        "temperature_back_k": temp.copy(),
        "emittance_front": np.where(sunward, eps_sun, eps_space),
        "emittance_back": np.where(sunward, eps_space, eps_sun),
        "body": body.astype(np.int16),
    }
    bodies = ["unknown", "sunshield_membrane", "spacecraft_bus_boundary", "telescope_side_boundary", "core_profile"]
    meta = {"target": "JWST", "case": "hottest end of every CP3 bracket input, the case reference_temperatures.parquet carries", "case_values": case, "core_bands": core_bands,
            "tower_length_m": t_length, "bodies": bodies, "cell_check": cells.check, "emittance": {"si_sun_side": spot_in["si_emittance"], "vda": spot_in["vda_emittance"]},
            "meters_per_unit": f["meters_per_unit"], "up_axis": f["up_axis"], "front_side": "the side the triangle's winding normal points to"}
    return {"state": state, "meta": meta}


def tri_area(tris: np.ndarray) -> np.ndarray:
    """Area of each triangle."""
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def jwst_cp3_sets(scene: str | Path, cp3_root: Path, thermal_config: Path, core_bands: int, nearest_m: float, log=print) -> dict:
    """The CP3 run of record as per-triangle set points on a JWST release: each membrane and coated-copy triangle's CP3 patch (the nearest cell within nearest_m when none holds its centroid),
    each core-profile triangle's band, the per-patch reference temperatures with each layer's bracket scale over the CP3 cases, the band temperatures and core emittance at both bracket ends,
    and each membrane side's coating."""
    import pandas as pd
    import yaml

    from dtlib import perforation as pf
    from dtlib import thermal_mc as tm

    cfg = yaml.safe_load(Path(thermal_config).read_text(encoding="utf-8"))
    tables = Path(cp3_root) / "outputs/tables"
    membranes, copies = cfg["membranes"]["prims"], cfg["membranes"]["coated_copies"]
    layer_of = {prim: i + 1 for i, prim in enumerate(membranes)} | {copies[0]: 1, copies[1]: 2}
    patch_m = json.loads((Path(cp3_root) / "outputs/figures/layer_maps.sidecar.json").read_text(encoding="utf-8"))["patch_m"]
    reference = pd.read_parquet(tables / "reference_temperatures.parquet").sort_values("patch").reset_index(drop=True)
    cells = pf.CellTemperatures(str(scene), membranes, reference, patch_m)
    if cells.check["patches"] != cells.check["table_patches"]:
        raise RuntimeError(f"the CP3 patch numbering does not rebuild on {scene}: {cells.check}")
    spot_in = pf.cp3_spot_inputs(tables)
    bracket = pd.read_csv(tables / "bracket.csv")
    keys = ("bus_k", "bus_eps", "cold_k", "cold_eps", "top_k", "core_eps", "alpha_si")
    ends = {"high": {k: float(bracket[k].max()) for k in keys}, "low": {k: float(bracket[k].min()) for k in keys}}
    row = bracket[np.logical_and.reduce([np.isclose(bracket[k], v) for k, v in ends["high"].items()])]
    if len(row) != 1:
        raise RuntimeError(f"the bracket holds {len(row)} rows at the hottest end of every input, expected exactly one")
    # a layer's scale spans every statistic CP3 records for it (its mean, and its maximum and minimum where recorded) over the cases, each against the reference row
    stats = {lay: [c for c in bracket.columns if c.startswith(f"L{lay}_")] for lay in range(1, 6)}
    scale = {lay: {"low": float(min(bracket[c].min() / row[c].iloc[0] for c in cols)), "high": float(max(bracket[c].max() / row[c].iloc[0] for c in cols)), "stats": cols} for lay, cols in stats.items()}
    f = scene_faces(scene)
    tris, owner = f["tris"], f["owner"]
    centroid = tris.mean(axis=1)
    layer = np.zeros(len(tris), dtype=np.int64)
    for root, value in layer_of.items():
        layer[under(owner, [root])] = value
    patch = np.full(len(tris), -1, dtype=np.int64)
    exact = np.zeros(len(tris), dtype=bool)
    dist = np.zeros(len(tris))
    for value in range(1, max(layer_of.values()) + 1):
        m = layer == value
        p, ex, d = cells.lookup_patch(value, centroid[m], nearest_m)
        patch[m], exact[m], dist[m] = p, ex, d
    copy_mask = under(owner, copies)
    log(f"[jwst cp3] cells rebuilt {cells.check}; membrane triangles {int((layer > 0).sum())}, exact {int(exact[layer > 0].sum())}, nearest {int(((layer > 0) & ~exact & (patch >= 0)).sum())} "
        f"(coated copies {int((copy_mask & ~exact & (patch >= 0)).sum())}, largest distance {float(dist[(layer > 0) & ~exact].max()) if ((layer > 0) & ~exact).any() else 0.0:.4f} m), none {int(((layer > 0) & (patch < 0)).sum())}")
    if ((layer > 0) & (patch < 0)).any():
        raise RuntimeError(f"{int(((layer > 0) & (patch < 0)).sum())} membrane triangles lie farther than {nearest_m} m from every CP3 cell of their layer")
    patch_layer = reference.layer.to_numpy()
    patch_t = reference.temperature_k.to_numpy()
    # the reference end is the run of record's cells; the low and high ends scale them by the layer's coldest and hottest case mean, the high end never below the reference
    patch_k = {"low": patch_t * np.array([scale[int(lay)]["low"] for lay in patch_layer]), "reference": patch_t.copy(),
               "high": patch_t * np.array([max(1.0, scale[int(lay)]["high"]) for lay in patch_layer])}
    ends["reference"] = dict(ends["high"])
    # the core profile of the CP3 notebook, rebuilt from the same meshes: the tower axis by SVD, its base nearer the bus, bands of distance from the base
    core = cfg["core_profile"]
    c0, nrm = cells.frame[0], cells.frame[3]
    last = tm.load_meshes(str(scene), [membranes[-1]])[0][0]
    h_last = float(np.median((last - c0) @ nrm))
    tower_pts = np.concatenate([p for p, _ in tm.load_meshes(str(scene), [core["axis_body"]])])
    t_centre = tower_pts.mean(axis=0)
    t_axis = np.linalg.svd(tower_pts - t_centre, full_matrices=False)[2][0]
    t_coord = (tower_pts - t_centre) @ t_axis
    bus_pts = np.concatenate([p for p, _ in tm.load_meshes(str(scene), cfg["boundaries"][0]["prims"])])
    if abs(float((bus_pts.mean(axis=0) - t_centre) @ t_axis) - t_coord.min()) > abs(float((bus_pts.mean(axis=0) - t_centre) @ t_axis) - t_coord.max()):
        t_axis, t_coord = -t_axis, -t_coord
    t_base, t_length = t_centre + t_coord.min() * t_axis, float(np.ptp(t_coord))
    edges = np.r_[np.linspace(0.0, t_length, core_bands + 1), np.inf]
    mids = np.minimum(0.5 * (edges[:-1] + edges[1:]), t_length)
    band = np.full(len(tris), -1, dtype=np.int64)
    for b in core["bodies"]:
        m = (layer == 0) & under(owner, [b["prim"]])
        if b["side"] == "telescope":
            m &= (centroid - c0) @ nrm > h_last
        d = (centroid[m] - t_base) @ t_axis if b["distance"] == "axial" else np.linalg.norm(centroid[m] - t_base, axis=1)
        band[np.flatnonzero(m)] = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(mids) - 1)
    band_k = {end: ends[end]["bus_k"] + (ends[end]["top_k"] - ends[end]["bus_k"]) * np.clip(mids / t_length, 0.0, 1.0) for end in ("low", "reference", "high")}
    n = normals(tris)
    sunward = n @ -np.asarray(nrm) > 0
    si = (layer >= 1) & (layer <= 2)
    # the membrane's sun-facing side is Si-coated on layers 1 and 2 and VDA elsewhere, its space-facing side VDA (Menzel 2023, as CP3 coats them)
    eps_sun = np.where(si, spot_in["si_emittance"], spot_in["vda_emittance"])
    alpha_sun = {end: np.where(si, ends[end]["alpha_si"], spot_in["vda_alpha"]) for end in ("low", "reference", "high")}
    mem = {"eps_front": np.where(sunward, eps_sun, spot_in["vda_emittance"]), "eps_back": np.where(sunward, spot_in["vda_emittance"], eps_sun),
           "alpha_front": {e: np.where(sunward, alpha_sun[e], spot_in["vda_alpha"]) for e in alpha_sun}, "alpha_back": {e: np.where(sunward, spot_in["vda_alpha"], alpha_sun[e]) for e in alpha_sun}}
    return {"faces": f, "layer": layer, "patch": patch, "exact": exact, "distance_m": dist, "patch_k": patch_k, "patch_layer": patch_layer, "patch_area_m2": reference.area_m2.to_numpy(), "layer_scale": scale, "band": band, "band_k": band_k,
            "band_mid_m": mids, "tower_length_m": t_length, "ends": ends, "membrane": mem, "spot_inputs": spot_in, "stack_normal": np.asarray(nrm), "cell_check": cells.check, "patch_m": patch_m,
            "bracket_reference_row": row.iloc[0].to_dict()}


def summary(state: dict) -> dict:
    """Counts and area shares of the known faces of a state; a v2 state adds the visible side area left without a temperature and the exempt area by reason."""
    area = tri_area(state["tris"])
    known = np.isfinite(state["temperature_front_k"]) | np.isfinite(state["temperature_back_k"])
    t = np.concatenate([state["temperature_front_k"][np.isfinite(state["temperature_front_k"])], state["temperature_back_k"][np.isfinite(state["temperature_back_k"])]])
    out = {"triangles": int(len(area)), "area_m2": float(area.sum()), "known_triangles": int(known.sum()), "known_area_fraction": float(area[known].sum() / area.sum()),
           "temperature_min_k": float(t.min()) if t.size else None, "temperature_max_k": float(t.max()) if t.size else None}
    if "source_front" in state:
        side_area = np.r_[area, area]
        code = np.r_[state["source_front"], state["source_back"]].astype(np.int64)
        temp = np.r_[state["temperature_front_k"], state["temperature_back_k"]]
        exempt = np.isin(code, EXEMPT_CODES)
        out["visible_side_area_m2"] = float(side_area[~exempt].sum())
        out["visible_side_area_without_temperature_m2"] = float(side_area[~exempt & ~np.isfinite(temp)].sum())
        out["exempt_side_area_m2"] = {SOURCE_CODES[c][0]: float(side_area[code == c].sum()) for c in EXEMPT_CODES}
        out["side_area_by_source_m2"] = {SOURCE_CODES[c][0]: float(side_area[code == c].sum()) for c in SOURCE_CODES}
    return out


def check_v2(state: dict) -> None:
    """Refuse a v2 state whose visible side lacks a temperature, whose exempt side carries one, or whose reference lies outside its low and high bracket."""
    for side in ("front", "back"):
        code = np.asarray(state[f"source_{side}"]).astype(np.int64)
        t, lo, hi = (np.asarray(state[k], dtype=np.float64) for k in (f"temperature_{side}_k", f"temperature_{side}_low_k", f"temperature_{side}_high_k"))
        if not np.isin(code, list(SOURCE_CODES)).all():
            raise ValueError(f"{side} source codes outside {sorted(SOURCE_CODES)}")
        exempt = np.isin(code, EXEMPT_CODES)
        if (~exempt & ~(np.isfinite(t) & np.isfinite(lo) & np.isfinite(hi))).any():
            raise ValueError(f"{int((~exempt & ~np.isfinite(t)).sum())} visible {side} sides carry no temperature or bracket")
        if (exempt & (np.isfinite(t) | np.isfinite(lo) | np.isfinite(hi))).any():
            raise ValueError(f"{int((exempt & np.isfinite(t)).sum())} exempt {side} sides carry a temperature")
        # float32 storage rounds the bracket and the reference independently, so the order is checked to that precision
        tol = 1e-5 * np.maximum(np.abs(t), 1.0)
        if ((lo[~exempt] > t[~exempt] + tol[~exempt]) | (t[~exempt] > hi[~exempt] + tol[~exempt])).any():
            raise ValueError(f"{int(((lo > t + tol) | (t > hi + tol))[~exempt].sum())} {side} sides have a reference outside their bracket")


def write_state(directory: Path, state: dict, meta: dict) -> dict:
    """Write one target's state as state.npz with its state.json record, atomically, and return the record; the fields decide whether it is a v1 or a v2 state."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if set(state) == set(FIELDS):
        schema, fields = SCHEMA_V1, FIELDS
    elif set(state) == set(FIELDS_V2):
        schema, fields = SCHEMA, FIELDS_V2
        check_v2(state)
    else:
        raise ValueError(f"state fields {sorted(state)} are neither {sorted(FIELDS)} nor {sorted(FIELDS_V2)}")
    n = len(state["tris"])
    if any(len(state[k]) != n for k in fields):
        raise ValueError("every state field must carry one row per triangle")
    dtypes = {"body": np.int16, "source_front": np.int8, "source_back": np.int8, "prim": np.int32}
    partial = directory / "state.partial.npz"
    np.savez_compressed(partial, **{k: np.asarray(state[k]).astype(dtypes.get(k, np.float32)) for k in fields})
    partial.replace(directory / "state.npz")
    record = {"schema": schema, **meta, "summary": summary({k: np.asarray(v, dtype=np.float64) if k not in dtypes else np.asarray(v) for k, v in state.items()}),
              "state_npz": {"file": "state.npz", "sha256": hashlib.sha256((directory / "state.npz").read_bytes()).hexdigest(), "bytes": (directory / "state.npz").stat().st_size},
              "units": {"tris": "metres in the release's scene frame", "temperature": "K, NaN only on a side whose source code is an exemption", "emittance": "band emittance of each side"}}
    if schema == SCHEMA:
        record["source_codes"] = {str(c): {"name": name, "meaning": why} for c, (name, why) in SOURCE_CODES.items()}
        record["units"].update({"temperature_low_high": "K, the coldest and hottest value of each side over the bracket cases", "source": "int8 code of each side, named in source_codes",
                                "prim": "int32 index of each triangle's owner prim in prims"})
    tmp = directory / "state.json.partial"
    tmp.write_text(json.dumps(record, indent=2, default=float) + "\n", encoding="utf-8")
    tmp.replace(directory / "state.json")
    return record


def load_state(directory: Path) -> dict:
    """Read one target's state, v1 or v2, and refuse it unless state.npz is the file its record names."""
    directory = Path(directory)
    record = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    if record.get("schema") not in (SCHEMA_V1, SCHEMA):
        raise ValueError(f"{directory}/state.json schema {record.get('schema')} is neither {SCHEMA_V1} nor {SCHEMA}")
    digest = hashlib.sha256((directory / "state.npz").read_bytes()).hexdigest()
    if digest != record["state_npz"]["sha256"]:
        raise ValueError(f"{directory}/state.npz sha256 {digest} is not the recorded {record['state_npz']['sha256']}")
    with np.load(directory / "state.npz") as data:
        state = {k: data[k] for k in (FIELDS_V2 if record["schema"] == SCHEMA else FIELDS)}
    return {"state": state, "record": record}


def band_radiance(temp_k: np.ndarray, band_m: tuple[float, float], nodes: int) -> np.ndarray:
    """Band radiance of each temperature by the Gauss-Legendre rule the LWIR sensor inverts with, W m^-2 sr^-1, zero where the temperature is unknown."""
    from dtlib import lwir_sensor as ls

    lam, wgt = ls.gauss_legendre(band_m, nodes)
    t = np.asarray(temp_k, dtype=np.float64)
    known = np.isfinite(t)
    out = np.zeros(t.shape)
    tk = np.maximum(t[known], 1e-3)[:, None]
    with np.errstate(over="ignore"):
        out[known] = (ls.C1 / lam**5 / np.expm1(ls.C2 / (lam * tk)) * wgt).sum(axis=1)
    return out


def assembly_keys(tris: np.ndarray, owner: np.ndarray, prefixes: list[str], gap_m: float) -> np.ndarray:
    """Part key of every triangle: prims under a prefix whose surfaces come within gap_m of each other share one key, the isothermal limit of conduction across a modelled joint; every other triangle keeps its prim."""
    from scipy.spatial import cKDTree

    owner = np.asarray(owner).astype(str)
    keys = owner.astype(object).copy()
    for prefix in prefixes:
        under = np.char.startswith(owner, prefix.rstrip("/") + "/")
        prims = sorted(set(owner[under]))
        if not prims:
            raise ValueError(f"no prim lies under the assembly prefix {prefix}")
        pts = {p: tris[under & (owner == p)].reshape(-1, 3) for p in prims}
        trees = {p: cKDTree(v) for p, v in pts.items()}
        cent = np.array([pts[p].mean(axis=0) for p in prims])
        reach = np.array([np.linalg.norm(pts[p] - cent[i], axis=1).max() for i, p in enumerate(prims)])
        parent = list(range(len(prims)))

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        ct = cKDTree(cent)
        for i, p in enumerate(prims):
            for j in ct.query_ball_point(cent[i], reach[i] + reach.max() + gap_m):
                if j > i and np.isfinite(trees[prims[j]].query(pts[p], k=1, distance_upper_bound=gap_m)[0]).any():
                    parent[root(i)] = root(j)
        for i, p in enumerate(prims):
            keys[under & (owner == p)] = f"{prefix}#assembly{root(i)}"
    return keys
