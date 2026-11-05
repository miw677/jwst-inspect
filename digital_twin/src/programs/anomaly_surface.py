"""Replace a real triangular surface face with a damage patch that keeps the source material outside the damaged faces."""

import os  # read geometric validation tolerances

import cupy as cp  # batch surface geometry on the allocated GPU
import numpy as np  # patch topology and host-side geometry bookkeeping
from pxr import Gf, Sdf, UsdGeom, UsdShade  # author isolated surface replacements

EPS = float(os.environ.get("G1_12S_GEOMETRY_EPS", "1e-9"))
MARGIN = float(os.environ.get("G1_12S_FACE_MARGIN", "0.9"))


def surface_candidate(stage, prims, diameter_m, camera_position, rng, visible=None):
    """Choose a front-facing triangle that contains the entire physical damage footprint, optionally one a reference camera sees lit."""
    units = UsdGeom.GetStageMetersPerUnit(stage)
    cache = UsdGeom.XformCache()
    candidates = []
    for prim in prims:
        mesh = UsdGeom.Mesh(prim)
        counts = cp.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=cp.int64)
        if not bool(cp.all(counts == 3)):
            raise ValueError(f"surface replacement requires triangular faces: {prim.GetPath()}")
        points = cp.asarray(mesh.GetPointsAttr().Get(), dtype=cp.float64)
        indices = cp.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=cp.int64).reshape(-1, 3)
        matrix = cp.asarray(cache.GetLocalToWorldTransform(prim), dtype=cp.float64)
        world = (cp.concatenate((points, cp.ones((len(points), 1))), axis=1) @ matrix)[:, :3]
        triangles = world[indices]
        centers = triangles.mean(axis=1)
        edges = cp.roll(triangles, -1, axis=1) - triangles
        cross = cp.cross(edges[:, 0], -edges[:, 2])
        lengths = cp.linalg.norm(cross, axis=1)
        normals = cross / cp.maximum(lengths[:, None], EPS)
        distance = cp.linalg.norm(cp.cross(edges, centers[:, None] - triangles), axis=2) / cp.maximum(cp.linalg.norm(edges, axis=2), EPS)
        radius = distance.min(axis=1) * units
        facing = cp.sum(normals * (cp.asarray(camera_position) - centers), axis=1) > 0
        valid = (lengths > EPS) & facing & (radius * MARGIN > diameter_m / 2)
        holes = mesh.GetHoleIndicesAttr().Get()
        if holes:
            valid[cp.asarray(holes)] = False
        ids = cp.asnumpy(cp.flatnonzero(valid))
        if len(ids) and visible is not None:
            ids = ids[visible(str(prim.GetPath()), centers[cp.asarray(ids)])]
        if len(ids):
            candidates.append((prim, ids, triangles, centers, normals))
    if not candidates:
        raise RuntimeError(f"no front-facing{' reference-visible' if visible is not None else ''} triangle contains diameter_m={diameter_m}; preserve size and revise the viewing geometry")
    prim, ids, triangles, centers, normals = candidates[int(rng.integers(len(candidates)))]
    face = int(ids[int(rng.integers(len(ids)))])
    corners = triangles[face]
    tangent = corners[1] - corners[0]
    tangent /= cp.linalg.norm(tangent)
    normal = normals[face]
    bitangent = cp.cross(normal, tangent)
    return prim, face, cp.asnumpy(centers[face]), cp.asnumpy(tangent), cp.asnumpy(bitangent), cp.asnumpy(normal), cp.asnumpy(corners)


def substrate_material(stage, path, rgb, roughness, table, metallic=1.0):
    """Author an OmniPBR material with a preview fallback for a surface exposed by damage, in the current edit target."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/MdlSurface")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    preview = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
    prim = material.GetPrim()
    prim.CreateAttribute("material:opticalConstantsTable", Sdf.ValueTypeNames.String).Set(str(table))
    prim.CreateAttribute("material:cieLinearRgb", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    prim.CreateAttribute("material:configuredRoughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    return material


def replace_face(stage, prim, face, center, tangent, bitangent, normal, corners, path, size_m, kind, relief_ratio, width_ratio, lift_ratio, segments, rings, damage_material=None):
    """Remove one source face and fill its boundary with a crater or an open lifted slit, optionally re-shading the damaged faces."""
    if segments < 3 or rings < 1 or not 0 < width_ratio < 1 or relief_ratio <= 0 or lift_ratio <= 0:
        raise ValueError("invalid surface resolution or shape ratios")
    units = UsdGeom.GetStageMetersPerUnit(stage)
    center, tangent, bitangent, normal, corners = [cp.asarray(x) for x in (center, tangent, bitangent, normal, corners)]
    tri = cp.stack(((corners-center) @ tangent, (corners-center) @ bitangent), axis=1)
    radius = size_m / units / 2
    if kind == "crater":
        angles = cp.linspace(-cp.pi, cp.pi, segments, endpoint=False)
    else:
        half_width = radius * width_ratio
        angles = cp.arctan2(cp.asarray([-half_width, -half_width, half_width, half_width]), cp.asarray([-radius, radius, radius, -radius]))
    angles = cp.sort(cp.concatenate((angles, cp.arctan2(tri[:, 1], tri[:, 0]))))
    angles = angles[cp.concatenate((cp.asarray([True]), cp.diff(angles) > EPS))]
    directions = cp.stack((cp.cos(angles), cp.sin(angles)), axis=1)
    edges = cp.roll(tri, -1, axis=0) - tri

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    denominator = cross(directions[:, None], edges[None])
    safe = cp.where(cp.abs(denominator) > EPS, denominator, cp.nan)
    t = cross(tri, edges)[None] / safe
    u = cross(tri[None], directions[:, None]) / safe
    distance = cp.min(cp.where((t > 0) & (u >= -EPS) & (u <= 1+EPS), t, cp.inf), axis=1)
    if not bool(cp.all(cp.isfinite(distance))):
        raise RuntimeError("ray boundary construction failed")
    inner_radius = cp.full(len(angles), radius) if kind == "crater" else cp.minimum(radius / cp.maximum(cp.abs(directions[:, 0]), EPS), half_width / cp.maximum(cp.abs(directions[:, 1]), EPS))
    if not bool(cp.all(inner_radius < distance)):
        raise RuntimeError("damage footprint crosses the selected source face")
    outer = directions * distance[:, None]
    inner = directions * inner_radius[:, None]
    xy = [outer, inner]
    z = [cp.zeros(len(angles)), cp.zeros(len(angles))]
    faces = []
    n = len(angles)
    for i in range(n):
        j = (i+1) % n
        faces.extend(((i, j, n+j), (i, n+j, n+i)))
    if kind == "crater":
        for ring in range(1, rings):
            fraction = 1 - ring/rings
            xy.append(inner*fraction)
            z.append(cp.full(n, -size_m*relief_ratio/units*(1-fraction**2)))
            start = (ring+1)*n
            for i in range(n):
                j = (i+1) % n
                faces.extend(((start-n+i, start-n+j, start+j), (start-n+i, start+j, start+i)))
        center_index = (rings+1)*n
        xy.append(cp.zeros((1, 2)))
        z.append(cp.asarray([-size_m*relief_ratio/units]))
        for i in range(n):
            faces.append((rings*n+i, rings*n+(i+1)%n, center_index))
    else:
        # Split the footprint into raised flaps while retaining an actual opening between them.
        gap_ratio = float(os.environ.get("G1_12S_TEAR_GAP_RATIO", "0.2"))
        if not 0 < gap_ratio < 1:
            raise ValueError("tear gap ratio must be inside (0, 1)")
        for side in (-1, 1):
            lower, upper = sorted((side*half_width, side*half_width*gap_ratio))
            start = sum(len(a) for a in xy)
            xy.append(cp.asarray([[-radius, lower], [radius, lower], [radius, upper], [-radius, upper]]))
            z.append(cp.asarray([size_m*lift_ratio/units if abs(y)<half_width else 0 for y in (lower,lower,upper,upper)]))
            faces.extend(((start,start+1,start+2),(start,start+2,start+3)))
    xy = cp.concatenate(xy)
    z = cp.concatenate(z)
    face_xy = xy[cp.asarray(faces)]
    signed_areas = cross(face_xy[:, 1]-face_xy[:, 0], face_xy[:, 2]-face_xy[:, 0])/2
    source_area = cp.abs(cross(tri[1]-tri[0], tri[2]-tri[0]))/2
    opening = 0.0 if kind == "crater" else size_m**2*width_ratio*gap_ratio
    area_error = abs(float(signed_areas.sum()*units**2) - (float(source_area)*units**2-opening))
    tolerance = float(os.environ.get("G1_12S_AREA_TOLERANCE_M2", "1e-8"))
    if bool(cp.any(signed_areas <= 0)) or area_error > tolerance:
        raise RuntimeError(f"surface replacement invalid: inverted/degenerate={bool(cp.any(signed_areas <= 0))} projected_area_error_m2={area_error} tolerance_m2={tolerance}")
    print(f"[G1-12S surface] prim={prim.GetPath()} face={face} kind={kind} size_m={size_m} opening_m2={opening} projected_area_error_m2={area_error}", flush=True)
    world_points = center + xy[:, :1]*tangent + xy[:, 1:]*bitangent + z[:, None]*normal
    parent = stage.GetPrimAtPath(str(Sdf.Path(path).GetParentPath()))
    inverse = cp.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(parent).GetInverse())
    local_points = (cp.concatenate((world_points, cp.ones((len(world_points),1))),axis=1) @ inverse)[:, :3]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in cp.asnumpy(local_points).tolist()])
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr().Set("none")
    mesh.CreateDoubleSidedAttr().Set(UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get())
    damaged = list(range(2*n, len(faces)))
    basis = cp.concatenate((tri, cp.ones((3,1))),axis=1)
    bary = cp.concatenate((xy,cp.ones((len(xy),1))),axis=1) @ cp.linalg.inv(basis)
    # The boundary fill keeps the source face's interpolated shading normals; damaged faces carry their own geometric normals.
    source_mesh = UsdGeom.Mesh(prim)
    source_normals = source_mesh.GetNormalsAttr().Get()
    if source_normals:
        if source_mesh.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying:
            raise ValueError(f"unsupported source normal interpolation: {source_mesh.GetNormalsInterpolation()}")
        corner_normals = cp.asarray(source_normals, dtype=cp.float64)[face*3:face*3+3]
        source_inverse = cp.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetInverse())[:3, :3]
        parent_forward = cp.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(parent))[:3, :3]
        corner_normals = corner_normals @ source_inverse.T @ parent_forward.T
        smooth = bary @ corner_normals
        smooth /= cp.linalg.norm(smooth, axis=1, keepdims=True)
        index = cp.asarray(faces)
        flat = cp.cross(local_points[index[:, 1]]-local_points[index[:, 0]], local_points[index[:, 2]]-local_points[index[:, 0]])
        flat /= cp.linalg.norm(flat, axis=1, keepdims=True)
        flat *= cp.sign(cp.sum(flat * smooth[index].mean(axis=1), axis=1))[:, None]
        per_corner = smooth[index].copy()
        per_corner[2*n:] = flat[2*n:, None, :]
        mesh.CreateNormalsAttr([Gf.Vec3f(*v) for v in cp.asnumpy(per_corner.reshape(-1, 3)).tolist()])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    # Interpolate the original UV triangle over the replacement so its material remains continuous.
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if st and st.HasValue():
        if st.GetInterpolation() != "faceVarying":
            raise ValueError(f"unsupported source UV interpolation: {st.GetInterpolation()}")
        uv = cp.asarray(st.ComputeFlattened())[face*3:face*3+3]
        mapped = cp.asnumpy(bary @ uv)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", st.GetTypeName(), "vertex").Set([Gf.Vec2f(*v) for v in mapped.tolist()])
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:
        raise RuntimeError(f"source surface has no material: {prim.GetPath()}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if damage_material is not None:
        subset = UsdGeom.Subset.Define(stage, Sdf.Path(path).AppendChild("DamagedFaces"))
        subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
        subset.CreateIndicesAttr().Set(damaged)
        subset.CreateFamilyNameAttr().Set(UsdShade.Tokens.materialBind)
        UsdGeom.Subset.SetFamilyType(mesh, UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(damage_material)
    source = UsdGeom.Mesh(prim)
    source.CreateHoleIndicesAttr().Set(sorted(set(list(source.GetHoleIndicesAttr().Get() or [])+[face])))
    planar_area = float(cp.abs(cross(tri[1]-tri[0],tri[2]-tri[0]))/2)*units**2
    return mesh.GetPrim(), {"hole_face_indices":[face], "faces_removed":1, "source_face_area_m2":planar_area, "replacement_faces":len(faces), "damaged_face_indices":damaged, "damaged_faces_reshaded":damage_material is not None, "normals":"source-interpolated boundary, geometric damaged faces" if source_normals else "renderer-derived", "removed_area_m2":opening, "projected_area_error_m2":area_error, "surface_displacement_m":float(cp.max(cp.abs(z)))*units}


# Patch replacement: a connected patch of source faces is removed and refilled by one conforming mesh, so a crater or tear larger than one face keeps the surface outside its footprint.
WELD_M = float(os.environ.get("G1_12S_WELD_TOLERANCE_M", "1e-7"))
PATCH_MAX_NORMAL_DEG = float(os.environ.get("G1_12S_PATCH_MAX_NORMAL_DEG", "30"))
PATCH_GROWTH_BATCH = int(os.environ.get("G1_12S_PATCH_GROWTH_BATCH", "8"))
BARY_EPS = float(os.environ.get("G1_12S_BARYCENTRIC_EPS", "1e-9"))


class MeshFaces:
    """World-space fan triangulation, welded face adjacency and per-face bound material of one source mesh."""

    def __init__(self, prim, cache=None):
        cache = cache or UsdGeom.XformCache()
        self.prim = prim
        mesh = UsdGeom.Mesh(prim)
        self.units = float(UsdGeom.GetStageMetersPerUnit(prim.GetStage()))
        self.counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        self.indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if np.any(self.counts < 3):
            raise ValueError(f"mesh has faces with fewer than three corners: {prim.GetPath()}")
        self.offsets = np.concatenate(([0], np.cumsum(self.counts)[:-1]))
        fans = self.counts - 2
        self.tri_face = np.repeat(np.arange(len(self.counts)), fans)
        step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        base = self.offsets[self.tri_face]
        self.tri_corner = np.stack((base, base + step, base + step + 1), axis=1)
        self.tri_vertex = self.indices[self.tri_corner]
        self.matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        points = cp.asarray(np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64))
        world = (cp.concatenate((points, cp.ones((len(points), 1))), axis=1) @ cp.asarray(self.matrix))[:, :3]
        triangles = world[cp.asarray(self.tri_vertex)]
        cross = cp.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = cp.linalg.norm(cross, axis=1)
        self.world_points = cp.asnumpy(world)
        self.tri_world = cp.asnumpy(triangles)
        self.tri_area = cp.asnumpy(length / 2)
        self.tri_normal = cp.asnumpy(cross / cp.maximum(length[:, None], EPS))
        faces = len(self.counts)
        self.face_area = np.bincount(self.tri_face, self.tri_area, minlength=faces)
        centers = self.tri_world.mean(axis=1)
        weight = np.maximum(self.face_area, EPS)
        self.face_center = np.stack([np.bincount(self.tri_face, centers[:, a] * self.tri_area, minlength=faces) / weight for a in range(3)], axis=1)
        normal = np.stack([np.bincount(self.tri_face, self.tri_normal[:, a] * self.tri_area, minlength=faces) for a in range(3)], axis=1)
        self.face_normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), EPS)
        # welding by position joins faces across UV and normal seams, where vertex indices are split
        _, weld = np.unique(np.round(self.world_points / (WELD_M / self.units)).astype(np.int64), axis=0, return_inverse=True)
        self.weld = np.asarray(weld).ravel()
        self.weld_position = np.zeros((int(self.weld.max()) + 1, 3))
        self.weld_position[self.weld] = self.world_points
        following = np.arange(len(self.indices)) + 1
        following[self.offsets + self.counts - 1] = self.offsets
        self.edge_face = np.repeat(np.arange(faces), self.counts)
        self.edge_a = self.weld[self.indices]
        self.edge_b = self.weld[self.indices[following]]
        low, high = np.minimum(self.edge_a, self.edge_b), np.maximum(self.edge_a, self.edge_b)
        _, edge_id = np.unique(np.stack((low, high), axis=1), axis=0, return_inverse=True)
        self.edge_id = np.asarray(edge_id).ravel()
        order = np.argsort(self.edge_id, kind="stable")
        self.neighbors = [set() for _ in range(faces)]
        groups = np.split(order, np.flatnonzero(np.diff(self.edge_id[order])) + 1)
        for group in groups:
            owners = self.edge_face[group]
            for face in owners:
                self.neighbors[int(face)].update(int(other) for other in owners if other != face)
        self.holes = {int(i) for i in (mesh.GetHoleIndicesAttr().Get() or [])}
        default, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        self.face_material = np.full(faces, str(default.GetPath()) if default else "", dtype=object)
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            bound, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            members = np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64)
            if bound and len(members):
                self.face_material[members] = str(bound.GetPath())

    def barrier_distance(self, face_ids):
        """Distance from each face centroid to the nearest edge a patch cannot cross: the mesh border, a hole, a material change or a crease sharper than the patch normal limit."""
        cosine = np.cos(np.radians(PATCH_MAX_NORMAL_DEG))
        order = np.argsort(self.edge_id, kind="stable")
        ids = self.edge_id[order]
        starts = np.flatnonzero(np.r_[True, np.diff(ids) > 0])
        sizes = np.diff(np.r_[starts, len(ids)])
        barrier = []
        for start, size in zip(starts, sizes, strict=True):
            owners = self.edge_face[order[start:start + size]]
            first = int(owners[0])
            if size == 1 or first in self.holes:
                barrier.append(order[start])
                continue
            for other in owners[1:]:
                other = int(other)
                if other in self.holes or self.face_material[other] != self.face_material[first] or float(self.face_normal[other] @ self.face_normal[first]) < cosine:
                    barrier.append(order[start])
                    break
        if not barrier:
            return np.full(len(face_ids), np.inf)
        barrier = np.asarray(barrier)
        a = cp.asarray(self.weld_position[self.edge_a[barrier]])
        direction = cp.asarray(self.weld_position[self.edge_b[barrier]]) - a
        squared = cp.maximum((direction * direction).sum(axis=1), EPS)
        result = np.empty(len(face_ids))
        chunk = int(os.environ.get("G1_12S_BARRIER_CHUNK", "2048"))
        for begin in range(0, len(face_ids), chunk):
            centers = cp.asarray(self.face_center[face_ids[begin:begin + chunk]])
            offset = centers[:, None, :] - a[None]
            t = cp.clip((offset * direction[None]).sum(-1) / squared[None], 0.0, 1.0)
            result[begin:begin + chunk] = cp.asnumpy(cp.linalg.norm(offset - t[..., None] * direction[None], axis=-1).min(axis=1))
        return result

    def material(self, face):
        """The material a source face renders with, its subset binding when it has one."""
        path = self.face_material[int(face)]
        return UsdShade.Material(self.prim.GetStage().GetPrimAtPath(path)) if path else None


def site_frame(faces, face, camera_position):
    """A tangent frame at a face centroid whose normal is the face's winding normal; refused when the face looks away from the camera."""
    center = faces.face_center[face]
    normal = faces.face_normal[face]
    if float(normal @ (np.asarray(camera_position, dtype=np.float64) - center)) <= 0:
        return None
    corners = faces.tri_world[np.flatnonzero(faces.tri_face == face)[0]]
    tangent = corners[1] - corners[0]
    tangent -= (tangent @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    return center, tangent, np.cross(normal, tangent), normal


def _boundary_loop(faces, patch):
    """The oriented welded boundary loop of a patch, or None when the patch is not a disc (several loops or a pinched vertex)."""
    members = np.isin(faces.edge_face, np.fromiter(patch, dtype=np.int64))
    edges = np.flatnonzero(members)
    counts = np.bincount(faces.edge_id[edges], minlength=int(faces.edge_id.max()) + 1)
    boundary = edges[counts[faces.edge_id[edges]] == 1]
    following = {}
    for edge in boundary:
        start = int(faces.edge_a[edge])
        if start in following:
            return None
        following[start] = int(faces.edge_b[edge])
    if not following:
        return None
    first = next(iter(following))
    loop, current = [first], following[first]
    while current != first:
        if current not in following or len(loop) > len(following):
            return None
        loop.append(current)
        current = following[current]
    return np.asarray(loop) if len(loop) == len(following) else None


def _segment_distance(starts, ends):
    """Distance from the origin to each 2D segment."""
    direction = ends - starts
    t = np.clip(-(starts * direction).sum(axis=1) / np.maximum((direction * direction).sum(axis=1), EPS), 0.0, 1.0)
    return np.linalg.norm(starts + t[:, None] * direction, axis=1)


def evaluate_patch(faces, patch, frame, required_radius):
    """The patch's projected boundary and inscribed radius when it is a star-shaped height-field disc around the site, else None with the reason."""
    center, tangent, bitangent, normal = frame
    loop = _boundary_loop(faces, patch)
    if loop is None:
        return None, "boundary is not one simple loop"
    plane = np.stack((tangent, bitangent), axis=1)
    loop_xy = (faces.weld_position[loop] - center) @ plane
    signed = 0.5 * np.sum(loop_xy[:, 0] * np.roll(loop_xy[:, 1], -1) - np.roll(loop_xy[:, 0], -1) * loop_xy[:, 1])
    if signed < 0:
        loop, loop_xy, signed = loop[::-1], loop_xy[::-1], -signed
    angles = np.arctan2(loop_xy[:, 1], loop_xy[:, 0])
    turns = np.angle(np.exp(1j * (np.roll(angles, -1) - angles)))
    if np.any(turns <= EPS) or abs(float(turns.sum()) - 2 * np.pi) > 1e-6:
        return None, "boundary is not star-shaped about the site"
    radius = float(_segment_distance(loop_xy, np.roll(loop_xy, -1, axis=0)).min())
    if radius < required_radius:
        return None, f"inscribed radius {radius * faces.units:.6g} m below required {required_radius * faces.units:.6g} m"
    triangles = np.flatnonzero(np.isin(faces.tri_face, np.fromiter(patch, dtype=np.int64)))
    tri_xy = (faces.tri_world[triangles] - center) @ plane
    tri_signed = 0.5 * ((tri_xy[:, 1, 0] - tri_xy[:, 0, 0]) * (tri_xy[:, 2, 1] - tri_xy[:, 0, 1]) - (tri_xy[:, 2, 0] - tri_xy[:, 0, 0]) * (tri_xy[:, 1, 1] - tri_xy[:, 0, 1]))
    fold = float(abs(tri_signed.sum() - signed)) * faces.units**2
    tolerance = float(os.environ.get("G1_12S_AREA_TOLERANCE_M2", "1e-8"))
    if np.any(tri_signed <= 0) or fold > tolerance:
        return None, f"patch folds over the tangent plane (projected area error {fold:.3g} m2)"
    return {"loop": loop, "loop_xy": loop_xy, "triangles": triangles, "tri_xy": tri_xy, "inscribed_radius": radius, "polygon_area": float(signed), "height_field_area_error_m2": fold}, None


def grow_patch(faces, seed_face, frame, required_radius, max_faces):
    """Grow a patch of same-material faces from the seed in order of centroid distance until it is a star-shaped height-field disc whose inscribed radius covers the footprint."""
    import heapq

    center, _, _, normal = frame
    cosine = np.cos(np.radians(PATCH_MAX_NORMAL_DEG))
    material = faces.face_material[seed_face]

    def allowed(face):
        return face not in faces.holes and faces.face_material[face] == material and float(faces.face_normal[face] @ normal) >= cosine

    distance = np.linalg.norm(faces.face_center - center, axis=1)
    patch, frontier, queued = {int(seed_face)}, [], {int(seed_face)}
    for other in faces.neighbors[seed_face]:
        if allowed(other):
            heapq.heappush(frontier, (float(distance[other]), other))
            queued.add(other)
    reason = "seed face alone"
    while True:
        result, reason = evaluate_patch(faces, patch, frame, required_radius)
        if result is not None:
            return patch, result
        if not frontier or len(patch) >= max_faces:
            raise RuntimeError(f"no patch around face {seed_face} of {faces.prim.GetPath()} within {max_faces} faces: {reason}")
        for _ in range(PATCH_GROWTH_BATCH):
            if not frontier:
                break
            _, face = heapq.heappop(frontier)
            patch.add(face)
            for other in faces.neighbors[face]:
                if other not in queued and allowed(other):
                    heapq.heappush(frontier, (float(distance[other]), other))
                    queued.add(other)


def _locate(points_xy, tri_xy):
    """Index of a patch triangle containing each 2D point and its barycentric weights; refused when a point lies outside the patch."""
    a, b, c = tri_xy[:, 0], tri_xy[:, 1], tri_xy[:, 2]
    v0, v1 = cp.asarray(b - a), cp.asarray(c - a)
    v2 = cp.asarray(points_xy)[:, None, :] - cp.asarray(a)[None]
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0[None]).sum(-1), (v2 * v1[None]).sum(-1)
    denominator = cp.maximum(d00 * d11 - d01 * d01, EPS)
    w1 = (d11[None] * d20 - d01[None] * d21) / denominator[None]
    w2 = (d00[None] * d21 - d01[None] * d20) / denominator[None]
    w0 = 1 - w1 - w2
    inside = (w0 >= -BARY_EPS) & (w1 >= -BARY_EPS) & (w2 >= -BARY_EPS)
    if not bool(cp.all(cp.any(inside, axis=1))):
        raise RuntimeError("a replacement vertex falls outside every patch triangle")
    which = cp.argmax(inside, axis=1)
    rows = cp.arange(len(points_xy))
    weights = cp.stack((w0[rows, which], w1[rows, which], w2[rows, which]), axis=1)
    return cp.asnumpy(which), cp.asnumpy(weights)


def replace_patch(stage, faces, patch, evaluation, frame, path, size_m, kind, relief_ratio, width_ratio, lift_ratio, segments, rings, damage_material=None):
    """Remove a patch of source faces and fill its boundary with a crater or an open lifted slit that conforms to the patch surface, optionally re-shading the damaged faces."""
    if segments < 3 or rings < 1 or not 0 < width_ratio < 1 or relief_ratio <= 0 or lift_ratio <= 0:
        raise ValueError("invalid surface resolution or shape ratios")
    units = faces.units
    center, tangent, bitangent, normal = frame
    loop, loop_xy, tri_xy = evaluation["loop"], evaluation["loop_xy"], evaluation["tri_xy"]
    radius = size_m / units / 2
    half_width = radius * width_ratio
    if kind == "crater":
        angles = np.linspace(-np.pi, np.pi, segments, endpoint=False)
    else:
        angles = np.arctan2([-half_width, -half_width, half_width, half_width], [-radius, radius, radius, -radius])
    angles = np.sort(np.concatenate((angles, np.arctan2(loop_xy[:, 1], loop_xy[:, 0]))))
    angles = angles[np.concatenate(([True], np.diff(angles) > EPS))]
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    starts, ends = loop_xy, np.roll(loop_xy, -1, axis=0)
    edges = ends - starts
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]  # noqa: E731
    denominator = cross(directions[:, None], edges[None])
    safe = np.where(np.abs(denominator) > EPS, denominator, np.nan)
    t = cross(starts[None], edges[None]) / safe
    u = cross(starts[None], directions[:, None]) / safe
    hits = np.where((t > 0) & (u >= -1e-12) & (u <= 1 + 1e-12), t, np.inf)
    nearest = np.argmin(hits, axis=1)
    distance = hits[np.arange(len(angles)), nearest]
    if not np.all(np.isfinite(distance)):
        raise RuntimeError("ray boundary construction failed")
    fraction = np.clip(u[np.arange(len(angles)), nearest], 0.0, 1.0)
    loop_world = faces.weld_position[loop]
    outer_world = loop_world[nearest] + fraction[:, None] * (np.roll(loop_world, -1, axis=0)[nearest] - loop_world[nearest])
    inner_radius = np.full(len(angles), radius) if kind == "crater" else np.minimum(radius / np.maximum(np.abs(directions[:, 0]), EPS), half_width / np.maximum(np.abs(directions[:, 1]), EPS))
    if not np.all(inner_radius < distance):
        raise RuntimeError("damage footprint crosses the patch boundary")
    outer = directions * distance[:, None]
    inner = directions * inner_radius[:, None]
    xy, z, faces_out = [outer, inner], [np.zeros(len(angles)), np.zeros(len(angles))], []
    n = len(angles)
    for i in range(n):
        j = (i + 1) % n
        faces_out.extend(((i, j, n + j), (i, n + j, n + i)))
    gap_ratio = float(os.environ.get("G1_12S_TEAR_GAP_RATIO", "0.2"))
    if kind == "crater":
        for ring in range(1, rings):
            share = 1 - ring / rings
            xy.append(inner * share)
            z.append(np.full(n, -size_m * relief_ratio / units * (1 - share**2)))
            start = (ring + 1) * n
            for i in range(n):
                j = (i + 1) % n
                faces_out.extend(((start - n + i, start - n + j, start + j), (start - n + i, start + j, start + i)))
        center_index = (rings + 1) * n
        xy.append(np.zeros((1, 2)))
        z.append(np.asarray([-size_m * relief_ratio / units]))
        for i in range(n):
            faces_out.append((rings * n + i, rings * n + (i + 1) % n, center_index))
    else:
        if not 0 < gap_ratio < 1:
            raise ValueError("tear gap ratio must be inside (0, 1)")
        for side in (-1, 1):
            lower, upper = sorted((side * half_width, side * half_width * gap_ratio))
            start = sum(len(a) for a in xy)
            xy.append(np.asarray([[-radius, lower], [radius, lower], [radius, upper], [-radius, upper]]))
            z.append(np.asarray([size_m * lift_ratio / units if abs(y) < half_width else 0 for y in (lower, lower, upper, upper)]))
            faces_out.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))
    xy = np.concatenate(xy)
    z = np.concatenate(z)
    face_xy = xy[np.asarray(faces_out)]
    signed_areas = cross(face_xy[:, 1] - face_xy[:, 0], face_xy[:, 2] - face_xy[:, 0]) / 2
    opening = 0.0 if kind == "crater" else size_m**2 * width_ratio * gap_ratio
    area_error = abs(float(signed_areas.sum()) * units**2 - (evaluation["polygon_area"] * units**2 - opening))
    tolerance = float(os.environ.get("G1_12S_AREA_TOLERANCE_M2", "1e-8"))
    if np.any(signed_areas <= 0) or area_error > tolerance:
        raise RuntimeError(f"patch replacement invalid: inverted/degenerate={bool(np.any(signed_areas <= 0))} projected_area_error_m2={area_error} tolerance_m2={tolerance}")
    # interior vertices sit on the source surface under them, displaced along the site normal by the damage relief
    triangles = evaluation["triangles"]
    which, weights = _locate(xy, tri_xy)
    surface = np.einsum("pk,pkd->pd", weights, faces.tri_world[triangles][which])
    surface[:n] = outer_world
    world_points = surface + z[:, None] * normal
    print(f"[G1-12S patch] prim={faces.prim.GetPath()} faces={len(patch)} kind={kind} size_m={size_m} inscribed_m={evaluation['inscribed_radius'] * units:.6g} opening_m2={opening} projected_area_error_m2={area_error}", flush=True)
    parent = stage.GetPrimAtPath(str(Sdf.Path(path).GetParentPath()))
    parent_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(parent), dtype=np.float64)
    local_points = (np.c_[world_points, np.ones(len(world_points))] @ np.linalg.inv(parent_matrix))[:, :3]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in local_points.tolist()])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces_out))
    mesh.CreateFaceVertexIndicesAttr([i for f in faces_out for i in f])
    mesh.CreateSubdivisionSchemeAttr().Set("none")
    source = UsdGeom.Mesh(faces.prim)
    mesh.CreateDoubleSidedAttr().Set(source.GetDoubleSidedAttr().Get())
    damaged = list(range(2 * n, len(faces_out)))
    corners = faces.tri_corner[triangles][which]
    source_normals = source.GetNormalsAttr().Get()
    if source_normals:
        if source.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying:
            raise ValueError(f"unsupported source normal interpolation: {source.GetNormalsInterpolation()}")
        normals = np.asarray(source_normals, dtype=np.float64)[corners]
        normals = normals @ np.linalg.inv(faces.matrix[:3, :3]).T @ parent_matrix[:3, :3].T
        smooth = np.einsum("pk,pkd->pd", weights, normals)
        smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
        index = np.asarray(faces_out)
        flat = np.cross(local_points[index[:, 1]] - local_points[index[:, 0]], local_points[index[:, 2]] - local_points[index[:, 0]])
        flat /= np.linalg.norm(flat, axis=1, keepdims=True)
        flat *= np.sign(np.sum(flat * smooth[index].mean(axis=1), axis=1))[:, None]
        per_corner = smooth[index].copy()
        per_corner[2 * n:] = flat[2 * n:, None, :]
        mesh.CreateNormalsAttr([Gf.Vec3f(*v) for v in per_corner.reshape(-1, 3).tolist()])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    st = UsdGeom.PrimvarsAPI(faces.prim).GetPrimvar("st")
    if st and st.HasValue():
        if st.GetInterpolation() != "faceVarying":
            raise ValueError(f"unsupported source UV interpolation: {st.GetInterpolation()}")
        uv = np.asarray(st.ComputeFlattened(), dtype=np.float64)[corners]
        mapped = np.einsum("pk,pkd->pd", weights, uv)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", st.GetTypeName(), "vertex").Set([Gf.Vec2f(*v) for v in mapped.tolist()])
    material = faces.material(next(iter(patch)))
    if not material:
        raise RuntimeError(f"source surface has no material: {faces.prim.GetPath()}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if damage_material is not None:
        subset = UsdGeom.Subset.Define(stage, Sdf.Path(path).AppendChild("DamagedFaces"))
        subset.CreateElementTypeAttr().Set(UsdGeom.Tokens.face)
        subset.CreateIndicesAttr().Set(damaged)
        subset.CreateFamilyNameAttr().Set(UsdShade.Tokens.materialBind)
        UsdGeom.Subset.SetFamilyType(mesh, UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(damage_material)
    removed = sorted(int(face) for face in patch)
    source.CreateHoleIndicesAttr().Set(sorted(set(list(source.GetHoleIndicesAttr().Get() or []) + removed)))
    return mesh.GetPrim(), {
        "hole_face_indices": removed, "faces_removed": len(removed), "source_patch_area_m2": float(faces.face_area[removed].sum()) * units**2,
        "replacement_faces": len(faces_out), "damaged_face_indices": damaged, "damaged_faces_reshaded": damage_material is not None,
        "normals": "source-interpolated fill, geometric damaged faces" if source_normals else "renderer-derived",
        "removed_area_m2": opening, "projected_area_error_m2": area_error, "surface_displacement_m": float(np.max(np.abs(z))) * units,
        "source_material": str(material.GetPath()),
        "patch": {"faces": len(removed), "inscribed_radius_m": evaluation["inscribed_radius"] * units, "required_radius_m": evaluation["required_radius"] * units,
                  "height_field_area_error_m2": evaluation["height_field_area_error_m2"], "max_normal_deviation_deg": PATCH_MAX_NORMAL_DEG, "boundary_vertices": int(len(loop))},
    }


def patch_site(stage, prims, size_m, footprint_m, camera_position, rng, visible=None, max_faces=4096, max_attempts=64):
    """Choose a seeded, camera-facing, optionally reference-visible face and grow a patch around it that covers the footprint; refused rather than shrunk when no site fits."""
    units = UsdGeom.GetStageMetersPerUnit(stage)
    required = footprint_m / 2 / MARGIN / units
    cache = UsdGeom.XformCache()
    candidates, counts = [], {"meshes": 0, "facing": 0, "visible": 0, "clear_of_barriers": 0}
    for prim in prims:
        faces = MeshFaces(prim, cache)
        counts["meshes"] += 1
        facing = (faces.face_normal * (np.asarray(camera_position, dtype=np.float64) - faces.face_center)).sum(axis=1) > 0
        ids = np.flatnonzero(facing & (faces.face_area > EPS) & ~np.isin(np.arange(len(faces.counts)), list(faces.holes)))
        counts["facing"] += len(ids)
        if len(ids) and visible is not None:
            ids = ids[visible(str(prim.GetPath()), faces.face_center[ids])]
        counts["visible"] += len(ids)
        if len(ids):
            # a site whose footprint would reach a border, hole, material change or crease cannot hold a patch, so it never enters the draw
            ids = ids[faces.barrier_distance(ids) >= required]
        counts["clear_of_barriers"] += len(ids)
        if len(ids):
            candidates.append((faces, ids))
    print(f"[G1-12S patch candidates] size_m={size_m} footprint_m={footprint_m} required_radius_m={required * units:.6g} {counts}", flush=True)
    if not candidates:
        raise RuntimeError(f"no camera-facing{' reference-visible' if visible is not None else ''} face clear of barriers for size_m={size_m} ({counts}); preserve size and revise the viewing geometry")
    reasons = []
    for attempt in range(max_attempts):
        faces, ids = candidates[int(rng.integers(len(candidates)))]
        face = int(ids[int(rng.integers(len(ids)))])
        frame = site_frame(faces, face, camera_position)
        if frame is None:
            continue
        try:
            patch, evaluation = grow_patch(faces, face, frame, required, max_faces)
        except RuntimeError as error:
            reasons.append(str(error))
            print(f"[G1-12S patch site] attempt={attempt} prim={faces.prim.GetPath()} face={face} refused={error}", flush=True)
            continue
        evaluation["required_radius"] = required
        return faces, face, frame, patch, evaluation, attempt
    raise RuntimeError(f"no patch site covers footprint_m={footprint_m} in {max_attempts} attempts; last reasons {reasons[-3:]}")


def world_triangles(prim, cache=None):
    """World-space fan triangles of a mesh with its hole faces left out, without building adjacency, for ray casting."""
    cache = cache or UsdGeom.XformCache()
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    points = mesh.GetPointsAttr().Get()
    if not len(counts) or points is None or np.any(counts < 3):
        return np.zeros((0, 3, 3))
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    fans = counts - 2
    face = np.repeat(np.arange(len(counts)), fans)
    step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
    base = offsets[face]
    corner = np.stack((base, base + step, base + step + 1), axis=1)
    holes = np.asarray(mesh.GetHoleIndicesAttr().Get() or [], dtype=np.int64)
    corner = corner[~np.isin(face, holes)]
    matrix = cp.asarray(np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64))
    local = cp.asarray(np.asarray(points, dtype=np.float64))
    world = (cp.concatenate((local, cp.ones((len(local), 1))), axis=1) @ matrix)[:, :3]
    return cp.asnumpy(world[cp.asarray(indices[corner])])
