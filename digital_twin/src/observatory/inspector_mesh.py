"""Deterministic polygon builders for the inspector exterior: bevelled boxes, revolved profiles, tubes, discs, lattices, with flat or analytic normals and metre-scaled UVs."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

AXES = {"+X": np.array([1.0, 0.0, 0.0]), "-X": np.array([-1.0, 0.0, 0.0]), "+Y": np.array([0.0, 1.0, 0.0]), "-Y": np.array([0.0, -1.0, 0.0]), "+Z": np.array([0.0, 0.0, 1.0]), "-Z": np.array([0.0, 0.0, -1.0])}


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("zero-length vector has no direction")
    return v / n


def frame_for(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to the axis, chosen so cardinal axes give cardinal frames (exact bounds on revolved rims)."""
    a = unit(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(helper, a))
    v = np.cross(a, u)
    return u, v


@dataclass
class MeshBuilder:
    """Accumulates polygons for one UsdGeom.Mesh with face-varying normals and UVs."""

    material: str
    points: list[np.ndarray] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    normals: list[np.ndarray] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    uv_scale: float = 1.0

    def add_polygon(self, pts: Iterable[np.ndarray], normals: Iterable[np.ndarray] | None = None, uvs: Iterable[tuple[float, float]] | None = None) -> None:
        pts = [np.asarray(p, dtype=float) for p in pts]
        if len(pts) < 3:
            raise ValueError("polygon needs three or more points")
        if normals is None:
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            if np.linalg.norm(n) == 0.0:
                n = np.cross(pts[2] - pts[0], pts[-1] - pts[0])
            n = unit(n)
            normals = [n] * len(pts)
        else:
            normals = [unit(np.asarray(m, dtype=float)) for m in normals]
        if uvs is None:
            uvs = planar_uvs(pts, normals[0], self.uv_scale)
        base = len(self.points)
        self.points.extend(pts)
        self.counts.append(len(pts))
        self.indices.extend(range(base, base + len(pts)))
        self.normals.extend(normals)
        self.uvs.extend(uvs)

    def add_quad(self, a, b, c, d, **kw) -> None:
        self.add_polygon([a, b, c, d], **kw)

    def triangle_count(self) -> int:
        return sum(max(c - 2, 0) for c in self.counts)

    def merge(self, other: MeshBuilder) -> None:
        base = len(self.points)
        self.points.extend(other.points)
        self.counts.extend(other.counts)
        self.indices.extend(i + base for i in other.indices)
        self.normals.extend(other.normals)
        self.uvs.extend(other.uvs)

    def bounds(self) -> np.ndarray:
        pts = np.asarray(self.points)
        return np.stack((pts.min(axis=0), pts.max(axis=0)))

    def to_usd(self, stage: Usd.Stage, path: str, parent_world: Gf.Matrix4d | None = None) -> UsdGeom.Mesh:
        """Author the mesh at path, expressing body-frame points in the parent's local frame."""
        if not self.points:
            raise ValueError(f"empty mesh: {path}")
        pts = np.asarray(self.points, dtype=float)
        nrm = np.asarray(self.normals, dtype=float)
        if parent_world is not None:
            inverse = np.asarray(parent_world.GetInverse())
            pts = pts @ inverse[:3, :3] + inverse[3, :3]
            rotation = inverse[:3, :3]
            nrm = nrm @ rotation
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(self.counts))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(self.indices))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(False)
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in self.uvs]))
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
        if extent:
            mesh.CreateExtentAttr(extent)
        mesh.GetPrim().CreateAttribute("inspector:material", Sdf.ValueTypeNames.Token).Set(self.material)
        return mesh


def planar_uvs(pts: list[np.ndarray], normal: np.ndarray, scale: float) -> list[tuple[float, float]]:
    """Project points onto the plane perpendicular to the normal, in metres times scale."""
    n = unit(normal)
    u_axis, v_axis = frame_for(n)
    return [(float(np.dot(p, u_axis)) * scale, float(np.dot(p, v_axis)) * scale) for p in pts]


def box(builder: MeshBuilder, lo, hi, *, bevel: float = 0.0, faces: Iterable[str] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")) -> None:
    """Axis-aligned box filling [lo, hi] exactly; a positive bevel chamfers every edge and corner while keeping the face planes on the bounds."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if np.any(hi <= lo):
        raise ValueError(f"box needs positive extents: {lo} {hi}")
    b = min(float(bevel), float((hi - lo).min()) / 3.0)
    faces = tuple(faces)
    if b <= 0.0:
        for name in faces:
            builder.add_polygon(face_corners(lo, hi, name))
        return
    # Chamfered box: 6 inset faces, 12 edge quads, 8 corner triangles.
    def corner(sx, sy, sz, inset_axis):
        p = np.array([hi[0] if sx > 0 else lo[0], hi[1] if sy > 0 else lo[1], hi[2] if sz > 0 else lo[2]])
        for axis in range(3):
            if axis != inset_axis:
                p[axis] -= b * (1 if (sx, sy, sz)[axis] > 0 else -1)
        return p

    signs = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    axis_index = {"X": 0, "Y": 1, "Z": 2}
    for name in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"):
        axis = axis_index[name[1]]
        sign = 1 if name[0] == "+" else -1
        quad = [corner(*s, axis) for s in signs if s[axis] == sign]
        quad = order_ccw(quad, AXES[name])
        if name in faces:
            builder.add_polygon(quad)
    # edges: for each pair of axes (a, b) and sign combos, quad between the two inset faces
    for a in range(3):
        for c in range(a + 1, 3):
            third = 3 - a - c
            for sa in (-1, 1):
                for sc in (-1, 1):
                    quad = []
                    for st in (-1, 1):
                        s = [0, 0, 0]
                        s[a], s[c], s[third] = sa, sc, st
                        quad.append(corner(*s, a))
                        quad.append(corner(*s, c))
                    normal = unit(np.eye(3)[a] * sa + np.eye(3)[c] * sc)
                    builder.add_polygon(order_ccw(quad, normal), normals=[normal] * 4)
    for s in signs:
        tri = [corner(*s, axis) for axis in range(3)]
        normal = unit(np.array(s, dtype=float))
        builder.add_polygon(order_ccw(tri, normal), normals=[normal] * 3)


def prism(builder: MeshBuilder, polygon: list[np.ndarray], *, axis: int, a0: float, a1: float) -> None:
    """Straight prism: a convex planar polygon (points with the extrusion coordinate ignored) extruded along one axis from a0 to a1, capped at both ends."""
    if a1 <= a0:
        raise ValueError("prism needs a1 greater than a0")
    pts = [np.asarray(p, dtype=float).copy() for p in polygon]
    if len(pts) < 3:
        raise ValueError("prism needs at least three polygon points")
    normal = np.eye(3)[axis]
    bottom = []
    top = []
    for q in pts:
        b = q.copy()
        b[axis] = a0
        u = q.copy()
        u[axis] = a1
        bottom.append(b)
        top.append(u)
    builder.add_polygon(order_ccw(bottom, -normal), normals=[-normal] * len(bottom))
    builder.add_polygon(order_ccw(top, normal), normals=[normal] * len(top))
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        quad = [bottom[i], bottom[j], top[j], top[i]]
        edge = top[j] - bottom[i]
        side_normal = unit(np.cross(bottom[j] - bottom[i], edge))
        # orient every side outward: away from the polygon centroid
        centroid = np.mean(bottom + top, axis=0)
        if side_normal @ (np.mean(quad, axis=0) - centroid) < 0:
            side_normal = -side_normal
        builder.add_polygon(order_ccw(quad, side_normal), normals=[side_normal] * 4)


def face_corners(lo, hi, name: str) -> list[np.ndarray]:
    axis = {"X": 0, "Y": 1, "Z": 2}[name[1]]
    sign = 1 if name[0] == "+" else -1
    pts = []
    for sa in (-1, 1):
        for sb in (-1, 1):
            p = np.zeros(3)
            p[axis] = hi[axis] if sign > 0 else lo[axis]
            others = [i for i in range(3) if i != axis]
            p[others[0]] = hi[others[0]] if sa > 0 else lo[others[0]]
            p[others[1]] = hi[others[1]] if sb > 0 else lo[others[1]]
            pts.append(p)
    return order_ccw(pts, AXES[name])


def order_ccw(pts: list[np.ndarray], normal: np.ndarray) -> list[np.ndarray]:
    """Order coplanar points counter-clockwise about the outward normal."""
    pts = [np.asarray(p, dtype=float) for p in pts]
    centre = np.mean(pts, axis=0)
    u, v = frame_for(normal)
    angles = [math.atan2(float(np.dot(p - centre, v)), float(np.dot(p - centre, u))) for p in pts]
    ordered = [p for _, p in sorted(zip(angles, pts, strict=False), key=lambda t: t[0])]
    if np.dot(np.cross(ordered[1] - ordered[0], ordered[2] - ordered[0]), normal) < 0:
        ordered.reverse()
    return ordered


def revolve(builder: MeshBuilder, profile: list[tuple[float, float]], *, origin, axis, segments: int, radial_scale=(1.0, 1.0), cap_start: bool = False, cap_end: bool = False, phase: float = 0.0, flip: bool = False) -> None:
    """Revolve a (axial, radial) polyline about an axis through origin; radial_scale stretches the two transverse axes so a rim can fill an exact box."""
    origin = np.asarray(origin, dtype=float)
    a = unit(np.asarray(axis, dtype=float))
    u, v = frame_for(a)
    rings = []
    for axial, radial in profile:
        ring = []
        for k in range(segments):
            ang = phase + math.tau * k / segments
            ring.append(origin + a * axial + u * (radial * radial_scale[0] * math.cos(ang)) + v * (radial * radial_scale[1] * math.sin(ang)))
        rings.append(ring)
    # analytic normals from profile slope
    prof = np.asarray(profile, dtype=float)
    for i in range(len(prof) - 1):
        (a0, r0), (a1, r1) = prof[i], prof[i + 1]
        da, dr = a1 - a0, r1 - r0
        for k in range(segments):
            k1 = (k + 1) % segments
            quad = [rings[i][k], rings[i][k1], rings[i + 1][k1], rings[i + 1][k]]
            normals = []
            for ang_k in (k, k1, k1, k):
                ang = phase + math.tau * ang_k / segments
                radial_dir = u * math.cos(ang) * radial_scale[1] + v * math.sin(ang) * radial_scale[0]
                n = unit(radial_dir * da - a * dr) if (abs(da) + abs(dr)) > 0 else radial_dir
                normals.append(-n if flip else n)
            if flip:
                quad.reverse()
                normals.reverse()
            if np.linalg.norm(quad[0] - quad[1]) < 1e-12 and np.linalg.norm(quad[2] - quad[3]) < 1e-12:
                continue
            if np.linalg.norm(quad[0] - quad[1]) < 1e-12:
                builder.add_polygon([quad[0], quad[2], quad[3]], normals=[normals[0], normals[2], normals[3]], uvs=[(ang_k / segments, prof[i][0]) for ang_k in (k, k1, k)])
            elif np.linalg.norm(quad[2] - quad[3]) < 1e-12:
                builder.add_polygon([quad[0], quad[1], quad[2]], normals=normals[:3], uvs=[(ang_k / segments, prof[i][0]) for ang_k in (k, k1, k1)])
            else:
                builder.add_polygon(quad, normals=normals, uvs=[(k / segments, a0), ((k + 1) / segments, a0), ((k + 1) / segments, a1), (k / segments, a1)])
    if cap_start and prof[0][1] > 0:
        ring = rings[0]
        n = -a if not flip else a
        builder.add_polygon(list(reversed(ring)) if not flip else ring, normals=[n] * segments)
    if cap_end and prof[-1][1] > 0:
        ring = rings[-1]
        n = a if not flip else -a
        builder.add_polygon(ring if not flip else list(reversed(ring)), normals=[n] * segments)


def cylinder(builder: MeshBuilder, *, origin, axis, length: float, radius: float, segments: int = 32, radial_scale=(1.0, 1.0), caps: bool = True, phase: float = 0.0) -> None:
    revolve(builder, [(0.0, radius), (length, radius)], origin=origin, axis=axis, segments=segments, radial_scale=radial_scale, cap_start=caps, cap_end=caps, phase=phase)


def tube(builder: MeshBuilder, *, origin, axis, length: float, outer: float, inner: float, segments: int = 32, radial_scale=(1.0, 1.0), phase: float = 0.0) -> None:
    """Hollow cylinder with annular end faces and an inward-facing inner wall."""
    profile = [(0.0, inner), (0.0, outer), (length, outer), (length, inner), (0.0, inner)]
    revolve(builder, profile, origin=origin, axis=axis, segments=segments, radial_scale=radial_scale, phase=phase)


def disc(builder: MeshBuilder, *, centre, normal, radius: float, segments: int = 24, radial_scale=(1.0, 1.0), phase: float = 0.0) -> None:
    centre = np.asarray(centre, dtype=float)
    n = unit(np.asarray(normal, dtype=float))
    u, v = frame_for(n)
    ring = [centre + u * (radius * radial_scale[0] * math.cos(phase + math.tau * k / segments)) + v * (radius * radial_scale[1] * math.sin(phase + math.tau * k / segments)) for k in range(segments)]
    builder.add_polygon(ring, normals=[n] * segments)


def hex_prism(builder: MeshBuilder, *, centre, normal, radius: float, height: float) -> None:
    """Hex head standing on the surface at centre, pointing along the normal."""
    revolve(builder, [(0.0, radius), (height, radius)], origin=centre, axis=normal, segments=6, cap_end=True, phase=math.pi / 6)


def polyline_tube(builder: MeshBuilder, points: list[np.ndarray], *, radius: float, segments: int = 12, caps: bool = True) -> None:
    """Sweep a circle along a polyline with parallel-transport frames."""
    raw = [np.asarray(p, dtype=float) for p in points]
    pts = [raw[0]]
    for p in raw[1:]:
        if np.linalg.norm(p - pts[-1]) > 1e-9:
            pts.append(p)
    if len(pts) < 2:
        raise ValueError("tube needs at least two distinct points")
    tangents = []
    for i in range(len(pts)):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == len(pts) - 1:
            t = pts[-1] - pts[-2]
        else:
            t = unit(pts[i + 1] - pts[i]) + unit(pts[i] - pts[i - 1])
            if np.linalg.norm(t) < 1e-9:
                t = pts[i + 1] - pts[i]
        tangents.append(unit(t))
    u, v = frame_for(tangents[0])
    rings = []
    for i, t in enumerate(tangents):
        if i > 0:
            # parallel transport u onto the new tangent
            u = u - t * np.dot(u, t)
            if np.linalg.norm(u) < 1e-9:
                u, _ = frame_for(t)
            u = unit(u)
            v = np.cross(t, u)
        rings.append([(pts[i] + u * radius * math.cos(math.tau * k / segments) + v * radius * math.sin(math.tau * k / segments), unit(u * math.cos(math.tau * k / segments) + v * math.sin(math.tau * k / segments))) for k in range(segments)])
    for i in range(len(rings) - 1):
        for k in range(segments):
            k1 = (k + 1) % segments
            quad = [rings[i][k][0], rings[i][k1][0], rings[i + 1][k1][0], rings[i + 1][k][0]]
            normals = [rings[i][k][1], rings[i][k1][1], rings[i + 1][k1][1], rings[i + 1][k][1]]
            builder.add_polygon(quad, normals=normals, uvs=[(k / segments, i), ((k + 1) / segments, i), ((k + 1) / segments, i + 1), (k / segments, i + 1)])
    if caps:
        builder.add_polygon([p for p, _ in reversed(rings[0])], normals=[-tangents[0]] * segments)
        builder.add_polygon([p for p, _ in rings[-1]], normals=[tangents[-1]] * segments)


def perforation_lattice(holes: MeshBuilder, plate_lo, plate_hi, *, face: str, pitch: float, hole_radius: float, depth: float, margin: float, segments: int = 8) -> int:
    """Recessed hole cups on one face of a plate as a hexagonal lattice; returns the hole count."""
    lo = np.asarray(plate_lo, dtype=float)
    hi = np.asarray(plate_hi, dtype=float)
    normal = AXES[face]
    axis = int(np.argmax(np.abs(normal)))
    others = [i for i in range(3) if i != axis]
    a0, a1 = lo[others[0]] + margin, hi[others[0]] - margin
    b0, b1 = lo[others[1]] + margin, hi[others[1]] - margin
    face_value = hi[axis] if normal[axis] > 0 else lo[axis]
    count = 0
    row = 0
    b = b0 + hole_radius
    row_step = pitch * math.sqrt(3) / 2
    while b <= b1 - hole_radius:
        a = a0 + hole_radius + (pitch / 2 if row % 2 else 0.0)
        while a <= a1 - hole_radius:
            centre = np.zeros(3)
            centre[axis] = face_value
            centre[others[0]] = a
            centre[others[1]] = b
            # cup: wall inward then a floor disc, inward-facing normals seen from outside
            revolve(holes, [(0.0, hole_radius), (-depth, hole_radius), (-depth, 0.0)], origin=centre, axis=normal, segments=segments, flip=True)
            count += 1
            a += pitch
        b += row_step
        row += 1
    return count


def bind(stage: Usd.Stage, mesh: UsdGeom.Mesh, material_path: str) -> None:
    material = UsdShade.Material(stage.GetPrimAtPath(material_path))
    if not material:
        raise ValueError(f"material absent: {material_path}")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
