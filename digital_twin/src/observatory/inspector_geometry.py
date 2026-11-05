"""Procedural VERITAS H exterior on the preserved engineering skeleton: panels, seams, fasteners, perforated radiators, flanged rings, bells, arrays, hood, dish and harness, all in the body frame."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from observatory import inspector_mesh as im

Bounds = tuple[np.ndarray, np.ndarray]


def value(design: dict[str, Any], *keys: str) -> Any:
    node: Any = design
    for key in keys:
        node = node[key]
    return node["value"] if isinstance(node, dict) and "value" in node else node


@dataclass
class Skeleton:
    """World bounds of every preserved prim, keyed by path relative to the vehicle root."""

    root: str
    bounds: dict[str, Bounds]
    root_bounds: Bounds

    def get(self, relative: str) -> Bounds:
        if relative not in self.bounds:
            raise KeyError(f"skeleton has no bounds for {relative}")
        return self.bounds[relative]

    def matching(self, suffix: str) -> list[str]:
        return sorted(p for p in self.bounds if p.endswith(suffix))


def record_skeleton(stage: Usd.Stage, root: str, suffixes: tuple[str, ...]) -> Skeleton:
    """Read the preserved bounds from a source stage."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)

    def bounds_of(path: str) -> Bounds:
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)

    rows: dict[str, Bounds] = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        path = str(prim.GetPath())
        if any(path.endswith(s) for s in suffixes):
            rows[path[len(root) + 1 :]] = bounds_of(path)
    return Skeleton(root=root, bounds=rows, root_bounds=bounds_of(root))


@dataclass
class Exterior:
    """Collected meshes: (parent relative path, mesh name, builder)."""

    meshes: list[tuple[str, str, im.MeshBuilder]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    # inspector:<name> attributes authored on a mesh prim, keyed by its parent-relative path
    attributes: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(self, parent: str, name: str, builder: im.MeshBuilder) -> im.MeshBuilder:
        if not builder.points:
            return builder
        self.meshes.append((parent, name, builder))
        return builder

    def triangles(self) -> int:
        return sum(b.triangle_count() for _, _, b in self.meshes)


# the trunnion hub bolt heads stand this proud of the hub faces
HUB_BOLT_HEIGHT_M = 0.002


# ---------------------------------------------------------------------------------------------------------------------
# generic exact-bounds fills for the skeleton prims


def fill_bell(ext: Exterior, sk: Skeleton, path: str, design: dict[str, Any]) -> None:
    lo, hi = sk.get(path)
    parent = path.rsplit("/", 1)[0]
    tlo, thi = sk.get(parent + "/DarkThroat")
    centre, tcentre = (lo + hi) / 2, (tlo + thi) / 2
    direction = centre - tcentre
    axis = int(np.argmax(np.abs(direction)))
    sign = 1.0 if direction[axis] > 0 else -1.0
    a = np.eye(3)[axis] * sign
    length = hi[axis] - lo[axis]
    others = [i for i in range(3) if i != axis]
    radii = [(hi[o] - lo[o]) / 2 for o in others]
    exit_radius = max(radii)
    scale = (radii[0] / exit_radius, radii[1] / exit_radius)
    # the frame_for helper orders the transverse axes; map scales onto them
    u, v = im.frame_for(a)
    su = radii[others.index(int(np.argmax(np.abs(u))))] / exit_radius
    sv = radii[others.index(int(np.argmax(np.abs(v))))] / exit_radius
    origin = centre.copy()
    origin[axis] = lo[axis] if sign > 0 else hi[axis]
    profile = [(float(t) * length, float(r) * exit_radius) for t, r in value(design, "thruster_cluster", "bell_profile")]
    segments = int(value(design, "thruster_cluster", "bell_segments"))
    lip = float(value(design, "thruster_cluster", "bell_lip_thickness_m"))
    outer = im.MeshBuilder("Titanium")
    im.revolve(outer, profile, origin=origin, axis=a, segments=segments, radial_scale=(su, sv), cap_start=True)
    # inner surface: same profile offset inward, drawn from the exit back toward the throat so it faces inward
    inner_profile = [(t, max(r - lip, r * 0.6)) for t, r in profile]
    exit_ring = [(profile[-1][0], profile[-1][1]), (profile[-1][0], inner_profile[-1][1])]
    im.revolve(outer, exit_ring, origin=origin, axis=a, segments=segments, radial_scale=(su, sv))
    inner = im.MeshBuilder("OpticalBlack")
    im.revolve(inner, list(reversed(inner_profile)), origin=origin, axis=a, segments=segments, radial_scale=(su, sv), flip=True)
    ext.add(parent, "Bell", outer)
    ext.add(parent, "BellInterior", inner)
    tb = im.MeshBuilder("OpticalBlack")
    taxis = int(np.argmax(thi - tlo)) if np.ptp(thi - tlo) > 1e-9 else axis
    torigin = tcentre.copy()
    torigin[axis] = tlo[axis] if sign > 0 else thi[axis]
    tothers = [i for i in range(3) if i != axis]
    tr = [(thi[o] - tlo[o]) / 2 for o in tothers]
    tu, tv = im.frame_for(a)
    tsu = tr[tothers.index(int(np.argmax(np.abs(tu))))]
    tsv = tr[tothers.index(int(np.argmax(np.abs(tv))))]
    tmax = max(tsu, tsv)
    im.cylinder(tb, origin=torigin, axis=a, length=thi[axis] - tlo[axis], radius=tmax, segments=16, radial_scale=(tsu / tmax, tsv / tmax))
    ext.add(parent, "DarkThroat", tb)
    del taxis


def fill_lens_and_baffle(ext: Exterior, sk: Skeleton, lens_path: str, design: dict[str, Any]) -> None:
    lo, hi = sk.get(lens_path)
    parent = lens_path.rsplit("/", 1)[0]
    blo, bhi = sk.get(parent + "/BlackBaffle")
    extents = hi - lo
    axis = int(np.argmin(extents))
    centre = (lo + hi) / 2
    bcentre = (blo + bhi) / 2
    sign = 1.0 if bcentre[axis] >= centre[axis] - 1e-9 and (bhi[axis] - centre[axis]) > (centre[axis] - blo[axis]) else -1.0
    a = np.eye(3)[axis] * sign
    others = [i for i in range(3) if i != axis]
    u, v = im.frame_for(a)

    def scales(lo_, hi_):
        rr = [(hi_[o] - lo_[o]) / 2 for o in others]
        rmax = max(rr)
        su = rr[others.index(int(np.argmax(np.abs(u))))] / rmax
        sv = rr[others.index(int(np.argmax(np.abs(v))))] / rmax
        return rmax, (su, sv)

    r_lens, s_lens = scales(lo, hi)
    origin = centre.copy()
    origin[axis] = lo[axis] if sign > 0 else hi[axis]
    lens = im.MeshBuilder("LensGlass")
    depth = extents[axis]
    im.revolve(lens, [(0.0, 0.0), (0.0, r_lens * 0.985), (depth * 0.4, r_lens), (depth, r_lens * 0.985), (depth, 0.0)], origin=origin, axis=a, segments=48, radial_scale=s_lens)
    ext.add(parent, "Lens", lens)
    r_baf, s_baf = scales(blo, bhi)
    borigin = bcentre.copy()
    borigin[axis] = blo[axis] if sign > 0 else bhi[axis]
    blength = bhi[axis] - blo[axis]
    baffle = im.MeshBuilder("OpticalBlack")
    rings = int(value(design, "bus", "camera_lens_rings"))
    profile = [(0.0, r_baf * 0.86), (0.0, r_baf), (blength * 0.35, r_baf), (blength * 0.5, r_baf * 0.94), (blength * 0.85, r_baf * 0.94), (blength, r_baf * 0.88), (blength, r_baf * 0.72)]
    im.revolve(baffle, profile, origin=borigin, axis=a, segments=48, radial_scale=s_baf)
    interior = [(blength, r_baf * 0.72)]
    for k in range(rings):
        t = blength * (1 - (k + 1) / (rings + 1))
        interior.append((t, r_baf * (0.72 - 0.04 * k)))
        interior.append((t, r_baf * (0.66 - 0.04 * k)))
    interior.append((0.0, r_baf * 0.62))
    interior.append((0.0, r_lens * 0.2))
    im.revolve(baffle, interior, origin=borigin, axis=a, segments=48, radial_scale=s_baf, flip=True)
    ext.add(parent, "BlackBaffle", baffle)


def fill_structure(ext: Exterior, sk: Skeleton, path: str, design: dict[str, Any], bevel: float) -> None:
    lo, hi = sk.get(path)
    b = im.MeshBuilder("DarkAnodised")
    im.box(b, lo, hi, bevel=bevel)
    ext.add(path, "Shell", b)


# ---------------------------------------------------------------------------------------------------------------------
# panel systems


def face_axis(face: str) -> tuple[int, float]:
    return {"X": 0, "Y": 1, "Z": 2}[face[1]], (1.0 if face[0] == "+" else -1.0)


def paneled_face(ext: Exterior, parent: str, name: str, lo, hi, *, face: str, rows: int, cols: int, thickness: float, seam: float, bevel: float, material: str, fasteners: im.MeshBuilder | None, design: dict[str, Any], hole: Bounds | None = None) -> list[Bounds]:
    """Grid of proud bevelled panels on one face of a box; returns each panel's outer-face bounds for stripes and fittings."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    axis, sign = face_axis(face)
    others = [i for i in range(3) if i != axis]
    a_len = hi[others[0]] - lo[others[0]]
    b_len = hi[others[1]] - lo[others[1]]
    panels = im.MeshBuilder(material)
    result = []
    head_r = float(value(design, "panels", "fastener_head_radius_m"))
    head_h = float(value(design, "panels", "fastener_head_height_m"))
    inset = float(value(design, "panels", "fastener_edge_inset_m"))
    pitch = float(value(design, "panels", "fastener_pitch_m"))
    normal = np.eye(3)[axis] * sign
    for i in range(cols):
        for j in range(rows):
            plo = lo.copy()
            phi = hi.copy()
            plo[others[0]] = lo[others[0]] + i * a_len / cols + (seam / 2 if i > 0 else 0.0)
            phi[others[0]] = lo[others[0]] + (i + 1) * a_len / cols - (seam / 2 if i < cols - 1 else 0.0)
            plo[others[1]] = lo[others[1]] + j * b_len / rows + (seam / 2 if j > 0 else 0.0)
            phi[others[1]] = lo[others[1]] + (j + 1) * b_len / rows - (seam / 2 if j < rows - 1 else 0.0)
            if sign > 0:
                plo[axis] = hi[axis] - thickness * 0.25
                phi[axis] = hi[axis] + thickness
            else:
                phi[axis] = lo[axis] + thickness * 0.25
                plo[axis] = lo[axis] - thickness
            if hole is not None and np.all(phi > hole[0]) and np.all(plo < hole[1]):
                # panel intersects the cut-out: shrink along the b axis so the plate sits in the gap
                if plo[others[1]] < hole[0][others[1]] < phi[others[1]]:
                    phi[others[1]] = hole[0][others[1]] - seam
                elif plo[others[1]] < hole[1][others[1]] < phi[others[1]]:
                    plo[others[1]] = hole[1][others[1]] + seam
                elif plo[others[1]] >= hole[0][others[1]] and phi[others[1]] <= hole[1][others[1]]:
                    continue
            im.box(panels, plo, phi, bevel=bevel)
            result.append((plo.copy(), phi.copy()))
            if fasteners is not None:
                face_value = phi[axis] if sign > 0 else plo[axis]
                a0, a1 = plo[others[0]] + inset, phi[others[0]] - inset
                b0, b1 = plo[others[1]] + inset, phi[others[1]] - inset
                na = max(1, int(round((a1 - a0) / pitch)))
                nb = max(1, int(round((b1 - b0) / pitch)))
                spots = set()
                for k in range(na + 1):
                    spots.add((round(a0 + (a1 - a0) * k / na, 6), round(b0, 6)))
                    spots.add((round(a0 + (a1 - a0) * k / na, 6), round(b1, 6)))
                for k in range(nb + 1):
                    spots.add((round(a0, 6), round(b0 + (b1 - b0) * k / nb, 6)))
                    spots.add((round(a1, 6), round(b0 + (b1 - b0) * k / nb, 6)))
                for sa, sb in sorted(spots):
                    c = np.zeros(3)
                    c[axis] = face_value
                    c[others[0]] = sa
                    c[others[1]] = sb
                    im.disc(fasteners, centre=c + normal * 0.0002, normal=normal, radius=head_r * 1.5, segments=12)
                    im.hex_prism(fasteners, centre=c, normal=normal, radius=head_r, height=head_h)
    ext.add(parent, name, panels)
    return result


def stripe_on_panels(ext: Exterior, parent: str, name: str, panels: list[Bounds], *, face: str, a_axis: int, centre_a: float, half_width: float, z_range: tuple[float, float], gap: tuple[float, float] | None, thickness: float) -> None:
    axis, sign = face_axis(face)
    stripe = im.MeshBuilder("Crimson")
    for plo, phi in panels:
        z0, z1 = max(plo[2], z_range[0]), min(phi[2], z_range[1])
        if z1 <= z0:
            continue
        segments = [(z0, z1)]
        if gap is not None and gap[0] < z1 and gap[1] > z0:
            segments = [(z0, min(z1, gap[0])), (max(z0, gap[1]), z1)]
        for s0, s1 in segments:
            if s1 - s0 <= 0.004:
                continue
            slo, shi = plo.copy(), phi.copy()
            slo[a_axis], shi[a_axis] = centre_a - half_width, centre_a + half_width
            slo[2], shi[2] = s0 + 0.002, s1 - 0.002
            if sign > 0:
                slo[axis] = phi[axis] - thickness * 0.5
                shi[axis] = phi[axis] + thickness
            else:
                shi[axis] = plo[axis] + thickness * 0.5
                slo[axis] = plo[axis] - thickness
            im.box(stripe, slo, shi, bevel=thickness * 0.4)
    ext.add(parent, name, stripe)


def perforated_plate(ext: Exterior, parent: str, name: str, lo, hi, *, face: str, design: dict[str, Any], key: str, frame: float) -> int:
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    plate = im.MeshBuilder("RadiatorPlate")
    im.box(plate, lo, hi, bevel=min(0.004, frame / 2))
    holes = im.MeshBuilder("RadiatorHoleBlack")
    pitch = float(value(design, key, "hole_pitch_m" if key == "arm_radiator" else "rear_plate_hole_pitch_m"))
    radius = float(value(design, key, "hole_radius_m" if key == "arm_radiator" else "rear_plate_hole_radius_m"))
    depth = float(value(design, "arm_radiator", "hole_depth_m"))
    count = im.perforation_lattice(holes, lo, hi, face=face, pitch=pitch, hole_radius=radius, depth=depth, margin=frame)
    # fasteners at the four frame corners
    axis, sign = face_axis(face)
    others = [i for i in range(3) if i != axis]
    heads = im.MeshBuilder("Titanium")
    normal = np.eye(3)[axis] * sign
    for sa in (lo[others[0]] + frame / 2, hi[others[0]] - frame / 2):
        for sb in (lo[others[1]] + frame / 2, hi[others[1]] - frame / 2):
            c = np.zeros(3)
            c[axis] = hi[axis] if sign > 0 else lo[axis]
            c[others[0]], c[others[1]] = sa, sb
            im.hex_prism(heads, centre=c, normal=normal, radius=float(value(design, "panels", "fastener_head_radius_m")), height=float(value(design, "panels", "fastener_head_height_m")))
    ext.add(parent, name, plate)
    ext.add(parent, name + "Holes", holes)
    ext.add(parent, name + "Bolts", heads)
    return count


def camera_box(ext: Exterior, sk: Skeleton, parent: str, design: dict[str, Any], *, housing_material: str = "DarkAnodised") -> None:
    """Mount plate and bevelled housing around a skeleton lens/baffle pair."""
    llo, lhi = sk.get(parent + "/Lens")
    blo, bhi = sk.get(parent + "/BlackBaffle")
    axis = int(np.argmin(lhi - llo))
    sign = 1.0 if (bhi[axis] + blo[axis]) / 2 > (lhi[axis] + llo[axis]) / 2 else -1.0
    others = [i for i in range(3) if i != axis]
    r = max((bhi[o] - blo[o]) / 2 for o in others)
    centre = (blo + bhi) / 2
    depth = (bhi[axis] - blo[axis])
    # housing: from behind the baffle back toward the body by about a baffle length
    hlo, hhi = centre.copy(), centre.copy()
    for o in others:
        hlo[o] = centre[o] - r * 1.08
        hhi[o] = centre[o] + r * 1.08
    if sign > 0:
        hhi[axis] = blo[axis] + 0.002
        hlo[axis] = blo[axis] - depth * 1.4
    else:
        hlo[axis] = bhi[axis] - 0.002
        hhi[axis] = bhi[axis] + depth * 1.4
    housing = im.MeshBuilder(housing_material)
    im.box(housing, hlo, hhi, bevel=float(value(design, "bus", "camera_box_bevel_m")))
    mount = im.MeshBuilder("BrushedAluminium")
    mlo, mhi = hlo.copy(), hhi.copy()
    for o in others:
        mlo[o] -= r * 0.22
        mhi[o] += r * 0.22
    if sign > 0:
        mhi[axis] = hlo[axis] + 0.004
        mlo[axis] = hlo[axis] - 0.006
    else:
        mlo[axis] = hhi[axis] - 0.004
        mhi[axis] = hhi[axis] + 0.006
    im.box(mount, mlo, mhi, bevel=0.003)
    screws = im.MeshBuilder("Titanium")
    normal = np.eye(3)[axis] * sign
    for sa in (mlo[others[0]] + r * 0.15, mhi[others[0]] - r * 0.15):
        for sb in (mlo[others[1]] + r * 0.15, mhi[others[1]] - r * 0.15):
            c = np.zeros(3)
            c[axis] = mhi[axis] if sign > 0 else mlo[axis]
            c[others[0]], c[others[1]] = sa, sb
            im.hex_prism(screws, centre=c, normal=normal, radius=0.003, height=0.0018)
    ext.add(parent, "Housing", housing)
    ext.add(parent, "Mount", mount)
    ext.add(parent, "Screws", screws)
    fill_lens_and_baffle(ext, sk, parent + "/Lens", design)


def brackets_along(ext: Exterior, parent: str, name: str, start: np.ndarray, end: np.ndarray, *, size, pitch: float, material: str = "GoldAnodised") -> None:
    b = im.MeshBuilder(material)
    length = float(np.linalg.norm(end - start))
    n = max(1, int(length // pitch))
    half = np.asarray(size, dtype=float) / 2
    for k in range(n + 1):
        c = start + (end - start) * (k / n)
        im.box(b, c - half, c + half, bevel=min(half) * 0.35)
    ext.add(parent, name, b)




# outboard equipment covers stand this far proud of the arm face, and their recessed inner panels this much further
COVER_PROUD_M = 0.013
COVER_PANEL_PROUD_M = 0.003


def equipment_reach() -> float:
    """How far the equipment covers and their inner panels reach off the face they sit on."""
    return COVER_PROUD_M + COVER_PANEL_PROUD_M


def bay_bands(lo: float, hi: float, bays: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Along-face extents of the equipment bays and of the gaps between neighbouring bays, in the arithmetic the covers are built with."""
    span = hi - lo - 0.065
    bay_len = span / bays - 0.02
    bands = []
    for k in range(bays):
        a0 = lo + 0.0325 + k * (span / bays) + 0.01
        bands.append((a0, a0 + bay_len))
    gaps = [(bands[k][1], bands[k + 1][0]) for k in range(bays - 1)]
    return bands, gaps


def equipment_face(ext: Exterior, parent: str, name: str, lo, hi, *, face: str, design: dict[str, Any], bays: int, plate_rows: tuple[int, ...] = (), latch_reach: float | None = None) -> None:
    """Dark inset equipment covers with gold latches and brackets on one face, with perforated plates in the named bays; a latch reach seats the latches so they stand no prouder than that off the face."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    axis, sign = face_axis(face)
    others = [i for i in range(3) if i != axis]
    long_axis = max(others, key=lambda o: hi[o] - lo[o])
    short_axis = [o for o in others if o != long_axis][0]
    inset = float(value(design, "arm_side_bays", "inset_m"))
    latch = value(design, "arm_side_bays", "latch_size_m")
    covers = im.MeshBuilder("DarkAnodised")
    latches = im.MeshBuilder("GoldAnodised")
    brackets = im.MeshBuilder("GoldAnodised")
    face_value = hi[axis] if sign > 0 else lo[axis]
    normal = np.eye(3)[axis] * sign
    bands, _ = bay_bands(lo[long_axis], hi[long_axis], bays)
    for k, (a0, a1) in enumerate(bands):
        clo, chi = lo.copy(), hi.copy()
        clo[long_axis], chi[long_axis] = a0, a1
        clo[short_axis], chi[short_axis] = lo[short_axis] + inset, hi[short_axis] - inset
        clo[axis], chi[axis] = (face_value - 0.002, face_value + COVER_PROUD_M) if sign > 0 else (face_value - COVER_PROUD_M, face_value + 0.002)
        if k in plate_rows:
            perforated_plate(ext, parent, f"{name}Plate{k}", clo, chi, face=face, design=design, key="arm_radiator", frame=0.012)
            continue
        im.box(covers, clo, chi, bevel=0.004)
        # recessed inner panel to read as an inset bay
        ilo, ihi = clo.copy(), chi.copy()
        ilo[long_axis] += 0.02
        ihi[long_axis] -= 0.02
        ilo[short_axis] += 0.02
        ihi[short_axis] -= 0.02
        ilo[axis], ihi[axis] = (chi[axis] - 0.001, chi[axis] + COVER_PANEL_PROUD_M) if sign > 0 else (clo[axis] - COVER_PANEL_PROUD_M, clo[axis] + 0.001)
        im.box(covers, ilo, ihi, bevel=0.002)
        for s in (-1.0, 1.0):
            c = np.zeros(3)
            c[axis] = face_value + sign * (0.017 if latch_reach is None else latch_reach - latch[0] / 2)
            c[long_axis] = a1 - 0.03
            c[short_axis] = (hi[short_axis] - inset - latch[1] / 2) if s > 0 else (lo[short_axis] + inset + latch[1] / 2)
            half = np.asarray(latch) / 2
            im.box(latches, c - half, c + half, bevel=0.003)
    bsize = value(design, "panels", "bracket_size_m")
    pitch = float(value(design, "panels", "bracket_pitch_m"))
    for s in (-1.0, 1.0):
        start, end = np.zeros(3), np.zeros(3)
        for v in (start, end):
            v[axis] = face_value + sign * (bsize[1] / 2 + 0.001)
            v[short_axis] = (hi[short_axis] - 0.012) if s > 0 else (lo[short_axis] + 0.012)
        start[long_axis], end[long_axis] = lo[long_axis] + 0.05, hi[long_axis] - 0.05
        n = max(1, int(np.linalg.norm(end - start) // pitch))
        half = np.asarray(bsize, dtype=float) / 2
        for k in range(n + 1):
            c = start + (end - start) * (k / n)
            im.box(brackets, c - half, c + half, bevel=min(half) * 0.35)
    del normal
    ext.add(parent, f"{name}Covers", covers)
    ext.add(parent, f"{name}Latches", latches)
    ext.add(parent, f"{name}Brackets", brackets)


# ---------------------------------------------------------------------------------------------------------------------
# arm


def build_arm(ext: Exterior, sk: Skeleton, design: dict[str, Any], side: str) -> dict[str, int]:
    pivot = f"{side}ArmPivot"
    arm = f"{pivot}/Arm"
    lo, hi = sk.get(f"{arm}/Structure")
    out_sign = -1.0 if side == "Left" else 1.0
    bevel = float(value(design, "panels", "bevel_m"))
    seam = float(value(design, "panels", "seam_width_m"))
    depth = float(value(design, "panels", "seam_depth_m"))
    fill_structure(ext, sk, f"{arm}/Structure", design, bevel)
    counts: dict[str, int] = {}
    rows = int(value(design, "panels", "arm_panel_rows"))
    width = hi[0] - lo[0]
    face_centre_x = (lo[0] + hi[0]) / 2 - out_sign * float(value(design, "stripe", "centre_offset_fraction")) * width
    half_stripe = float(value(design, "stripe", "width_fraction_of_face")) * width / 2
    rad_z = value(design, "arm_radiator", "z_extent_m")
    rad_w = float(value(design, "arm_radiator", "width_fraction_of_face")) * width
    rad_t = float(value(design, "arm_radiator", "plate_thickness_m"))
    fasteners = im.MeshBuilder("Titanium")
    for face in ("-Y", "+Y"):
        axis, sign = face_axis(face)
        rlo, rhi = lo.copy(), hi.copy()
        rlo[0], rhi[0] = (lo[0] + hi[0]) / 2 - rad_w / 2, (lo[0] + hi[0]) / 2 + rad_w / 2
        rlo[2], rhi[2] = rad_z[0], rad_z[1]
        if sign > 0:
            rlo[1], rhi[1] = hi[1] - 0.002, hi[1] + rad_t + depth
        else:
            rhi[1], rlo[1] = lo[1] + 0.002, lo[1] - rad_t - depth
        panels = paneled_face(ext, f"{arm}/Cladding", f"Panels{face[1]}{'Plus' if sign > 0 else 'Minus'}", lo, hi, face=face, rows=rows, cols=1, thickness=depth, seam=seam, bevel=bevel * 0.5, material="WhitePaint", fasteners=fasteners, design=design, hole=(rlo, rhi))
        if face in value(design, "stripe", "faces"):
            z0, z1 = value(design, "stripe", "z_extent_m")
            stripe_on_panels(ext, f"{arm}/Cladding", f"Stripe{face[1]}{'Plus' if sign > 0 else 'Minus'}", panels, face=face, a_axis=0, centre_a=face_centre_x, half_width=half_stripe, z_range=(z0, z1), gap=(rad_z[0] - 0.02, rad_z[1] + 0.02), thickness=0.0008)
        if face in value(design, "arm_radiator", "faces"):
            counts[f"radiator_holes_{face}"] = perforated_plate(ext, f"{arm}/Radiators", f"Plate{face[1]}{'Plus' if sign > 0 else 'Minus'}", rlo, rhi, face=face, design=design, key="arm_radiator", frame=0.012)
    # outboard face: dark equipment bays with inset covers, a perforated plate and gold brackets, as the oblique reference shows beside the array
    out_face = "-X" if out_sign < 0 else "+X"
    out_x = lo[0] if out_sign < 0 else hi[0]
    # the hinged wing swings across this face, so its latches sit within the cover reach the hinge line clears
    equipment_face(ext, f"{arm}/Equipment", "Outboard", lo, hi, face=out_face, design=design, bays=int(design["arm_side_bays"]["count"]), plate_rows=(rows // 2,), latch_reach=equipment_reach())
    # vertical edge rails on the ±Y faces: a recessed groove and a raised rail along each vertical edge
    rails = im.MeshBuilder("DarkAnodised")
    for face_sign in (-1.0, 1.0):
        y_face = hi[1] + depth if face_sign > 0 else lo[1] - depth
        for x_edge in (lo[0] + 0.004, hi[0] - 0.004):
            rlo = np.array([x_edge - 0.003, min(y_face, y_face + face_sign * 0.0015), lo[2] + 0.02])
            rhi = np.array([x_edge + 0.003, max(y_face, y_face + face_sign * 0.0015), hi[2] - 0.02])
            im.box(rails, rlo, rhi, bevel=0.0008)
    ext.add(f"{arm}/Cladding", "EdgeRails", rails)
    ext.add(f"{arm}/Cladding", "Fasteners", fasteners)
    del out_x
    # gold edge brackets along the four vertical edges of the ±Y faces
    bsize = value(design, "panels", "bracket_size_m")
    bpitch = float(value(design, "panels", "bracket_pitch_m"))
    for face_sign in (-1.0, 1.0):
        for edge_index, x_edge in enumerate((lo[0] + 0.012, hi[0] - 0.012)):
            y = hi[1] + depth + bsize[1] / 2 if face_sign > 0 else lo[1] - depth - bsize[1] / 2
            start = np.array([x_edge, y, lo[2] + 0.05])
            end = np.array([x_edge, y, hi[2] - 0.05])
            brackets_along(ext, f"{arm}/Cladding", f"Brackets{'P' if face_sign > 0 else 'M'}{edge_index}", start, end, size=bsize, pitch=bpitch)
    # equipment bays on the inboard face
    in_x = hi[0] if out_sign < 0 else lo[0]
    bays = int(design["arm_side_bays"]["count"])
    inset = float(value(design, "arm_side_bays", "inset_m"))
    latch = value(design, "arm_side_bays", "latch_size_m")
    covers = im.MeshBuilder("DarkAnodised")
    latches = im.MeshBuilder("GoldAnodised")
    span = (hi[2] - lo[2]) - 0.065
    bay_len = span / bays - 0.02
    for k in range(bays):
        z0 = lo[2] + 0.0325 + k * (span / bays) + 0.01
        z1 = z0 + bay_len
        clo = np.array([min(in_x, in_x - out_sign * -0.013) if out_sign < 0 else in_x - 0.013, lo[1] + inset, z0])
        chi = np.array([in_x + 0.013 if out_sign < 0 else in_x, hi[1] - inset, z1])
        if out_sign < 0:
            clo[0], chi[0] = in_x - 0.002, in_x + 0.013
        else:
            clo[0], chi[0] = in_x - 0.013, in_x + 0.002
        im.box(covers, clo, chi, bevel=0.004)
        for ys in (-1.0, 1.0):
            yc = (hi[1] - inset - latch[1] / 2) if ys > 0 else (lo[1] + inset + latch[1] / 2)
            c = np.array([chi[0] + 0.004 if out_sign < 0 else clo[0] - 0.004, yc, z1 - 0.03])
            half = np.asarray(latch) / 2
            im.box(latches, c - half, c + half, bevel=0.003)
    ext.add(f"{arm}/Equipment", "SideCovers", covers)
    ext.add(f"{arm}/Equipment", "Latches", latches)
    # joint mount lugs and pins
    lugs = im.MeshBuilder("GoldAnodised")
    pins = im.MeshBuilder("Titanium")
    for zs in (-1.0, 1.0):
        zc = zs * 0.177
        llo = np.array([min(in_x, in_x + out_sign * -0.105), -0.026, zc - 0.0175])
        lhi = np.array([max(in_x, in_x + out_sign * -0.105), 0.026, zc + 0.0175])
        im.box(lugs, llo, lhi, bevel=0.005)
        im.cylinder(pins, origin=np.array([in_x + out_sign * -0.056, -0.04, zc]), axis=[0, 1, 0], length=0.08, radius=0.014, segments=24)
    ext.add(f"{arm}/JointMount", "Lugs", lugs)
    ext.add(f"{arm}/JointMount", "Pins", pins)
    # solar wing
    counts["solar_cells"] = build_solar_wing(ext, sk, design, side, lo, hi, out_sign)
    # thruster clusters
    for cluster in ("Top", "Bottom"):
        build_cluster(ext, sk, design, f"{arm}/Thrusters/{cluster}", lo, hi)
    # harness runs along the inboard edge of the +Y face
    tube_r = float(value(design, "harness", "tube_radius_m"))
    runs = int(value(design, "harness", "arm_runs"))
    harness = im.MeshBuilder("HarnessGold")
    clips = im.MeshBuilder("DarkAnodised")
    for k in range(runs):
        x = in_x + out_sign * -(0.012 + k * 0.014)
        y = hi[1] + depth + tube_r + 0.001
        pts = [np.array([x, y, lo[2] + 0.16]), np.array([x, y, hi[2] - 0.16])]
        im.polyline_tube(harness, pts, radius=tube_r, segments=int(value(design, "harness", "tube_segments")))
        pitch = float(value(design, "harness", "clip_pitch_m"))
        n = int((pts[1][2] - pts[0][2]) // pitch)
        for j in range(n + 1):
            z = pts[0][2] + j * pitch
            c = np.array([x, y - tube_r * 0.4, z])
            im.box(clips, c - np.array([tube_r * 1.6, tube_r * 1.1, 0.006]), c + np.array([tube_r * 1.6, tube_r * 1.1, 0.006]), bevel=0.001)
    ext.add(f"{arm}/Harness", "Conduits", harness)
    ext.add(f"{arm}/Harness", "Clips", clips)
    build_rotary_joint(ext, sk, design, side, lo, hi, out_sign)
    return counts


# the source wing sandwich: its thickness band and half length
WING_SANDWICH_Y = (0.049, 0.071)
WING_SOURCE_HALF_LENGTH_M = 0.794
# the gold cross rails stand this proud of the wing faces, and the busbars this proud of the cells
WING_RAIL_PROUD_M = 0.0025
WING_BUSBAR_PROUD_M = 0.0003
# radial gap between a hinge leaf and the barrel it hangs on, and between knuckles along the barrel
HINGE_KNUCKLE_GAP_M = 0.001


def wing_hinge_line(design: dict[str, Any], sk: Skeleton, side: str) -> dict[str, Any]:
    """Body-frame hinge of one wing: a vertical axis at the sandwich mid-thickness, off the outboard equipment covers by the wing's half thickness (rails and busbars included) and the declared clearance, so the closed wing folds flat over them; the wing ends stop short of the outboard-reaching thruster bells."""
    alo, ahi = sk.get(f"{side}ArmPivot/Arm/Structure")
    out_sign = -1.0 if side == "Left" else 1.0
    arm_face = alo[0] if out_sign < 0 else ahi[0]
    barrel = (WING_SANDWICH_Y[1] - WING_SANDWICH_Y[0]) / 2
    leaf_half = barrel + max(WING_RAIL_PROUD_M, float(value(design, "solar_wing", "cell_relief_m")) + WING_BUSBAR_PROUD_M)
    clearance = float(value(design, "solar_wing", "hinge_clearance_m"))
    axis_x = arm_face + out_sign * (equipment_reach() + clearance + leaf_half)
    # any bell of this arm that reaches outboard of the barrel's inner face bounds the wing's length
    inner_face = axis_x - out_sign * barrel
    limits = []
    for bell in sk.matching("/Bell"):
        if not bell.startswith(f"{side}ArmPivot/Arm/"):
            continue
        blo, bhi = sk.get(bell)
        reaches = blo[0] < inner_face if out_sign < 0 else bhi[0] > inner_face
        if reaches:
            limits.append(blo[2] if blo[2] > 0 else -bhi[2])
    half_length = WING_SOURCE_HALF_LENGTH_M
    if limits:
        half_length = min(half_length, min(limits) - float(value(design, "solar_wing", "end_clearance_m")))
    bays = int(design["arm_side_bays"]["count"])
    _, gaps = bay_bands(alo[2], ahi[2], bays)
    width = float(value(design, "solar_wing", "bracket_width_m"))
    for g0, g1 in gaps:
        if g1 - g0 <= width + 2 * HINGE_KNUCKLE_GAP_M:
            raise ValueError(f"hinge bracket {width} m does not fit the {g1 - g0:.4f} m gap between equipment bays")
    return {
        "out_sign": out_sign,
        "arm_face_x": float(arm_face),
        "axis_body_m": [float(axis_x), float(sum(WING_SANDWICH_Y) / 2), 0.0],
        "barrel_radius_m": float(barrel),
        "half_length_m": float(half_length),
        "bracket_bands_m": [[float((g0 + g1) / 2 - width / 2), float((g0 + g1) / 2 + width / 2)] for g0, g1 in gaps],
    }


def knuckle_segments(half_length: float, bands: list[list[float]]) -> list[tuple[float, float]]:
    """Barrel segments the wing carries: the full hinge length less each bracket knuckle and its gaps."""
    segments = []
    start = -half_length
    for b0, b1 in sorted(bands):
        if b0 - HINGE_KNUCKLE_GAP_M > start:
            segments.append((start, b0 - HINGE_KNUCKLE_GAP_M))
        start = b1 + HINGE_KNUCKLE_GAP_M
    if half_length > start:
        segments.append((start, half_length))
    return segments


def build_solar_wing(ext: Exterior, sk: Skeleton, design: dict[str, Any], side: str, alo, ahi, out_sign: float) -> int:
    root_lo, root_hi = sk.root_bounds
    wing = f"{side}ArmPivot/Arm/SolarWing"
    mount = f"{side}ArmPivot/Arm/SolarWingMount"
    line = wing_hinge_line(design, sk, side)
    axis_x, axis_y, _ = line["axis_body_m"]
    barrel = line["barrel_radius_m"]
    leaf_start = barrel + HINGE_KNUCKLE_GAP_M
    outer_x = root_lo[0] if out_sign < 0 else root_hi[0]
    frame_w = float(value(design, "solar_wing", "frame_width_m"))
    # the wing leaf starts just outside its barrel and runs to the exact outer bound; the sandwich keeps the source thickness band
    y0, y1 = WING_SANDWICH_Y
    z1 = line["half_length_m"]
    z0 = -z1
    inner_x = axis_x + out_sign * leaf_start
    wlo = np.array([min(outer_x, inner_x), y0, z0])
    whi = np.array([max(outer_x, inner_x), y1, z1])
    frame = im.MeshBuilder("GoldAnodised")
    im.box(frame, wlo, whi, bevel=0.003)
    ext.add(wing, "Frame", frame)
    # barrel knuckles on the axis between the bracket knuckles, each tied to the leaf by a web
    knuckles = im.MeshBuilder("Titanium")
    webs = im.MeshBuilder("GoldAnodised")
    for k0, k1 in knuckle_segments(z1, line["bracket_bands_m"]):
        im.cylinder(knuckles, origin=np.array([axis_x, axis_y, k0]), axis=[0, 0, 1], length=k1 - k0, radius=barrel, segments=24)
        wx = sorted((axis_x, inner_x + out_sign * 0.002))
        im.box(webs, [wx[0], axis_y - barrel * 0.55, k0 + 0.002], [wx[1], axis_y + barrel * 0.55, k1 - 0.002], bevel=0.001)
    ext.add(wing, "Knuckles", knuckles)
    ext.add(wing, "Webs", webs)
    pin = im.MeshBuilder("Titanium")
    im.cylinder(pin, origin=np.array([axis_x, axis_y, z0 - 0.004]), axis=[0, 0, 1], length=z1 - z0 + 0.008, radius=barrel * 0.32, segments=16)
    ext.add(wing, "HingePin", pin)
    # fixed hinge brackets in the gaps between the outboard equipment bays: a leaf from the arm face to the barrel and one knuckle each
    brackets = im.MeshBuilder("GoldAnodised")
    bracket_knuckles = im.MeshBuilder("Titanium")
    arm_face = line["arm_face_x"]
    root_x = axis_x - out_sign * leaf_start
    for b0, b1 in line["bracket_bands_m"]:
        bx = sorted((arm_face - out_sign * 0.002, root_x))
        im.box(brackets, [bx[0], y0, b0], [bx[1], y1, b1], bevel=0.002)
        wx = sorted((axis_x, root_x - out_sign * 0.002))
        im.box(brackets, [wx[0], axis_y - barrel * 0.55, b0 + 0.001], [wx[1], axis_y + barrel * 0.55, b1 - 0.001], bevel=0.001)
        im.cylinder(bracket_knuckles, origin=np.array([axis_x, axis_y, b0]), axis=[0, 0, 1], length=b1 - b0, radius=barrel, segments=24)
    ext.add(mount, "Brackets", brackets)
    ext.add(mount, "Knuckles", bracket_knuckles)
    substrate = im.MeshBuilder("DarkAnodised")
    slo, shi = wlo + np.array([frame_w, -0.0006, frame_w]), whi - np.array([frame_w, -0.0006, frame_w])
    im.box(substrate, slo, shi, bevel=0.0)
    ext.add(wing, "Substrate", substrate)
    cols = int(value(design, "solar_wing", "cell_columns"))
    rows = int(value(design, "solar_wing", "cell_rows"))
    gap = float(value(design, "solar_wing", "cell_gap_m"))
    relief = float(value(design, "solar_wing", "cell_relief_m"))
    bus_w = float(value(design, "solar_wing", "busbar_width_m"))
    cells = im.MeshBuilder("SolarCell")
    busbars = im.MeshBuilder("SolarBusbar")
    count = 0
    cw = (shi[0] - slo[0] - gap * (cols + 1)) / cols
    ch = (shi[2] - slo[2] - gap * (rows + 1)) / rows
    for face_sign in (-1.0, 1.0):
        yf = shi[1] if face_sign > 0 else slo[1]
        for i in range(cols):
            for j in range(rows):
                x0 = slo[0] + gap + i * (cw + gap)
                zc0 = slo[2] + gap + j * (ch + gap)
                clo = np.array([x0, min(yf, yf + face_sign * relief), zc0])
                chi = np.array([x0 + cw, max(yf, yf + face_sign * relief), zc0 + ch])
                im.box(cells, clo, chi, bevel=relief * 0.6, faces=("+X", "-X", "+Z", "-Z", "+Y" if face_sign > 0 else "-Y"))
                count += 1
                # busbar strips across each cell
                for frac in (0.33, 0.66):
                    bx = x0 + cw * frac
                    blo = np.array([bx - bus_w / 2, min(yf + face_sign * relief, yf + face_sign * (relief + WING_BUSBAR_PROUD_M)), zc0 + 0.002])
                    bhi = np.array([bx + bus_w / 2, max(yf + face_sign * relief, yf + face_sign * (relief + WING_BUSBAR_PROUD_M)), zc0 + ch - 0.002])
                    im.box(busbars, blo, bhi, faces=("+Y" if face_sign > 0 else "-Y", "+X", "-X"))
    ext.add(wing, "Cells", cells)
    ext.add(wing, "Busbars", busbars)
    # gold cross rails across both faces at the bracket heights, the frame lines the reference wing shows
    rails = im.MeshBuilder("GoldAnodised")
    rail_t = frame_w * 0.6
    for b0, b1 in line["bracket_bands_m"]:
        zc = (b0 + b1) / 2
        for face_sign in (-1.0, 1.0):
            yf = whi[1] if face_sign > 0 else wlo[1]
            im.box(rails, [wlo[0], min(yf, yf + face_sign * WING_RAIL_PROUD_M), zc - rail_t / 2], [whi[0], max(yf, yf + face_sign * WING_RAIL_PROUD_M), zc + rail_t / 2], bevel=0.0008)
    ext.add(wing, "CrossRails", rails)
    return count


def cluster_blocks(alo, ahi, top: bool) -> dict[str, Any]:
    """The arm-end manifold block spanning the arm width and its cover plate, whose outer face carries the lamp base."""
    mlo = np.array([alo[0] + 0.004, alo[1] + 0.03, ahi[2] - 0.1065 if top else alo[2] - 0.0085])
    mhi = np.array([ahi[0] - 0.004, ahi[1] - 0.03, ahi[2] + 0.0085 if top else alo[2] + 0.1065])
    cap_z = mhi[2] if top else mlo[2]
    plo = np.array([mlo[0] + 0.006, mlo[1] + 0.006, cap_z - 0.001 if top else cap_z - 0.004])
    phi = np.array([mhi[0] - 0.006, mhi[1] - 0.006, cap_z + 0.004 if top else cap_z + 0.001])
    return {"manifold": (mlo, mhi), "plate": (plo, phi), "cap_z": float(cap_z), "face_z": float(phi[2] if top else plo[2])}


def axial_exhaust_layout(design: dict[str, Any], alo, ahi, top: bool) -> dict[str, Any]:
    """The embedded axial thruster at one arm end: its tailpipe leaves the manifold through the outboard face under the lamp and turns into a nozzle canted off the arm axis by the plume half-angle, so the exclusion cone's inner edge runs parallel to the axis outboard of the lamp's swept radius."""
    ax = design["thruster_cluster"]["axial_exhaust"]
    blocks = cluster_blocks(alo, ahi, top)
    s = 1.0 if top else -1.0
    out = 1.0 if (alo[0] + ahi[0]) > 0 else -1.0
    x_axis = float((alo[0] + ahi[0]) / 2)
    cant = math.radians(float(ax["cant_deg"]))
    direction = np.array([out * math.sin(cant), 0.0, s * math.cos(cant)])
    # measured from the exit rim nearest the lamp, not the exit centre the engineering record takes as the cone apex
    reach = floodlight_pan_radius(design) + float(ax["exit_radius_m"]) + float(ax["plume_clearance_m"])
    exit_point = np.array([x_axis + out * reach, 0.0, blocks["face_z"] - s * float(ax["exit_below_face_m"])])
    elbow = exit_point - direction * float(ax["nozzle_length_m"])
    corner = elbow - direction * float(ax["bend_length_m"])
    mlo, mhi = blocks["manifold"]
    # the run starts inside the manifold, level with the bend, and crosses the outboard face through the grille
    entry = np.array([x_axis + out * float(ax["entry_inset_m"]), 0.0, corner[2]])
    face_x = float(ahi[0] if out > 0 else alo[0])
    if not (mlo[2] < corner[2] < mhi[2]):
        raise ValueError(f"axial tailpipe run at z {corner[2]:.4f} m leaves the manifold block {mlo[2]:.4f}..{mhi[2]:.4f} m")
    if out * (corner[0] - face_x) <= 0:
        raise ValueError(f"axial tailpipe bend at x {corner[0]:.4f} m is not outboard of the arm face at {face_x:.4f} m")
    return {"sign": s, "outboard": out, "direction": direction, "exit": exit_point, "elbow": elbow, "corner": corner, "entry": entry, "face_x": face_x, "cant_rad": cant}


def build_axial_exhaust(ext: Exterior, design: dict[str, Any], cluster: str, alo, ahi, top: bool) -> None:
    """Tailpipe, bend, canted nozzle with its dark throat, and the louvred exhaust grille where the pipe leaves the arm; the nozzle prim records its exit and exhaust direction for the engineering derivation."""
    ax = design["thruster_cluster"]["axial_exhaust"]
    lay = axial_exhaust_layout(design, alo, ahi, top)
    pipe_r, throat_r, exit_r = float(ax["pipe_radius_m"]), float(ax["throat_radius_m"]), float(ax["exit_radius_m"])
    length, lip = float(ax["nozzle_length_m"]), float(value(design, "thruster_cluster", "bell_lip_thickness_m"))
    pipe = im.MeshBuilder("Titanium")
    im.polyline_tube(pipe, [lay["entry"], lay["corner"], lay["elbow"]], radius=pipe_r, segments=24)
    ext.add(cluster, "AxialTailpipe", pipe)
    # converging section from the pipe to the throat, then the bell profile out to the exit rim
    converge = float(ax["converging_fraction"])
    profile = [(0.0, pipe_r), (converge * length, throat_r)]
    profile += [(converge * length + float(t) * (1.0 - converge) * length, max(throat_r, float(r) * exit_r)) for t, r in value(design, "thruster_cluster", "bell_profile")]
    profile += [(length, exit_r - lip)]
    nozzle = im.MeshBuilder("Titanium")
    im.revolve(nozzle, profile, origin=lay["elbow"], axis=lay["direction"], segments=int(value(design, "thruster_cluster", "bell_segments")))
    ext.add(cluster, "AxialPort", nozzle)
    ext.attributes[f"{cluster}/AxialPort"] = {"exitPositionBodyM": lay["exit"].tolist(), "exhaustDirectionBody": lay["direction"].tolist(), "plumeCantRad": lay["cant_rad"]}
    inner = im.MeshBuilder("OpticalBlack")
    im.revolve(inner, [(length, exit_r - lip), (converge * length, throat_r * 0.8), (converge * length, 0.0)], origin=lay["elbow"], axis=lay["direction"], segments=32, flip=True)
    ext.add(cluster, "AxialPortThroat", inner)
    # grille: a dark frame proud of the outboard face with louvres above and below a collar round the pipe
    g = ax["grille"]
    out, face_x, z = lay["outboard"], lay["face_x"], float(lay["corner"][2])
    half_w, half_h, proud, bar = float(g["half_width_m"]), float(g["half_height_m"]), float(g["proud_m"]), float(g["frame_bar_m"])
    xs = sorted((face_x, face_x + out * proud))
    frame = im.MeshBuilder("DarkAnodised")
    for ylo, yhi, zlo, zhi in ((-half_w, half_w, z + half_h - bar, z + half_h), (-half_w, half_w, z - half_h, z - half_h + bar), (-half_w, -half_w + bar, z - half_h, z + half_h), (half_w - bar, half_w, z - half_h, z + half_h)):
        im.box(frame, [xs[0], ylo, zlo], [xs[1], yhi, zhi])
    ext.add(cluster, "ExhaustGrille", frame)
    louvres = im.MeshBuilder("BrushedAluminium")
    count = int(g["louvres_each_side"])
    band = half_h - bar - pipe_r - float(g["collar_m"])
    for zs in (-1.0, 1.0):
        for k in range(count):
            zc = z + zs * (pipe_r + float(g["collar_m"]) + band * (k + 0.5) / count)
            im.box(louvres, [xs[0], -half_w + bar, zc - float(g["louvre_thickness_m"]) / 2], [xs[1], half_w - bar, zc + float(g["louvre_thickness_m"]) / 2])
    ext.add(cluster, "ExhaustLouvres", louvres)
    collar = im.MeshBuilder("BrushedAluminium")
    im.tube(collar, origin=np.array([face_x, 0.0, z]), axis=[out, 0.0, 0.0], length=proud, outer=pipe_r + float(g["collar_m"]), inner=pipe_r, segments=24)
    ext.add(cluster, "ExhaustCollar", collar)


def braking_port_direction(half_angle_rad: float, cant_rad: float, outboard: float, sign: float) -> np.ndarray:
    """The braking port's exhaust: tilted the braking cant off the camera axis (+Y), its outboard component the sine of the plume half-angle so the cone's inboard edge never turns inboard of the exit, the rest along the arm axis."""
    along = math.cos(half_angle_rad) ** 2 - math.cos(cant_rad) ** 2
    if along <= 0:
        raise ValueError(f"braking cant {math.degrees(cant_rad):.3f} deg is not past the plume half-angle {math.degrees(half_angle_rad):.3f} deg")
    return np.array([outboard * math.sin(half_angle_rad), math.cos(cant_rad), sign * math.sqrt(along)])


def braking_port_layout(design: dict[str, Any], braking: dict[str, Any], alo, ahi, top: bool, cant_rad: float) -> dict[str, Any]:
    """One braking port at an arm end, forward of the axial exhaust: a tailpipe out of the outboard face under the lamp and a nozzle whose exit rim stands outboard of the lamp's swept radius, exhausting at the braking cant off the camera axis."""
    br = braking["port"]
    blocks = cluster_blocks(alo, ahi, top)
    s = 1.0 if top else -1.0
    out = 1.0 if (alo[0] + ahi[0]) > 0 else -1.0
    x_axis = float((alo[0] + ahi[0]) / 2)
    half = math.radians(float(braking["plume_half_angle_deg"]))
    direction = braking_port_direction(half, cant_rad, out, s)
    reach = floodlight_pan_radius(design) + float(br["exit_radius_m"]) + float(br["plume_clearance_m"])
    exit_point = np.array([x_axis + out * reach, float(br["forward_offset_m"]), blocks["face_z"] - s * float(br["exit_below_face_m"])])
    elbow = exit_point - direction * float(br["nozzle_length_m"])
    corner = elbow - direction * float(br["bend_length_m"])
    mlo, mhi = blocks["manifold"]
    entry = np.array([x_axis + out * float(br["entry_inset_m"]), corner[1], corner[2]])
    face_x = float(ahi[0] if out > 0 else alo[0])
    if not (mlo[2] < corner[2] < mhi[2]):
        raise ValueError(f"braking tailpipe run at z {corner[2]:.4f} m leaves the manifold block {mlo[2]:.4f}..{mhi[2]:.4f} m")
    if not (mlo[1] < corner[1] < mhi[1]):
        raise ValueError(f"braking tailpipe run at y {corner[1]:.4f} m leaves the manifold block {mlo[1]:.4f}..{mhi[1]:.4f} m")
    if out * (corner[0] - face_x) <= 0:
        raise ValueError(f"braking tailpipe bend at x {corner[0]:.4f} m is not outboard of the arm face at {face_x:.4f} m")
    return {"sign": s, "outboard": out, "direction": direction, "exit": exit_point, "elbow": elbow, "corner": corner, "entry": entry, "face_x": face_x, "cant_rad": cant_rad, "half_angle_rad": half}


def build_braking_port(ext: Exterior, design: dict[str, Any], braking: dict[str, Any], cluster: str, alo, ahi, top: bool, cant_rad: float) -> dict[str, Any]:
    """Tailpipe, bend, canted braking nozzle with its dark throat and the louvred grille where the pipe leaves the arm; the nozzle prim records its exit and exhaust direction for the engineering derivation."""
    br = braking["port"]
    lay = braking_port_layout(design, braking, alo, ahi, top, cant_rad)
    pipe_r, throat_r, exit_r = float(br["pipe_radius_m"]), float(br["throat_radius_m"]), float(br["exit_radius_m"])
    length, lip = float(br["nozzle_length_m"]), float(value(design, "thruster_cluster", "bell_lip_thickness_m"))
    pipe = im.MeshBuilder("Titanium")
    im.polyline_tube(pipe, [lay["entry"], lay["corner"], lay["elbow"]], radius=pipe_r, segments=24)
    ext.add(cluster, "BrakeTailpipe", pipe)
    converge = float(br["converging_fraction"])
    profile = [(0.0, pipe_r), (converge * length, throat_r)]
    profile += [(converge * length + float(t) * (1.0 - converge) * length, max(throat_r, float(r) * exit_r)) for t, r in value(design, "thruster_cluster", "bell_profile")]
    profile += [(length, exit_r - lip)]
    nozzle = im.MeshBuilder("Titanium")
    im.revolve(nozzle, profile, origin=lay["elbow"], axis=lay["direction"], segments=int(value(design, "thruster_cluster", "bell_segments")))
    ext.add(cluster, "BrakePort", nozzle)
    ext.attributes[f"{cluster}/BrakePort"] = {"exitPositionBodyM": lay["exit"].tolist(), "exhaustDirectionBody": lay["direction"].tolist(), "plumeCantRad": lay["half_angle_rad"], "brakingCantRad": lay["cant_rad"]}
    inner = im.MeshBuilder("OpticalBlack")
    im.revolve(inner, [(length, exit_r - lip), (converge * length, throat_r * 0.8), (converge * length, 0.0)], origin=lay["elbow"], axis=lay["direction"], segments=32, flip=True)
    ext.add(cluster, "BrakePortThroat", inner)
    g = br["grille"]
    out, face_x, y, z = lay["outboard"], lay["face_x"], float(lay["corner"][1]), float(lay["corner"][2])
    half_w, half_h, proud, bar = float(g["half_width_m"]), float(g["half_height_m"]), float(g["proud_m"]), float(g["frame_bar_m"])
    xs = sorted((face_x, face_x + out * proud))
    frame = im.MeshBuilder("DarkAnodised")
    for ylo, yhi, zlo, zhi in ((y - half_w, y + half_w, z + half_h - bar, z + half_h), (y - half_w, y + half_w, z - half_h, z - half_h + bar), (y - half_w, y - half_w + bar, z - half_h, z + half_h), (y + half_w - bar, y + half_w, z - half_h, z + half_h)):
        im.box(frame, [xs[0], ylo, zlo], [xs[1], yhi, zhi])
    ext.add(cluster, "BrakeGrille", frame)
    louvres = im.MeshBuilder("BrushedAluminium")
    count = int(g["louvres_each_side"])
    band = half_h - bar - pipe_r - float(g["collar_m"])
    for zs in (-1.0, 1.0):
        for k in range(count):
            zc = z + zs * (pipe_r + float(g["collar_m"]) + band * (k + 0.5) / count)
            im.box(louvres, [xs[0], y - half_w + bar, zc - float(g["louvre_thickness_m"]) / 2], [xs[1], y + half_w - bar, zc + float(g["louvre_thickness_m"]) / 2])
    ext.add(cluster, "BrakeLouvres", louvres)
    collar = im.MeshBuilder("BrushedAluminium")
    im.tube(collar, origin=np.array([face_x, y, z]), axis=[out, 0.0, 0.0], length=proud, outer=pipe_r + float(g["collar_m"]), inner=pipe_r, segments=24)
    ext.add(cluster, "BrakeCollar", collar)
    return lay


def build_cluster(ext: Exterior, sk: Skeleton, design: dict[str, Any], cluster: str, alo, ahi) -> None:
    bells = sk.matching("/Bell")
    mine = [p for p in bells if p.startswith(cluster + "/")]
    if not mine:
        raise ValueError(f"cluster has no bells: {cluster}")
    top = "Top" in cluster.rsplit("/", 1)[-1]
    z_sign = 1.0 if top else -1.0
    blocks = cluster_blocks(alo, ahi, top)
    mlo, mhi = blocks["manifold"]
    manifold = im.MeshBuilder("DarkAnodised")
    im.box(manifold, mlo, mhi, bevel=float(value(design, "thruster_cluster", "manifold_bevel_m")))
    ext.add(cluster, "Manifold", manifold)
    plate = im.MeshBuilder("BrushedAluminium")
    cap_z = blocks["cap_z"]
    plo, phi = blocks["plate"]
    im.box(plate, plo, phi, bevel=0.002)
    ext.add(cluster, "TopPlate", plate)
    feed = im.MeshBuilder("Titanium")
    fr = float(value(design, "thruster_cluster", "feed_line_radius_m"))
    for bell in mine:
        fill_bell(ext, sk, bell, design)
        tlo, thi = sk.get(bell.rsplit("/", 1)[0] + "/DarkThroat")
        tc = (tlo + thi) / 2
        # feed line from inside the manifold body out to the throat: a short run along the exhaust axis then a bend
        blo, bhi = sk.get(bell)
        exhaust = (blo + bhi) / 2 - tc
        exhaust /= np.linalg.norm(exhaust)
        entry = np.array([np.clip(tc[0], mlo[0] + 0.015, mhi[0] - 0.015), np.clip(tc[1], mlo[1] + 0.015, mhi[1] - 0.015), np.clip(tc[2], mlo[2] + 0.012, mhi[2] - 0.012)])
        mid = tc - exhaust * 0.02
        im.polyline_tube(feed, [entry, mid, tc], radius=fr, segments=10)
    ext.add(cluster, "FeedLines", feed)
    build_axial_exhaust(ext, design, cluster, alo, ahi, top)
    vsize = np.asarray(value(design, "thruster_cluster", "valve_block_size_m"))
    # valve block between the two aft-pointing bells
    aft = [p for p in mine if "/AftNozzle" not in p and abs(((sk.get(p)[0] + sk.get(p)[1]) / 2)[1] - alo[1]) < 0.06]
    if len(aft) >= 2:
        centres = [((sk.get(p)[0] + sk.get(p)[1]) / 2) for p in aft[:2]]
        c = (centres[0] + centres[1]) / 2
        c[1] = alo[1] - vsize[1] / 2 + 0.004
        gap = abs(centres[0][0] - centres[1][0]) - 0.058
        size = np.array([min(vsize[0], max(gap, 0.02)), vsize[1], vsize[2]])
        valve = im.MeshBuilder("DarkAnodised")
        im.box(valve, c - size / 2, c + size / 2, bevel=0.003)
        ext.add(cluster, "ValveBlock", valve)
    if f"{cluster}/Navigation/Lens" in sk.bounds:
        camera_box(ext, sk, f"{cluster}/Navigation", design)
    fast = im.MeshBuilder("Titanium")
    normal = np.array([0.0, 0.0, z_sign])
    for x in (plo[0] + 0.012, phi[0] - 0.012):
        for y in (plo[1] + 0.012, phi[1] - 0.012):
            im.hex_prism(fast, centre=np.array([x, y, cap_z + (0.004 if top else -0.004)]), normal=normal, radius=0.0035, height=0.002)
    ext.add(cluster, "FaceFasteners", fast)


def build_rotary_joint(ext: Exterior, sk: Skeleton, design: dict[str, Any], side: str, alo, ahi, out_sign: float) -> None:
    joint = f"{side}ArmPivot/RotaryJoint"
    bus_lo, bus_hi = sk.get("CenterBusPivot/Bus/Structure")
    bus_face = bus_lo[0] if out_sign < 0 else bus_hi[0]
    arm_face = ahi[0] if out_sign < 0 else alo[0]
    axis = np.array([out_sign, 0.0, 0.0])
    origin = np.array([bus_face, 0.0, 0.0])
    flanges = value(design, "articulation_ring", "flanges")
    total_flange = sum(float(f["thickness_m"]) for f in flanges)
    length = abs(arm_face - bus_face)
    drum_len = length - total_flange
    if drum_len <= 0.01:
        raise ValueError("ring flanges do not fit between the bus and the arm")
    drum_r = float(value(design, "articulation_ring", "drum_radius_m"))
    bolts = int(value(design, "articulation_ring", "bolt_count"))
    bolt_r = float(value(design, "articulation_ring", "bolt_radius_m"))
    builders: dict[str, im.MeshBuilder] = {}
    heads = im.MeshBuilder("GoldAnodised")
    cursor = 0.0
    half = len(flanges) // 2
    for idx, flange in enumerate(flanges):
        if idx == half:
            drum = im.MeshBuilder("DarkAnodised")
            im.revolve(drum, [(cursor, drum_r), (cursor + drum_len, drum_r)], origin=origin, axis=axis, segments=64)
            # drum ribs
            ribs = im.MeshBuilder("BrushedAluminium")
            for k in range(3):
                t = cursor + drum_len * (k + 1) / 4
                im.revolve(ribs, [(t - 0.003, drum_r), (t - 0.003, drum_r + 0.006), (t + 0.003, drum_r + 0.006), (t + 0.003, drum_r)], origin=origin, axis=axis, segments=64)
            ext.add(f"{joint}/Drum", "Drum", drum)
            ext.add(f"{joint}/Drum", "Ribs", ribs)
            cursor += drum_len
        r = float(flange["radius_m"])
        t = float(flange["thickness_m"])
        b = builders.setdefault(flange["material"], im.MeshBuilder(flange["material"]))
        im.revolve(b, [(cursor, drum_r * 0.98), (cursor, r), (cursor + t, r), (cursor + t, drum_r * 0.98)], origin=origin, axis=axis, segments=64)
        if flange.get("bolt_circle"):
            for k in range(bolts):
                ang = math.tau * k / bolts
                c = origin + axis * (cursor + t / 2) + np.array([0.0, math.cos(ang), math.sin(ang)]) * r
                n = np.array([0.0, math.cos(ang), math.sin(ang)])
                im.hex_prism(heads, centre=c, normal=n, radius=bolt_r, height=0.003)
        cursor += t
    for material, b in builders.items():
        ext.add(f"{joint}/Drum", f"Flanges{material}", b)
    ext.add(f"{joint}/Drum", "BoltCircles", heads)
    tabs = im.MeshBuilder("GoldAnodised")
    tab_x = origin[0] + axis[0] * (length - total_flange / 2 - 0.02)
    for k in range(12):
        ang = math.tau * k / 12 + math.pi / 12
        c = np.array([tab_x, math.cos(ang) * (drum_r + 0.02), math.sin(ang) * (drum_r + 0.02)])
        n = np.array([0.0, math.cos(ang), math.sin(ang)])
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(n, u)
        corners = [c + u * 0.011 + v * 0.012, c - u * 0.011 + v * 0.012, c - u * 0.011 - v * 0.012, c + u * 0.011 - v * 0.012]
        outer = [p + n * 0.01 for p in corners]
        tabs.add_polygon(outer, normals=[n] * 4)
        for i in range(4):
            j = (i + 1) % 4
            tabs.add_polygon([corners[j], corners[i], outer[i], outer[j]])
    ext.add(f"{joint}/MountTabs", "Tabs", tabs)
    # harness loops draped over the top rear of the ring
    loops = im.MeshBuilder("HarnessGold")
    hr = float(value(design, "articulation_ring", "harness_radius_m"))
    n_loops = int(value(design, "articulation_ring", "harness_loops"))
    for k in range(n_loops):
        y_off = 0.02 + k * 0.03
        pts = []
        for s in np.linspace(0.0, 1.0, 14):
            x = bus_face + axis[0] * (0.03 + (length - 0.06) * s)
            sag = math.sin(math.pi * s)
            pts.append(np.array([x, y_off + 0.16 * sag * 0.15, (drum_r + 0.025) + 0.045 * sag]))
        im.polyline_tube(loops, pts, radius=hr, segments=10)
    ext.add(f"{joint}/Harness", "Loops", loops)
    conduit = im.MeshBuilder("HarnessGold")
    cr = float(value(design, "articulation_ring", "conduit_radius_m"))
    for zs in (-1.0, 1.0):
        pts = [np.array([bus_face, 0.14, zs * 0.12]), np.array([bus_face + axis[0] * length * 0.5, 0.165, zs * 0.14]), np.array([arm_face, 0.14, zs * 0.12])]
        im.polyline_tube(conduit, pts, radius=cr, segments=12)
    ext.add(f"{joint}/Harness", "Conduits", conduit)


# ---------------------------------------------------------------------------------------------------------------------
# bus


def build_bus(ext: Exterior, sk: Skeleton, design: dict[str, Any]) -> dict[str, int]:
    bus = "CenterBusPivot/Bus"
    lo, hi = sk.get(f"{bus}/Structure")
    bevel = float(value(design, "bus", "face_bevel_m"))
    seam = float(value(design, "panels", "seam_width_m"))
    depth = float(value(design, "panels", "seam_depth_m"))
    fill_structure(ext, sk, f"{bus}/Structure", design, bevel)
    counts: dict[str, int] = {}
    fasteners = im.MeshBuilder("Titanium")
    # panels on every face; the ±Y faces carry the instruments so their grids are coarser
    grids = {"+Y": (2, 3), "-Y": (2, 3), "+Z": (1, 2), "-Z": (1, 2)}
    for face in ("+X", "-X"):
        equipment_face(ext, f"{bus}/Cladding", f"Bays{face[1]}{'Plus' if face[0] == '+' else 'Minus'}", lo, hi, face=face, design=design, bays=2)
    for face, (rows, cols) in grids.items():
        axis, _ = face_axis(face)
        plo, phi = lo + bevel * 0.6, hi - bevel * 0.6
        plo[axis], phi[axis] = lo[axis], hi[axis]
        paneled_face(ext, f"{bus}/Cladding", f"Panels{face[1]}{'Plus' if face[0] == '+' else 'Minus'}", plo, phi, face=face, rows=rows, cols=cols, thickness=depth, seam=seam, bevel=bevel * 0.3, material="WhitePaint", fasteners=fasteners, design=design)
    ext.add(f"{bus}/Cladding", "Fasteners", fasteners)
    # rear assembly: perforated plates, hatch, access boxes, rear camera, harness loops
    rear = f"{bus}/RearAssembly"
    frame = float(value(design, "bus", "rear_plate_frame_m"))
    relief = float(value(design, "bus", "rear_plate_relief_m"))
    y_face = lo[1] - depth
    for name, (x0, x1, z0, z1) in {"Right": (-0.3485, -0.1915, -0.184, 0.134), "Left": (0.1915, 0.3485, -0.184, 0.134), "Center": (-0.1245, 0.1245, -0.0345, 0.1225)}.items():
        counts[f"rear_plate_{name}"] = perforated_plate(ext, f"{rear}/Radiators", name, [x0, y_face - relief, z0], [x1, y_face + 0.002, z1], face="-Y", design=design, key="bus", frame=frame)
    hatch = im.MeshBuilder("DarkAnodised")
    im.box(hatch, [-0.128, y_face - 0.012, -0.198], [0.128, y_face + 0.002, -0.072], bevel=0.005)
    ext.add(rear, "ServiceHatch", hatch)
    hatch_frame = im.MeshBuilder("BrushedAluminium")
    for xs in (-1.0, 1.0):
        im.box(hatch_frame, [xs * 0.118 - 0.006, y_face - 0.016, -0.19], [xs * 0.118 + 0.006, y_face - 0.011, -0.08], bevel=0.002)
    ext.add(rear, "HatchRails", hatch_frame)
    access = im.MeshBuilder("DarkAnodised")
    for xs in (-1.0, 1.0):
        im.box(access, [xs * 0.29 - 0.053, y_face - 0.026, 0.137], [xs * 0.29 + 0.053, y_face + 0.002, 0.213], bevel=0.006)
    ext.add(rear, "UpperAccess", access)
    camera_box(ext, sk, f"{rear}/RearNavigation", design)
    loops = im.MeshBuilder("HarnessGold")
    hr = float(value(design, "harness", "tube_radius_m"))
    n_loops = int(value(design, "harness", "bus_rear_loops"))
    for k in range(n_loops):
        x0 = -0.163 + k * 0.03
        x1 = 0.163 - k * 0.03
        pts = [np.array([x0, y_face - 0.006, -0.1]), np.array([x0, y_face - 0.03 - k * 0.006, -0.2 - k * 0.01]), np.array([x1, y_face - 0.03 - k * 0.006, -0.2 - k * 0.01]), np.array([x1, y_face - 0.006, -0.1])]
        im.polyline_tube(loops, pts, radius=hr, segments=12)
    ext.add(rear, "Harness", loops)
    # front instruments
    for mount in ("PortNavigation", "StarboardNavigation", "UpperMultispectral", "LowerMultispectral"):
        camera_box(ext, sk, f"{bus}/Sensors/{mount}", design)
    build_hood(ext, sk, design, hi)
    # label and display
    label = im.MeshBuilder("Label")
    ly = hi[1] + depth + 0.0004
    lw = float(value(design, "bus", "label_width_m"))
    lh = float(value(design, "bus", "label_height_m"))
    lc = np.asarray(value(design, "bus", "label_centre_m"))
    x0, x1, z0, z1 = lc[0] - lw / 2, lc[0] + lw / 2, lc[2] - lh / 2, lc[2] + lh / 2
    # a viewer at +Y looking toward -Y with Z up sees -X on the right, so u runs from +X to -X
    label.add_polygon([np.array([x1, ly, z0]), np.array([x0, ly, z0]), np.array([x0, ly, z1]), np.array([x1, ly, z1])], normals=[np.array([0.0, 1.0, 0.0])] * 4, uvs=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    ext.add(f"{bus}/Labels", "VeritasH", label)
    dsize = np.asarray(value(design, "bus", "display_window_size_m"))
    dcentre = np.asarray(value(design, "bus", "display_centre_m"))
    display = im.MeshBuilder("DisplayTeal")
    im.box(display, dcentre - dsize / 2, dcentre + dsize / 2, bevel=0.0015)
    bezel = im.MeshBuilder("DarkAnodised")
    im.box(bezel, dcentre - dsize / 2 - np.array([0.008, 0.0, 0.006]), dcentre + dsize / 2 + np.array([0.008, -0.0015, 0.006]), bevel=0.003)
    ext.add(f"{bus}/Labels", "Display", display)
    ext.add(f"{bus}/Labels", "DisplayBezel", bezel)
    build_communications(ext, design, hi)
    build_top_posts(ext, design, hi)
    interface = im.MeshBuilder("DarkAnodised")
    im.box(interface, [-0.056, -0.056, -0.3065], [0.056, 0.056, lo[2] + 0.003], bevel=0.006)
    ext.add(f"{bus}/BottomInterface", "Mount", interface)
    flange = im.MeshBuilder("BrushedAluminium")
    im.cylinder(flange, origin=np.array([0.0, 0.0, -0.3195]), axis=[0, 0, 1], length=0.013, radius=0.062, segments=48)
    ext.add(f"{bus}/BottomInterface", "Flange", flange)
    bolts = im.MeshBuilder("Titanium")
    for k in range(8):
        ang = math.tau * k / 8
        im.hex_prism(bolts, centre=np.array([math.cos(ang) * 0.05, math.sin(ang) * 0.05, -0.3195]), normal=[0, 0, -1], radius=0.004, height=0.003)
    ext.add(f"{bus}/BottomInterface", "Bolts", bolts)
    # side conduits
    conduits = im.MeshBuilder("HarnessGold")
    clips = im.MeshBuilder("DarkAnodised")
    hr2 = float(value(design, "harness", "tube_radius_m"))
    for xs in (-1.0, 1.0):
        x = (hi[0] if xs > 0 else lo[0]) + xs * (depth + hr2 + 0.001)
        pts = [np.array([x, -0.11, -0.22]), np.array([x, -0.11, 0.2]), np.array([x, -0.06, 0.24])]
        im.polyline_tube(conduits, pts, radius=hr2, segments=12)
        for z in (-0.18, -0.02, 0.14):
            c = np.array([x - xs * hr2 * 0.4, -0.11, z])
            im.box(clips, c - np.array([hr2 * 1.1, hr2 * 1.6, 0.006]), c + np.array([hr2 * 1.1, hr2 * 1.6, 0.006]), bevel=0.001)
    ext.add(f"{bus}/Harness", "Conduits", conduits)
    ext.add(f"{bus}/Harness", "Clips", clips)
    # MLI patches on the top face
    for name, material, (x0, x1) in (("GoldTopLeft", "GoldKapton", (-0.355, -0.165)), ("GoldTopRight", "GoldKapton", (0.165, 0.355)), ("SilverTopCenter", "SilverBlanket", (-0.12, 0.12))):
        patch = im.MeshBuilder(material)
        y0, y1 = (-0.02, 0.11) if "Gold" in name else (0.014, 0.134)
        im.box(patch, [x0, y0, hi[2] + depth - 0.001], [x1, y1, hi[2] + depth + 0.006], bevel=0.003)
        ext.add(f"{bus}/Insulation", name, patch)
    return counts


def build_hood(ext: Exterior, sk: Skeleton, design: dict[str, Any], bus_hi) -> None:
    tel = "CenterBusPivot/Bus/PrimaryTelescope"
    r_out = float(value(design, "hood", "outer_radius_m"))
    wall = float(value(design, "hood", "wall_m"))
    chamfer = float(value(design, "hood", "chamfer_m"))
    front_y = float(value(design, "hood", "front_y_m"))
    cx, cz = 0.045, -0.006
    axis = np.array([0.0, 1.0, 0.0])
    base = im.MeshBuilder("BrushedAluminium")
    im.box(base, [-0.1225, bus_hi[1] - 0.002, -0.1535], [0.2125, 0.2265, 0.1415], bevel=0.008)
    ext.add(tel, "Base", base)
    mount = im.MeshBuilder("OpticalBlack")
    im.box(mount, [-0.105, 0.219, -0.1395], [0.195, 0.247, 0.1275], bevel=0.006)
    ext.add(tel, "BlackMount", mount)
    barrel = im.MeshBuilder("DarkAnodised")
    origin = np.array([cx, 0.231, cz])
    length = front_y - 0.231
    # outer surface with a front chamfer, then the inner wall back to the lens recess
    profile = [(0.0, r_out * 0.9), (0.0, r_out), (length - chamfer, r_out), (length, r_out - chamfer * 0.9), (length, r_out - chamfer * 0.9 - wall)]
    im.revolve(barrel, profile, origin=origin, axis=axis, segments=72)
    ext.add(tel, "Barrel", barrel)
    rings = int(value(design, "hood", "inner_ring_count"))
    inner = im.MeshBuilder("OpticalBlack")
    r_in = r_out - wall
    prof = [(length, r_out - chamfer * 0.9 - wall)]
    recess = float(value(design, "hood", "lens_recess_m"))
    for k in range(rings):
        t = length - (length - recess) * (k + 1) / (rings + 1)
        prof.append((t, r_in - 0.004 * k))
        prof.append((t, r_in - 0.004 * k - 0.009))
        prof.append((t - 0.006, r_in - 0.004 * k - 0.009))
        prof.append((t - 0.006, r_in - 0.004 * (k + 1)))
    prof.append((recess + 0.012, r_in - 0.004 * rings))
    prof.append((recess + 0.012, float(value(design, "hood", "lens_radius_m")) * 1.08))
    im.revolve(inner, prof, origin=origin, axis=axis, segments=72, flip=True)
    ext.add(tel, "InternalBaffles", inner)
    lens_r = float(value(design, "hood", "lens_radius_m"))
    retainer = im.MeshBuilder("Titanium")
    im.revolve(retainer, [(recess + 0.012, lens_r * 1.08), (recess + 0.006, lens_r * 1.08), (recess + 0.006, lens_r * 0.98), (recess + 0.012, lens_r * 0.98)], origin=origin, axis=axis, segments=72, flip=True)
    ext.add(tel, "LensRetainer", retainer)
    lens = im.MeshBuilder("LensGlass")
    im.revolve(lens, [(recess + 0.006, 0.0), (recess + 0.006, lens_r * 0.98), (recess + 0.0, lens_r * 0.9), (recess - 0.004, 0.0)], origin=origin, axis=axis, segments=72)
    ext.add(tel, "RecessedObjective", lens)
    trap = im.MeshBuilder("OpticalBlack")
    im.disc(trap, centre=origin + axis * (recess - 0.006), normal=axis, radius=lens_r * 1.02, segments=72)
    ext.add(tel, "InternalLightTrap", trap)
    lip = im.MeshBuilder("OpticalBlack")
    im.revolve(lip, [(length - 0.003, r_out * 0.985), (length - 0.003, r_out * 1.0)], origin=origin, axis=axis, segments=72)
    ext.add(tel, "FrontLip", lip)
    fast = im.MeshBuilder("Titanium")
    for k in range(8):
        ang = math.tau * k / 8 + math.pi / 8
        c = np.array([cx + math.cos(ang) * (r_out + 0.012), 0.2265, cz + math.sin(ang) * (r_out + 0.012)])
        if -0.1225 + 0.01 < c[0] < 0.2125 - 0.01 and -0.1535 + 0.01 < c[2] < 0.1415 - 0.01:
            im.hex_prism(fast, centre=c, normal=axis, radius=0.0045, height=0.003)
    ext.add(tel, "MountFasteners", fast)


def build_communications(ext: Exterior, design: dict[str, Any], bus_hi) -> None:
    comms = "CenterBusPivot/Bus/Communications"
    top = bus_hi[2]
    base = im.MeshBuilder("BrushedAluminium")
    im.box(base, [-0.073, -0.108, top + 0.001], [0.073, 0.038, 0.288], bevel=0.006)
    ext.add(comms, "MastBase", base)
    mast_r = float(value(design, "dish", "mast_radius_m"))
    mast = im.MeshBuilder("DarkAnodised")
    im.cylinder(mast, origin=np.array([0.0, -0.035, 0.2865]), axis=[0, 0, 1], length=0.151, radius=mast_r, segments=40)
    ext.add(comms, "Mast", mast)
    flanges = im.MeshBuilder("Titanium")
    n = int(value(design, "dish", "mast_flanges"))
    for k in range(n):
        z = 0.2865 + 0.151 * (k + 0.5) / n
        im.revolve(flanges, [(z - 0.005, mast_r), (z - 0.005, mast_r + 0.006), (z + 0.005, mast_r + 0.006), (z + 0.005, mast_r)], origin=np.array([0.0, -0.035, 0.0]), axis=[0, 0, 1], segments=40)
    ext.add(comms, "MastFlanges", flanges)
    struts = im.MeshBuilder("BrushedAluminium")
    sr = float(value(design, "dish", "strut_radius_m"))
    for ang in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
        foot = np.array([math.cos(ang) * 0.055, -0.035 + math.sin(ang) * 0.055, 0.288])
        head = np.array([math.cos(ang) * 0.02, -0.035 + math.sin(ang) * 0.02, 0.425])
        im.polyline_tube(struts, [foot, head], radius=sr, segments=10)
    ext.add(comms, "MastStruts", struts)
    dish = im.MeshBuilder("BrushedAluminium")
    R = float(value(design, "dish", "radius_m"))
    d = float(value(design, "dish", "depth_m"))
    rim = float(value(design, "dish", "rim_thickness_m"))
    top_z = 0.464
    # paraboloid: z = top_z - d + d * (r/R)^2 ; profile from centre out, then rim, then underside back to the hub
    prof = []
    for k in range(9):
        r = R * k / 8
        prof.append((top_z - d + d * (r / R) ** 2, r))
    prof.append((top_z, R))
    prof.append((top_z - rim, R))
    for k in range(8, 0, -1):
        r = R * k / 8
        prof.append((top_z - d - rim + d * (r / R) ** 2, r))
    prof.append((top_z - d - rim, 0.0))
    im.revolve(dish, prof, origin=np.array([0.0, -0.035, 0.0]), axis=[0, 0, 1], segments=72, flip=True)
    ext.add(comms, "ShallowDish", dish)
    hub = im.MeshBuilder("Titanium")
    im.cylinder(hub, origin=np.array([0.0, -0.035, top_z - d - rim - 0.004]), axis=[0, 0, 1], length=0.012, radius=mast_r * 1.4, segments=40)
    ext.add(comms, "DishHub", hub)


def build_top_posts(ext: Exterior, design: dict[str, Any], bus_hi) -> None:
    top = "CenterBusPivot/Bus/TopSensors"
    shaft_r = float(value(design, "top_posts", "shaft_radius_m"))
    cap_r = float(value(design, "top_posts", "cap_radius_m"))
    collars = int(value(design, "top_posts", "collar_count"))
    shafts = im.MeshBuilder("DarkAnodised")
    caps = im.MeshBuilder("BrushedAluminium")
    rings = im.MeshBuilder("Titanium")
    for x in (-0.3, -0.2, 0.2, 0.3):
        o = np.array([x, -0.055, bus_hi[2] + 0.001])
        im.cylinder(shafts, origin=o, axis=[0, 0, 1], length=0.301 - bus_hi[2] - 0.001, radius=shaft_r, segments=24)
        im.revolve(caps, [(0.3005, shaft_r), (0.3005, cap_r), (0.305, cap_r), (0.3075, cap_r * 0.7), (0.3075, 0.0)], origin=np.array([x, -0.055, 0.0]), axis=[0, 0, 1], segments=32)
        for k in range(collars):
            z = bus_hi[2] + 0.012 + k * 0.014
            im.revolve(rings, [(z - 0.003, shaft_r), (z - 0.003, shaft_r + 0.004), (z + 0.003, shaft_r + 0.004), (z + 0.003, shaft_r)], origin=np.array([x, -0.055, 0.0]), axis=[0, 0, 1], segments=24)
    ext.add(top, "Shafts", shafts)
    ext.add(top, "Caps", caps)
    ext.add(top, "Collars", rings)


def trapezoid_xz(design: dict[str, Any], sign: float) -> list[np.ndarray]:
    """Corners of one rear array in the body XZ plane: the narrow edge toward the axle, the wide edge outward, above (+1) or below (-1) the axle."""
    inner = float(value(design, "rear_arrays", "inner_half_width_m"))
    outer = float(value(design, "rear_arrays", "outer_half_width_m"))
    z_in = float(value(design, "rear_arrays", "z_inner_m")) * sign
    z_out = float(value(design, "rear_arrays", "z_outer_m")) * sign
    return [np.array([-inner, 0.0, z_in]), np.array([inner, 0.0, z_in]), np.array([outer, 0.0, z_out]), np.array([-outer, 0.0, z_out])]


def inside_trapezoid(x: float, z: float, corners: list[np.ndarray]) -> bool:
    """Point-in-convex-polygon test in the XZ plane by consistent edge sides."""
    sign = None
    n = len(corners)
    for i in range(n):
        a, b = corners[i], corners[(i + 1) % n]
        cross = (b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0])
        if abs(cross) < 1e-12:
            continue
        if sign is None:
            sign = cross > 0
        elif (cross > 0) != sign:
            return False
    return True


def build_rear_arrays(ext: Exterior, sk: Skeleton, design: dict[str, Any]) -> dict[str, int]:
    """Two trapezoid solar arrays standing off the bus back above and below the axle: power when the Sun is behind the vehicle and a sunshade for the cameras (reference photograph, back view)."""
    bus = "CenterBusPivot/Bus"
    # the rear assembly (plates, hatch, rear camera) is the source's own rear-most geometry, so the arrays stand off the vehicle's rear envelope plane
    rear_lo = np.array([0.0, sk.root_bounds[0][1], 0.0])
    standoff = float(value(design, "rear_arrays", "standoff_m"))
    thickness = float(value(design, "rear_arrays", "thickness_m"))
    frame_w = float(value(design, "rear_arrays", "frame_width_m"))
    y_front = rear_lo[1] - standoff
    y_back = y_front - thickness
    counts: dict[str, int] = {}
    cols = int(value(design, "rear_arrays", "cell_columns"))
    rows = int(value(design, "rear_arrays", "cell_rows"))
    gap = float(value(design, "rear_arrays", "cell_gap_m"))
    relief = float(value(design, "rear_arrays", "cell_relief_m"))
    bus_w = float(value(design, "rear_arrays", "busbar_width_m"))
    post_r = float(value(design, "rear_arrays", "standoff_radius_m"))
    for name, sign in (("Upper", 1.0), ("Lower", -1.0)):
        group = f"{bus}/RearArrays/{name}"
        corners = trapezoid_xz(design, sign)
        frame = im.MeshBuilder("GoldAnodised")
        im.prism(frame, corners, axis=1, a0=y_back, a1=y_front)
        ext.add(group, "Frame", frame)
        # the cell field sits proud of the back face inside the frame margin, cells only where they fit the trapezoid
        substrate = im.MeshBuilder("DarkAnodised")
        inset = [c + np.array([-frame_w if c[0] > 0 else frame_w, 0.0, -frame_w * sign if abs(c[2]) > abs(corners[0][2]) else frame_w * sign]) for c in corners]
        im.prism(substrate, inset, axis=1, a0=y_back - 0.0006, a1=y_back)
        ext.add(group, "Substrate", substrate)
        cells = im.MeshBuilder("SolarCell")
        busbars = im.MeshBuilder("SolarBusbar")
        x_min, x_max = -max(abs(c[0]) for c in inset), max(abs(c[0]) for c in inset)
        z_vals = [c[2] for c in inset]
        z_min, z_max = min(z_vals), max(z_vals)
        cw = (x_max - x_min - gap * (cols + 1)) / cols
        ch = (z_max - z_min - gap * (rows + 1)) / rows
        count = 0
        for i in range(cols):
            for j in range(rows):
                x0 = x_min + gap + i * (cw + gap)
                z0 = z_min + gap + j * (ch + gap)
                corners_ok = all(inside_trapezoid(x, z, inset) for x in (x0, x0 + cw) for z in (z0, z0 + ch))
                if not corners_ok:
                    continue
                clo = np.array([x0, y_back - relief, z0])
                chi = np.array([x0 + cw, y_back, z0 + ch])
                im.box(cells, clo, chi, bevel=relief * 0.6, faces=("+X", "-X", "+Z", "-Z", "-Y"))
                count += 1
                for frac in (0.33, 0.66):
                    bx = x0 + cw * frac
                    im.box(busbars, [bx - bus_w / 2, y_back - relief - 0.0003, z0 + 0.002], [bx + bus_w / 2, y_back - relief, z0 + ch - 0.002], faces=("-Y", "+X", "-X"))
        ext.add(group, "Cells", cells)
        ext.add(group, "Busbars", busbars)
        # standoff posts from the rear plate to the panel at the four corners, inset from the frame
        posts = im.MeshBuilder("Titanium")
        for c in inset:
            origin = np.array([c[0] * 0.85, rear_lo[1], c[2] - sign * frame_w * 2])
            im.cylinder(posts, origin=origin, axis=[0, -1, 0], length=standoff + thickness * 0.5, radius=post_r, segments=16)
        ext.add(group, "Standoffs", posts)
        counts[name.lower() + "_cells"] = count
    return counts


def floodlight_head(design: dict[str, Any]) -> dict[str, float]:
    """Rest-pose head stations along the beam from the gimbal centre, and the radius the head sweeps about that centre under any pan and tilt."""
    h = design["floodlights"]["head"]
    front, rear = float(h["front_m"]), -float(h["rear_m"])
    glass_front = front - float(h["glass_recess_m"])
    glass_back = glass_front - float(h["glass_thickness_m"])
    throat = glass_back - float(h["reflector_depth_m"])
    fin_count = int(h["fin_count"])
    fin_t = float(h["fin_thickness_m"])
    fin_start = rear + float(h["fin_start_m"])
    fin_pitch = (float(h["fin_span_m"]) - fin_t) / max(1, fin_count - 1)
    fins = [fin_start + k * fin_pitch for k in range(fin_count)]
    bezel_r, fin_r = float(h["bezel_radius_m"]), float(h["fin_radius_m"])
    gland_end = rear - float(h["gland_length_m"])
    # the farthest head points from the gimbal centre: the bezel rim, the fin rims, the rear cap and the cable gland
    stations = [(front, bezel_r - float(h["bezel_chamfer_m"])), (front - float(h["bezel_chamfer_m"]), bezel_r), (front - float(h["bezel_depth_m"]), bezel_r)]
    stations += [(y, fin_r) for f in fins for y in (f, f + fin_t)]
    stations += [(rear, float(h["rear_cap_radius_m"])), (rear + float(h["rear_chamfer_m"]), float(h["housing_radius_m"])), (gland_end, float(h["gland_radius_m"]))]
    return {
        "front": front,
        "rear": rear,
        "glass_front": glass_front,
        "glass_back": glass_back,
        "throat": throat,
        "fins": fins,
        "fin_thickness": fin_t,
        "gland_end": gland_end,
        "radial_extent": max(bezel_r, fin_r, float(h["housing_radius_m"])),
        "sweep_radius": max(math.hypot(y, r) for y, r in stations),
        "light_y": glass_front + float(h["light_offset_m"]),
    }


def floodlight_photometry(design: dict[str, Any]) -> dict[str, Any]:
    """One lamp's LED flux, beam flux and electrical input from the datasheet part, the emitter count, the cover glass's Fresnel loss and the declared reflector and driver efficiencies."""
    flood = design["floodlights"]
    led = flood["led"]
    leds = int(flood["emitters"]["ring_count"]) + 1
    index = float(flood["optics"]["cover_glass"]["refractive_index"])
    # normal-incidence Fresnel reflectance at each of the cover glass's two uncoated faces
    glass = (1.0 - ((index - 1.0) / (index + 1.0)) ** 2) ** 2
    reflector = float(flood["optics"]["reflector_efficiency"]["value"])
    led_flux = leds * float(led["flux_lm"])
    led_power = leds * float(led["forward_voltage_v"]) * float(led["current_a"])
    electrical = led_power / float(flood["electrical"]["driver_efficiency"]["value"])
    beam = led_flux * glass * reflector
    return {
        "leds": leds,
        "led_flux_lm": led_flux,
        "led_power_w": led_power,
        "cover_glass_transmission": glass,
        "reflector_efficiency": reflector,
        "beam_flux_lm": beam,
        "electrical_power_w": electrical,
        "wall_plug_efficacy_lm_w": beam / electrical,
        "basis": "LED count times the datasheet flux at the binning point, through the cover glass's two Fresnel faces and the reflector; input power is the LEDs' forward power over the driver efficiency",
    }


def floodlight_led_luminance(design: dict[str, Any]) -> dict[str, Any]:
    """Luminance of the LED domes that emit the LEDs' datasheet flux: Lambertian hemispherical domes, one per ring position plus the centre, so the flux is pi times luminance times their surface area."""
    flood = design["floodlights"]
    e = flood["emitters"]
    domes = int(e["ring_count"]) + 1
    area = domes * 2.0 * math.pi * float(e["dome_radius_m"]) ** 2
    flux = floodlight_photometry(design)["led_flux_lm"]
    return {
        "luminance_cd_m2": flux / (math.pi * area),
        "emitting_area_m2": area,
        "domes": domes,
        "luminous_flux_lm": flux,
        "basis": "the LEDs' datasheet flux over the Lambertian hemispherical dome surfaces of the cluster",
    }


def floodlight_radiating_area(design: dict[str, Any]) -> float:
    """Outer area of the head that sees space: housing barrel, both faces and the rims of the annular ribs, bezel barrel and front annulus, rear cap and its chamfer."""
    h = design["floodlights"]["head"]
    head = floodlight_head(design)
    r_h, r_f, r_b, a = (float(h[k]) for k in ("housing_radius_m", "fin_radius_m", "bezel_radius_m", "aperture_radius_m"))
    t = float(h["fin_thickness_m"])
    barrel = 2 * math.pi * r_h * ((head["front"] - float(h["bezel_depth_m"])) - (head["rear"] + float(h["rear_chamfer_m"])))
    ribs = int(h["fin_count"]) * (2 * math.pi * (r_f**2 - r_h**2) + 2 * math.pi * r_f * t)
    bezel = 2 * math.pi * r_b * float(h["bezel_depth_m"]) + math.pi * (r_b**2 - a**2)
    rear = math.pi * float(h["rear_cap_radius_m"]) ** 2 + math.pi * (r_h + float(h["rear_cap_radius_m"])) * math.hypot(float(h["rear_chamfer_m"]), r_h - float(h["rear_cap_radius_m"]))
    return barrel + ribs + bezel + rear


def floodlight_thermal(design: dict[str, Any]) -> dict[str, Any]:
    """Whether the head can radiate the lamp's whole electrical input to space at its housing limit, the light leaving the aperture not credited."""
    flood = design["floodlights"]
    th = flood["thermal"]
    area = floodlight_radiating_area(design)
    temperature = float(th["maximum_housing_temperature_c"]["value"]) + 273.15
    sigma = 5.670374419e-8
    capability = float(th["housing_emissivity"]["value"]) * float(th["view_factor_to_space"]["value"]) * sigma * temperature**4 * area
    load = floodlight_photometry(design)["electrical_power_w"]
    return {"radiating_area_m2": area, "housing_temperature_k": temperature, "rejection_capability_w": capability, "dissipation_w": load, "margin": capability / load, "passed": capability >= load}


def floodlight_mass(design: dict[str, Any]) -> dict[str, Any]:
    """One lamp's mass from its geometry by the vehicle mass model's method: hollow aluminium shells, solid ribs, fork, base plate and board, the solid cover glass, the LED packages and the declared drive and driver budgets."""
    flood = design["floodlights"]
    h, e, yoke, base, st = flood["head"], flood["emitters"], flood["yoke"], flood["base"], flood["structure"]
    head = floodlight_head(design)
    rho, wall = float(st["density_kg_m3"]), float(st["wall_thickness_m"])
    r_h, r_f, r_b, a = (float(h[k]) for k in ("housing_radius_m", "fin_radius_m", "bezel_radius_m", "aperture_radius_m"))
    throat, depth = float(h["reflector_throat_radius_m"]), float(h["reflector_depth_m"])
    shell_area = floodlight_radiating_area(design) - int(h["fin_count"]) * (2 * math.pi * (r_f**2 - r_h**2) + 2 * math.pi * r_f * float(h["fin_thickness_m"]))
    shell_area += 2 * math.pi * a * float(h["bezel_depth_m"]) + 2 * math.pi * float(h["gland_radius_m"]) * float(h["gland_length_m"])
    parts = {
        "housing_bezel_and_cap_shells": shell_area * wall * rho,
        "ribs": int(h["fin_count"]) * math.pi * (r_f**2 - r_h**2) * float(h["fin_thickness_m"]) * rho,
        "reflector_shell": math.pi * (throat + a) * math.hypot(depth, a - throat) * wall * rho,
        "cover_glass": math.pi * a**2 * float(h["glass_thickness_m"]) * float(flood["optics"]["cover_glass"]["density_kg_m3"]),
        "led_board": math.pi * float(e["board_radius_m"]) ** 2 * float(e["board_thickness_m"]) * rho,
        "led_packages": (int(e["ring_count"]) + 1) * float(flood["led"]["package_mass_kg"]["value"]),
    }
    def box_shell(x, y, z):
        return 2 * (x * y + y * z + x * z) * wall * rho

    cheek_in = head["radial_extent"] + float(yoke["cheek_gap_m"])
    cheek_height = head["sweep_radius"] + float(yoke["head_clearance_m"]) + float(yoke["crossbar_thickness_m"]) + float(yoke["hub_radius_m"])
    # the fork cheeks, crossbar and base plate are hollow sections like the vehicle's structure, the hubs solid bosses
    parts["fork"] = (
        2 * box_shell(float(yoke["cheek_width_m"]), float(yoke["cheek_thickness_m"]), cheek_height)
        + box_shell(2 * (cheek_in + float(yoke["cheek_thickness_m"])), float(yoke["cheek_width_m"]), float(yoke["crossbar_thickness_m"]))
        + 2 * math.pi * float(yoke["hub_radius_m"]) ** 2 * float(yoke["hub_thickness_m"]) * rho
    )
    px, py = (float(v) for v in base["plate_half_extent_m"])
    drum_height = float(flood["gimbal_height_m"]) - cheek_height + float(yoke["hub_radius_m"]) - float(base["turntable_thickness_m"]) - float(base["plate_thickness_m"])
    parts["base"] = (
        box_shell(2 * px, 2 * py, float(base["plate_thickness_m"]))
        + 2 * math.pi * float(base["drum_radius_m"]) * max(drum_height, 0.0) * wall * rho
        + (2 * math.pi * float(base["turntable_radius_m"]) ** 2 + 2 * math.pi * float(base["turntable_radius_m"]) * float(base["turntable_thickness_m"])) * wall * rho
    )
    parts["driver_and_harness"] = float(st["driver_and_harness_kg"]["value"])
    parts["drives"] = float(st["drives_kg"]["value"])
    return {"mass_kg": sum(parts.values()), "parts_kg": parts, "basis": st["basis"]}


def floodlight_requirement(design: dict[str, Any], camera: dict[str, Any], solar_illuminance_lux: float, lamps: dict[str, dict[str, Any]] | None = None, profile_factor: float = 1.0) -> dict[str, Any]:
    """The illuminance and per-lamp intensity the navigation camera needs to photograph a shadowed surface at the standoff, the beam half-angle that fills its frame, and the lamp's on-axis intensity against them."""
    flood = design["floodlights"]
    req = flood["requirement"]
    resolved = camera["resolved"]
    ifov = float(camera["pixel_pitch_m"]) / float(camera["focal_length_m"])
    exposure = float(req["shadow_blur_px"]["value"]) * ifov / float(req["survey_rate_rad_s"]["value"])
    lo, hi = (float(v) for v in camera["source_exposure_range_s"])
    exposure = min(max(exposure, lo), hi)
    n_shadow = float(req["shadow_f_number"]["value"])
    if not float(camera["source_f_number_range"][0]) <= n_shadow <= float(camera["source_f_number_range"][1]):
        raise ValueError(f"shadow f-number {n_shadow} lies outside the reference lens range {camera['source_f_number_range']}")
    illuminance = solar_illuminance_lux * (n_shadow / float(resolved["f_number"])) ** 2 * (float(resolved["exposure_s"]) / exposure)
    standoff = float(req["standoff_m"])
    per_lamp = illuminance * standoff**2 / int(req["lamps_overlapping"])
    half_diagonal = math.atan(math.hypot(math.tan(float(camera["horizontal_fov_rad"]) / 2), math.tan(float(camera["vertical_fov_rad"]) / 2)))
    parallax = 0.0
    if lamps:
        mount = next(m for m in camera["mounts"] if m["name"] == req["camera_mount"])
        position = np.asarray(mount["position_body_m"], dtype=float)
        parallax = max(math.atan(np.linalg.norm((np.asarray(lamp["gimbal_centre_body_m"], dtype=float) - position)[[0, 2]]) / standoff) for lamp in lamps.values())
    cone = math.radians(float(flood["cone_half_angle_deg"]))
    beam = floodlight_photometry(design)["beam_flux_lm"]
    hard_cone = beam / (2 * math.pi * (1 - math.cos(cone)))
    on_axis = profile_factor * hard_cone
    return {
        "shadow_exposure_s": exposure,
        "shadow_f_number": n_shadow,
        "required_illuminance_lux": illuminance,
        "required_intensity_per_lamp_cd": per_lamp,
        "required_cone_half_angle_deg": math.degrees(half_diagonal + parallax),
        "cone_half_angle_deg": math.degrees(cone),
        "hard_cone_intensity_cd": hard_cone,
        "profile_factor": profile_factor,
        "on_axis_intensity_cd": on_axis,
        "on_axis_illuminance_at_standoff_lux": on_axis * int(req["lamps_overlapping"]) / standoff**2,
        "intensity_margin": on_axis / per_lamp,
        "passed": on_axis >= per_lamp and math.degrees(cone) >= math.degrees(half_diagonal + parallax) - 0.5,
    }


def floodlight_pan_radius(design: dict[str, Any]) -> float:
    """Radius about the pan axis that the panning fork and the head under any tilt stay within: the head's swept sphere, the fork cheeks, the trunnion hubs and their bolt heads."""
    flood = design["floodlights"]
    yoke = flood["yoke"]
    head = floodlight_head(design)
    cheek_out = head["radial_extent"] + float(yoke["cheek_gap_m"]) + float(yoke["cheek_thickness_m"])
    hub_face = cheek_out + float(yoke["hub_thickness_m"])
    return float(
        max(
            head["sweep_radius"],
            math.hypot(cheek_out, float(yoke["cheek_width_m"]) / 2),
            math.hypot(hub_face, float(yoke["hub_radius_m"])),
            math.hypot(hub_face + HUB_BOLT_HEIGHT_M, float(yoke["hub_bolt_radius_m"])),
            float(flood["base"]["turntable_radius_m"]),
        )
    )


def floodlight_layout(design: dict[str, Any], sk: Skeleton) -> dict[str, dict[str, Any]]:
    """Body-frame gimbal centre, cap plane, supporting plate and prim paths of each of the four lamps."""
    flood = design["floodlights"]
    cap = float(flood["cap_clearance_m"])
    height = float(flood["gimbal_height_m"])
    lamps = {}
    for side in ("Left", "Right"):
        alo, ahi = sk.get(f"{side}ArmPivot/Arm/Structure")
        x_c = (alo[0] + ahi[0]) / 2
        for name, sign in (("Top", 1.0), ("Bottom", -1.0)):
            # the lamp base bolts onto the cover plate that closes the arm end over the thruster manifold
            blocks = cluster_blocks(alo, ahi, sign > 0)
            plo, phi = blocks["plate"]
            z_base = blocks["face_z"] + sign * cap
            group = f"{side}ArmPivot/Arm/Floodlights/{name}"
            lamps[f"{side}{name}"] = {
                "side": side,
                "end": name,
                "sign": sign,
                "group": group,
                "pan_prim": f"{group}/Pan",
                "tilt_prim": f"{group}/Pan/Tilt",
                "cap_plane_z_m": float(z_base),
                "gimbal_centre_body_m": [float(x_c), 0.0, float(z_base + sign * height)],
                "support_xy_m": [[float(plo[0]), float(plo[1])], [float(phi[0]), float(phi[1])]],
            }
    return lamps


def floodlight_stack(design: dict[str, Any], lamp: dict[str, Any]) -> dict[str, float]:
    """Heights along the arm axis of the fixed base and the panning fork, outward from the cap plane, with the head's swept sphere clear of the crossbar."""
    flood = design["floodlights"]
    yoke, base = flood["yoke"], flood["base"]
    head = floodlight_head(design)
    s = lamp["sign"]
    z_c = lamp["gimbal_centre_body_m"][2]
    z_base = lamp["cap_plane_z_m"]
    near = z_c - s * (head["sweep_radius"] + float(yoke["head_clearance_m"]))
    far = near - s * float(yoke["crossbar_thickness_m"])
    turntable = far - s * float(base["turntable_thickness_m"])
    plate_top = z_base + s * float(base["plate_thickness_m"])
    drum_end = turntable - s * float(base["bearing_gap_m"])
    if s * (drum_end - plate_top) <= 0:
        raise ValueError(f"floodlight {lamp['group']}: the gimbal centre leaves no room for the pan bearing drum ({s * (drum_end - plate_top):.4f} m)")
    return {"crossbar_near": near, "crossbar_far": far, "turntable": turntable, "plate_top": plate_top, "drum_end": drum_end}


def faceted_reflector(builder: im.MeshBuilder, profile: list[tuple[float, float]], *, origin, axis, facets: int) -> None:
    """Revolve a reflector profile as flat facets whose faces look inward at the axis, the faceted polished cone the reference lamps show."""
    origin = np.asarray(origin, dtype=float)
    a = im.unit(np.asarray(axis, dtype=float))
    u, v = im.frame_for(a)
    rings = [[origin + a * y + (u * math.cos(math.tau * k / facets) + v * math.sin(math.tau * k / facets)) * r for k in range(facets)] for y, r in profile]
    for i in range(len(rings) - 1):
        for k in range(facets):
            k1 = (k + 1) % facets
            quad = [rings[i][k], rings[i][k1], rings[i + 1][k1], rings[i + 1][k]]
            centre = np.mean(quad, axis=0)
            inward = origin + a * float((centre - origin) @ a) - centre
            if np.cross(quad[1] - quad[0], quad[2] - quad[0]) @ inward < 0:
                quad.reverse()
            builder.add_polygon(quad)


def build_floodlights(ext: Exterior, sk: Skeleton, design: dict[str, Any], side: str, alo, ahi) -> None:
    """The two lamps at this arm's ends: a fixed base plate and bearing drum on the cap, a panning turntable and U fork with trunnion hubs, and a tilting head (brushed housing, dark heat-sink fins and bezel, cover glass, faceted polished reflector, seven LEDs on a board, cable gland), all at rest in the body frame; the owner's spotlight image is the reference."""
    flood = design["floodlights"]
    h, e, yoke, base = flood["head"], flood["emitters"], flood["yoke"], flood["base"]
    head = floodlight_head(design)
    beam = np.array([0.0, 1.0, 0.0])
    segments = int(h["segments"])
    for lamp in floodlight_layout(design, sk).values():
        if lamp["side"] != side:
            continue
        s = lamp["sign"]
        centre = np.array(lamp["gimbal_centre_body_m"])
        x_c, _, z_c = centre
        stack = floodlight_stack(design, lamp)
        tilt, pan, fixed = lamp["tilt_prim"], lamp["pan_prim"], f"{lamp['group']}/Base"
        # head, built about the beam axis through the gimbal centre
        rear_cap = im.MeshBuilder("DarkAnodised")
        im.revolve(rear_cap, [(head["rear"], 0.0), (head["rear"], float(h["rear_cap_radius_m"])), (head["rear"] + float(h["rear_chamfer_m"]), float(h["housing_radius_m"]))], origin=centre, axis=beam, segments=segments)
        ext.add(tilt, "RearCap", rear_cap)
        housing = im.MeshBuilder("BrushedAluminium")
        im.revolve(housing, [(head["rear"] + float(h["rear_chamfer_m"]), float(h["housing_radius_m"])), (head["front"] - float(h["bezel_depth_m"]), float(h["housing_radius_m"]))], origin=centre, axis=beam, segments=segments)
        ext.add(tilt, "Housing", housing)
        fins = im.MeshBuilder("DarkAnodised")
        for y in head["fins"]:
            im.tube(fins, origin=centre + beam * y, axis=beam, length=head["fin_thickness"], outer=float(h["fin_radius_m"]), inner=float(h["housing_radius_m"]) - 0.0005, segments=segments)
        ext.add(tilt, "Fins", fins)
        bezel = im.MeshBuilder("DarkAnodised")
        chamfer = float(h["bezel_chamfer_m"])
        aperture = float(h["aperture_radius_m"])
        bezel_back = head["front"] - float(h["bezel_depth_m"])
        im.revolve(
            bezel,
            [
                (bezel_back, float(h["housing_radius_m"])),
                (bezel_back, float(h["bezel_radius_m"])),
                (head["front"] - chamfer, float(h["bezel_radius_m"])),
                (head["front"], float(h["bezel_radius_m"]) - chamfer),
                (head["front"], aperture + chamfer),
                (head["front"] - chamfer, aperture),
                (head["glass_back"], aperture),
            ],
            origin=centre,
            axis=beam,
            segments=segments,
        )
        ext.add(tilt, "Bezel", bezel)
        glass = im.MeshBuilder("FloodGlass")
        glass_r = aperture - 0.0002
        im.revolve(glass, [(head["glass_back"], 0.0), (head["glass_back"], glass_r), (head["glass_front"], glass_r), (head["glass_front"], 0.0)], origin=centre, axis=beam, segments=segments)
        ext.add(tilt, "Glass", glass)
        # paraboloid reflector between the LED throat and the cover glass
        throat_r = float(h["reflector_throat_radius_m"])
        mouth_y, mouth_r = head["glass_back"] - 0.0005, aperture - 0.0003
        k = (mouth_y - head["throat"]) / (mouth_r**2 - throat_r**2)
        profile = [(head["throat"] + k * (r * r - throat_r * throat_r), r) for r in np.linspace(throat_r, mouth_r, 7)]
        reflector = im.MeshBuilder("FloodReflector")
        faceted_reflector(reflector, profile, origin=centre, axis=beam, facets=int(h["reflector_facets"]))
        ext.add(tilt, "Reflector", reflector)
        board = im.MeshBuilder("DarkAnodised")
        im.cylinder(board, origin=centre + beam * (head["throat"] - float(e["board_thickness_m"])), axis=beam, length=float(e["board_thickness_m"]), radius=float(e["board_radius_m"]), segments=32)
        ext.add(tilt, "Board", board)
        packages = im.MeshBuilder("RadiatorPlate")
        emitters = im.MeshBuilder("FloodEmitter")
        ring = float(e["ring_radius_m"])
        count = int(e["ring_count"])
        offsets = [np.zeros(3)] + [np.array([ring * math.cos(math.tau * i / count), 0.0, ring * math.sin(math.tau * i / count)]) for i in range(count)]
        ph, pz = float(e["package_half_m"]), float(e["package_height_m"])
        dome = float(e["dome_radius_m"])
        for offset in offsets:
            seat = centre + beam * head["throat"] + offset
            im.box(packages, seat - np.array([ph, 0.0, ph]), seat + np.array([ph, pz, ph]), bevel=pz * 0.3)
            arc = [(dome * math.sin(t), dome * math.cos(t)) for t in np.linspace(0.0, math.pi / 2, 7)]
            im.revolve(emitters, arc, origin=seat + beam * pz, axis=beam, segments=16, cap_start=True)
        ext.add(tilt, "Packages", packages)
        ext.add(tilt, "Emitters", emitters)
        gland = im.MeshBuilder("HarnessBlack")
        im.cylinder(gland, origin=centre + beam * head["gland_end"], axis=beam, length=head["rear"] - head["gland_end"], radius=float(h["gland_radius_m"]), segments=24)
        ext.add(tilt, "Gland", gland)
        # panning fork: crossbar under the head's swept sphere, cheeks to the trunnion hubs, turntable toward the cap
        cheek_in = head["radial_extent"] + float(yoke["cheek_gap_m"])
        cheek_out = cheek_in + float(yoke["cheek_thickness_m"])
        half_w = float(yoke["cheek_width_m"]) / 2
        hub_r = float(yoke["hub_radius_m"])
        fork = im.MeshBuilder("BrushedAluminium")
        zb = sorted((stack["crossbar_near"], stack["crossbar_far"]))
        im.box(fork, [x_c - cheek_out, -half_w, zb[0]], [x_c + cheek_out, half_w, zb[1]], bevel=0.002)
        zc = sorted((stack["crossbar_far"], z_c + s * hub_r))
        for cs in (-1.0, 1.0):
            xs = sorted((x_c + cs * cheek_in, x_c + cs * cheek_out))
            im.box(fork, [xs[0], -half_w, zc[0]], [xs[1], half_w, zc[1]], bevel=0.002)
        ext.add(pan, "Fork", fork)
        hubs = im.MeshBuilder("Titanium")
        bolts = im.MeshBuilder("GoldAnodised")
        for cs in (-1.0, 1.0):
            face = np.array([x_c + cs * cheek_out, 0.0, z_c])
            im.cylinder(hubs, origin=face, axis=[cs, 0.0, 0.0], length=float(yoke["hub_thickness_m"]), radius=hub_r, segments=32)
            im.hex_prism(bolts, centre=face + np.array([cs * float(yoke["hub_thickness_m"]), 0.0, 0.0]), normal=np.array([cs, 0.0, 0.0]), radius=float(yoke["hub_bolt_radius_m"]), height=HUB_BOLT_HEIGHT_M)
        ext.add(pan, "Hubs", hubs)
        ext.add(pan, "HubBolts", bolts)
        turntable = im.MeshBuilder("Titanium")
        im.cylinder(turntable, origin=np.array([x_c, 0.0, stack["crossbar_far"]]), axis=[0.0, 0.0, -s], length=float(base["turntable_thickness_m"]), radius=float(base["turntable_radius_m"]), segments=48)
        ext.add(pan, "Turntable", turntable)
        # fixed base: bracket plate on the cap, bearing drum up to the turntable, gold bolts along the plate ends
        plate = im.MeshBuilder("BrushedAluminium")
        px, py = (float(v) for v in base["plate_half_extent_m"])
        zp = sorted((lamp["cap_plane_z_m"], stack["plate_top"]))
        im.box(plate, [x_c - px, -py, zp[0]], [x_c + px, py, zp[1]], bevel=0.002)
        ext.add(fixed, "Plate", plate)
        drum = im.MeshBuilder("DarkAnodised")
        im.cylinder(drum, origin=np.array([x_c, 0.0, stack["plate_top"]]), axis=[0.0, 0.0, s], length=abs(stack["drum_end"] - stack["plate_top"]), radius=float(base["drum_radius_m"]), segments=48)
        ext.add(fixed, "Drum", drum)
        base_bolts = im.MeshBuilder("GoldAnodised")
        per_end = int(base["bolt_count"]) // 2
        bolt_r = float(base["bolt_radius_m"])
        for cs in (-1.0, 1.0):
            for j in range(per_end):
                y = -py + 2 * bolt_r + j * (2 * py - 4 * bolt_r) / max(1, per_end - 1)
                im.hex_prism(base_bolts, centre=np.array([x_c + cs * (px - 2 * bolt_r), y, stack["plate_top"]]), normal=np.array([0.0, 0.0, s]), radius=bolt_r, height=0.002)
        ext.add(fixed, "Bolts", base_bolts)


def floodlight_centres(design: dict[str, Any], sk: Skeleton) -> dict[str, dict[str, Any]]:
    """Body-frame light positions, gimbal centres and beam axes of the four lamps at rest, for the light sources, the gimbals and the engineering lumps."""
    head = floodlight_head(design)
    result = {}
    for name, lamp in floodlight_layout(design, sk).items():
        centre = lamp["gimbal_centre_body_m"]
        result[name] = {
            **lamp,
            "lens_centre_body_m": [centre[0], float(head["light_y"]), centre[2]],
            "housing_centre_body_m": list(centre),
            "beam_axis_body": [0.0, 1.0, 0.0],
            "sweep_radius_m": float(head["sweep_radius"]),
        }
    return result


def wing_hinges(design: dict[str, Any], sk: Skeleton) -> dict[str, dict[str, Any]]:
    """Body-frame hinge of each solar wing: the vertical axis off the outboard covers, the Sun-tracking authority either way, and the closed angle a quarter turn aft."""
    track = float(value(design, "solar_wing", "drive_limit_rad"))
    stow_angle = float(value(design, "solar_wing", "stow_angle_rad"))
    result = {}
    for side in ("Left", "Right"):
        line = wing_hinge_line(design, sk, side)
        # rotating the outboard leaf about +Z toward body -Y is positive for the left wing and negative for the right
        stow = -line["out_sign"] * stow_angle
        result[side] = {
            "prim": f"{side}ArmPivot/Arm/SolarWing",
            "hinge_body_m": line["axis_body_m"],
            "axis_body": [0.0, 0.0, 1.0],
            "op": "xformOp:rotateZ:drive",
            "limit_rad": track,
            "stow_rad": float(stow),
            "limits_rad": [float(min(-track, stow)), float(max(track, stow))],
            "rest_normal_body": [0.0, 1.0, 0.0],
            "half_length_m": line["half_length_m"],
            "barrel_radius_m": line["barrel_radius_m"],
            "bracket_bands_m": line["bracket_bands_m"],
        }
    return result


def envelope_growth(design: dict[str, Any], sk: Skeleton) -> tuple[np.ndarray, np.ndarray]:
    """How far the declared vehicle envelope extends past the source envelope: the rear arrays behind the bus (minus Y) and the lamp keep volumes past both arm ends (Z), measured from the cover plates the lamps stand on."""
    rear = design["rear_arrays"]
    # rear: standoff, panel, cell relief and busbar relief (the substrate skin sits inside the cell relief)
    behind = float(rear["standoff_m"]) + float(rear["thickness_m"]) + float(rear["cell_relief_m"]) + 0.0003
    flood = design["floodlights"]
    reach = float(flood["gimbal_height_m"]) + float(flood["keep_radius_m"]) + float(flood["keep_lip_m"])
    lamps = floodlight_layout(design, sk).values()
    root_lo, root_hi = sk.root_bounds
    # ends: from the cap plane through the gimbal centre height to the keep radius and its lip
    above = max(lamp["cap_plane_z_m"] + reach for lamp in lamps if lamp["sign"] > 0) - float(root_hi[2])
    below = float(root_lo[2]) - min(lamp["cap_plane_z_m"] - reach for lamp in lamps if lamp["sign"] < 0)
    return np.array([0.0, behind, max(below, 0.0)]), np.array([0.0, 0.0, max(above, 0.0)])


def build_exterior(sk: Skeleton, design: dict[str, Any]) -> tuple[Exterior, dict[str, Any]]:
    """Generate every exterior mesh in the body frame from the skeleton bounds and the design spec."""
    ext = Exterior()
    counts: dict[str, Any] = {"bus": build_bus(ext, sk, design)}
    for side in ("Left", "Right"):
        counts[side.lower() + "_arm"] = build_arm(ext, sk, design, side)
        alo, ahi = sk.get(f"{side}ArmPivot/Arm/Structure")
        build_floodlights(ext, sk, design, side, alo, ahi)
    counts["rear_arrays"] = build_rear_arrays(ext, sk, design)
    counts["floodlights"] = int(design["floodlights"]["count"])
    counts["meshes"] = len(ext.meshes)
    counts["triangles"] = ext.triangles()
    return ext, counts


def author_articulation(stage: Usd.Stage, root: str, relative: str, *, name: str, pivot_body, axis_body, limits_rad, rest_rad: float = 0.0, extra: dict[str, float] | None = None) -> dict[str, Any]:
    """Give one prim a driven rotation about a body-frame axis through a body-frame pivot (translate to the pivot, rotate, translate back), with the op, its sign in the parent frame and the body-convention limits recorded on the prim for the runtime."""
    prim = stage.GetPrimAtPath(f"{root}/{relative}")
    if not prim:
        raise ValueError(f"articulated prim missing: {relative}")
    if prim.GetTypeName() != "Xform":
        # a typeless source group is not Xformable, so ops authored on it compose no transform (the v4 wings never moved on screen)
        prim.SetTypeName("Xform")
    xform = UsdGeom.Xformable(prim)
    if xform.GetOrderedXformOps():
        raise ValueError(f"articulated prim already carries transform ops: {relative}")
    parent_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim.GetParent())
    rotation = np.array(parent_world)[:3, :3]
    # row vectors: v_world = v_local @ rotation, so a body axis reads v_body @ rotation^-1 in the parent frame
    local_axis = np.asarray(axis_body, dtype=float) @ np.linalg.inv(rotation)
    index = int(np.argmax(np.abs(local_axis)))
    if not np.isclose(abs(local_axis[index]), 1.0, atol=1e-9):
        raise ValueError(f"articulation axis {axis_body} of {relative} is not a cardinal axis of its parent frame ({local_axis.round(9).tolist()})")
    sign = float(np.sign(local_axis[index]))
    pivot_local = Gf.Matrix4d(parent_world).GetInverse().Transform(Gf.Vec3d(*[float(v) for v in pivot_body]))
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pivot").Set(Gf.Vec3d(pivot_local))
    add = (xform.AddRotateXOp, xform.AddRotateYOp, xform.AddRotateZOp)[index]
    op = add(UsdGeom.XformOp.PrecisionDouble, name)
    op.Set(sign * math.degrees(rest_rad))
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "pivot", isInverseOp=True)
    lo, hi = (float(v) for v in limits_rad)
    if not lo <= rest_rad <= hi:
        raise ValueError(f"articulation {relative} rests outside its limits")
    prim.CreateAttribute("inspector:articulation", Sdf.ValueTypeNames.Token).Set(name)
    prim.CreateAttribute("inspector:driveOp", Sdf.ValueTypeNames.Token).Set(op.GetOpName())
    prim.CreateAttribute("inspector:driveSign", Sdf.ValueTypeNames.Double).Set(sign)
    prim.CreateAttribute("inspector:driveAxisBody", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in axis_body]))
    prim.CreateAttribute("inspector:pivotBodyM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in pivot_body]))
    prim.CreateAttribute("inspector:driveLimitsRad", Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(lo, hi))
    prim.CreateAttribute("inspector:restRad", Sdf.ValueTypeNames.Double).Set(float(rest_rad))
    for key, number in (extra or {}).items():
        prim.CreateAttribute(f"inspector:{key}", Sdf.ValueTypeNames.Double).Set(float(number))
    return {
        "prim": relative,
        "articulation": name,
        "op": op.GetOpName(),
        "sign_in_parent": sign,
        "axis_body": [float(v) for v in axis_body],
        "pivot_body_m": [float(v) for v in pivot_body],
        "limits_rad": [lo, hi],
        "rest_rad": float(rest_rad),
        **{key: float(number) for key, number in (extra or {}).items()},
    }


def author_articulations(stage: Usd.Stage, root: str, design: dict[str, Any], hinges: dict[str, dict[str, Any]], lamps: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Author the two wing drives and the four lamp gimbals (pan, then tilt carried by the pan fork) on the rebuilt stage."""
    flood = design["floodlights"]
    pan_limits = [math.radians(float(v)) for v in flood["pan_limit_deg"]]
    tilt_limits = [math.radians(float(v)) for v in flood["tilt_limit_deg"]]
    records = []
    for hinge in hinges.values():
        records.append(
            author_articulation(
                stage, root, hinge["prim"], name="drive", pivot_body=hinge["hinge_body_m"], axis_body=hinge["axis_body"], limits_rad=hinge["limits_rad"],
                extra={"trackLimitRad": hinge["limit_rad"], "stowRad": hinge["stow_rad"]},
            )
        )
    for lamp in lamps.values():
        records.append(author_articulation(stage, root, lamp["pan_prim"], name="pan", pivot_body=lamp["gimbal_centre_body_m"], axis_body=[0.0, 0.0, 1.0], limits_rad=pan_limits))
        records.append(author_articulation(stage, root, lamp["tilt_prim"], name="tilt", pivot_body=lamp["gimbal_centre_body_m"], axis_body=[1.0, 0.0, 0.0], limits_rad=tilt_limits))
    return records


def face_bounds(stage: Usd.Stage, prims: list[Usd.Prim]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """World axis-aligned bounds of every polygon of the given meshes, with the owning mesh of each polygon."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    lows, highs, owners, names = [], [], [], []
    for number, prim in enumerate(prims):
        mesh = UsdGeom.Mesh(prim)
        matrix = np.array(cache.GetLocalToWorldTransform(prim))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ matrix[:3, :3] + matrix[3, :3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        corners = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())]
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        lows.append(np.minimum.reduceat(corners, starts, axis=0))
        highs.append(np.maximum.reduceat(corners, starts, axis=0))
        owners.append(np.full(len(counts), number))
        names.append(str(prim.GetPath()))
    if not lows:
        return np.zeros((0, 3)), np.zeros((0, 3)), names, np.zeros(0, dtype=int)
    return np.concatenate(lows), np.concatenate(highs), names, np.concatenate(owners)


def box_hits(xp: Any, centre, axes, half, lows, highs, margin: float):
    """Separating-axis test of one oriented box against many axis-aligned boxes grown by the margin; true where they overlap."""
    a = xp.asarray(axes, dtype=xp.float64)
    ea = xp.asarray(half, dtype=xp.float64)
    lo, hi = xp.asarray(lows, dtype=xp.float64), xp.asarray(highs, dtype=xp.float64)
    b = (lo + hi) / 2
    eb = (hi - lo) / 2 + margin
    t = b - xp.asarray(centre, dtype=xp.float64)
    identity = xp.eye(3, dtype=xp.float64)
    candidates = [a[:, i] for i in range(3)] + [identity[j] for j in range(3)] + [xp.cross(a[:, i], identity[j]) for i in range(3) for j in range(3)]
    overlap = xp.ones(len(b), dtype=bool)
    for axis in candidates:
        norm = float(xp.linalg.norm(axis))
        if norm < 1e-12:
            continue
        axis = axis / norm
        reach_a = xp.sum(ea * xp.abs(a.T @ axis))
        reach_b = eb @ xp.abs(axis)
        overlap &= xp.abs(t @ axis) <= reach_a + reach_b
    return overlap


def articulation_clearance(stage: Usd.Stage, root: str, design: dict[str, Any], hinges: dict[str, dict[str, Any]], lamps: dict[str, dict[str, Any]], *, xp: Any = np, margin: float, step_rad: float) -> dict[str, Any]:
    """Refuse a wing or lamp that can touch the vehicle anywhere in its travel: each wing's rotating parts as oriented boxes swept over the full drive range against every fixed polygon of its arm, each lamp head's swept sphere against its fork, crossbar and keep volume, and each lamp's panning cylinder against every fixed polygon, the wing sweeps and the other lamps, with its base inside the cover plate it bolts to."""
    report: dict[str, Any] = {"margin_m": margin, "step_rad": step_rad, "wings": {}, "lamps": {}}
    for side, hinge in hinges.items():
        arm = stage.GetPrimAtPath(f"{root}/{side}ArmPivot")
        wing_path = f"{root}/{hinge['prim']}"
        mount_path = f"{root}/{side}ArmPivot/Arm/SolarWingMount"
        meshes = [p for p in Usd.PrimRange(arm) if p.IsA(UsdGeom.Mesh)]
        fixed = [p for p in meshes if not str(p.GetPath()).startswith((wing_path + "/", mount_path + "/"))]
        # knuckles and pin are coaxial cylinders, so their swept volume is their rest volume; every other wing part swings
        coaxial = [p for p in meshes if str(p.GetPath()).startswith(wing_path + "/") and p.GetName() in ("Knuckles", "HingePin")]
        swinging = [p for p in meshes if str(p.GetPath()).startswith(wing_path + "/") and p.GetName() not in ("Knuckles", "HingePin")]
        lows, highs, names, owners = face_bounds(stage, fixed)
        axis_point = np.asarray(hinge["hinge_body_m"], dtype=float)
        lo, hi = hinge["limits_rad"]
        angles = np.unique(np.r_[np.arange(lo, hi, step_rad), hi, 0.0, hinge["stow_rad"]])
        hits = []
        for prim in swinging + coaxial:
            plo, phi, _, _ = face_bounds(stage, [prim])
            rest_lo, rest_hi = plo.min(axis=0), phi.max(axis=0)
            centre0, half = (rest_lo + rest_hi) / 2, (rest_hi - rest_lo) / 2
            for angle in angles if prim in swinging else [0.0]:
                c, s = math.cos(angle), math.sin(angle)
                turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                centre = axis_point + turn @ (centre0 - axis_point)
                overlap = box_hits(xp, centre, turn, half, lows, highs, margin)
                found = np.flatnonzero(xp.asnumpy(overlap) if xp is not np else overlap)
                if found.size:
                    hits.append({"part": prim.GetName(), "angle_deg": math.degrees(angle), "fixed": sorted({names[owners[i]].removeprefix(root + "/") for i in found[:20]})})
                    break
        report["wings"][side] = {"angles": len(angles), "range_deg": [math.degrees(lo), math.degrees(hi)], "stow_deg": math.degrees(hinge["stow_rad"]), "fixed_polygons": int(len(lows)), "parts": len(swinging) + len(coaxial), "hits": hits}
    flood = design["floodlights"]
    head = floodlight_head(design)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    def vertices(path):
        rows = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.IsA(UsdGeom.Mesh):
                matrix = np.array(cache.GetLocalToWorldTransform(prim))
                rows.append(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float) @ matrix[:3, :3] + matrix[3, :3])
        return np.concatenate(rows)

    keep = float(flood["keep_radius_m"]) + float(flood["keep_lip_m"])
    design_radius = floodlight_pan_radius(design)
    lamp_prefixes = tuple(f"{root}/{lamp['group']}/" for lamp in lamps.values())
    wing_prefixes = tuple(f"{root}/{hinge['prim']}/" for hinge in hinges.values())
    everything = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Mesh)]
    fixed_lo, fixed_hi, fixed_names, fixed_owners = face_bounds(stage, [p for p in everything if not str(p.GetPath()).startswith(lamp_prefixes + wing_prefixes)])
    # a wing turns about its vertical hinge line, so it stays inside its rest height slab and within its farthest point's radius of the hinge
    slabs = []
    for side, hinge in hinges.items():
        points = vertices(f"{root}/{hinge['prim']}")
        axis_point = np.asarray(hinge["hinge_body_m"], dtype=float)
        slabs.append({"side": side, "z": (float(points[:, 2].min()), float(points[:, 2].max())), "axis_xy": axis_point[:2], "reach": float(np.hypot(points[:, 0] - axis_point[0], points[:, 1] - axis_point[1]).max())})
    cylinders = {}
    for name, lamp in lamps.items():
        centre = np.asarray(lamp["gimbal_centre_body_m"], dtype=float)
        s = lamp["sign"]
        head_points = vertices(f"{root}/{lamp['tilt_prim']}") - centre
        tilt_path = f"{root}/{lamp['tilt_prim']}"
        pan_points = np.concatenate([vertices(str(child.GetPath())) for child in stage.GetPrimAtPath(f"{root}/{lamp['pan_prim']}").GetChildren() if child.GetPath() != tilt_path]) - centre
        base_points = vertices(f"{root}/{lamp['group']}/Base") - centre
        sweep = float(np.linalg.norm(head_points, axis=1).max())
        stack = floodlight_stack(design, lamp)
        cheek_in = head["radial_extent"] + float(flood["yoke"]["cheek_gap_m"])
        # a pan turns the fork and any tilted head about the pan axis: the head reaches no farther than its sweep radius, the fork its horizontal radius
        pan_radius = max(sweep, float(np.hypot(pan_points[:, 0], pan_points[:, 1]).max()))
        z_span = (float(centre[2] + min(pan_points[:, 2].min(), -sweep)), float(centre[2] + max(pan_points[:, 2].max(), sweep)))
        cylinders[name] = {"axis_xy": centre[:2], "radius": pan_radius, "z": z_span}
        (slo, shi), plate_lo, plate_hi = lamp["support_xy_m"], base_points.min(axis=0) + centre, base_points.max(axis=0) + centre
        support_margin = float(min(plate_lo[0] - slo[0], plate_lo[1] - slo[1], shi[0] - plate_hi[0], shi[1] - plate_hi[1]))
        # the panning parts against every fixed polygon: the distance from the pan axis to each polygon box across X and Y where their heights overlap
        dx = np.maximum(np.maximum(fixed_lo[:, 0] - centre[0], centre[0] - fixed_hi[:, 0]), 0.0)
        dy = np.maximum(np.maximum(fixed_lo[:, 1] - centre[1], centre[1] - fixed_hi[:, 1]), 0.0)
        across = np.hypot(dx, dy) - pan_radius
        above = np.maximum(np.maximum(fixed_lo[:, 2] - z_span[1], z_span[0] - fixed_hi[:, 2]), 0.0)
        # the gap from the swept cylinder to each polygon box: across the pan axis where their heights overlap, otherwise diagonally past its end
        gap = np.where(above > 0.0, np.hypot(np.maximum(across, 0.0), above), across)
        swept_hits = sorted({fixed_names[fixed_owners[i]].removeprefix(root + "/") for i in np.flatnonzero(gap < margin)[:40]})
        # the fixed base against the fixed polygons standing proud of the cap plane it bolts to
        proud = s * ((fixed_hi[:, 2] if s > 0 else fixed_lo[:, 2]) - lamp["cap_plane_z_m"]) > 1e-6
        base_hit = proud & np.all(fixed_lo <= plate_hi, axis=1) & np.all(fixed_hi >= plate_lo, axis=1)
        base_hits = sorted({fixed_names[fixed_owners[i]].removeprefix(root + "/") for i in np.flatnonzero(base_hit)[:40]})
        wing_hits = [slab["side"] for slab in slabs if slab["z"][0] - margin <= z_span[1] and slab["z"][1] + margin >= z_span[0] and np.linalg.norm(slab["axis_xy"] - centre[:2]) <= slab["reach"] + pan_radius + margin]
        rows = {
            "head_sweep_radius_m": sweep,
            "keep_radius_m": keep,
            "cheek_clearance_m": cheek_in - float(np.abs(head_points[:, 0]).max()),
            "crossbar_clearance_m": abs(stack["crossbar_near"] - centre[2]) - sweep,
            "pan_radius_m": pan_radius,
            "design_pan_radius_m": design_radius,
            "swept_z_m": list(z_span),
            "swept_clearance_m": float(gap.min()),
            "support_margin_m": support_margin,
            "cap_clearance_m": float(min((s * (pan_points[:, 2] + centre[2] - lamp["cap_plane_z_m"])).min(), s * (centre[2] - lamp["cap_plane_z_m"]) - sweep, (s * (base_points[:, 2] + centre[2] - lamp["cap_plane_z_m"])).min())),
        }
        failures = []
        if sweep > keep:
            failures.append(f"head sweeps {sweep:.5f} m past its {keep:.5f} m keep volume")
        if rows["cheek_clearance_m"] < margin:
            failures.append(f"head clears its fork cheeks by {rows['cheek_clearance_m']:.5f} m, under the {margin} m margin")
        if rows["crossbar_clearance_m"] < margin:
            failures.append(f"head clears its crossbar by {rows['crossbar_clearance_m']:.5f} m, under the {margin} m margin")
        if pan_radius > design_radius + 1e-6:
            failures.append(f"panning lamp reaches {pan_radius:.5f} m, past the {design_radius:.5f} m design radius the axial exhaust exits are placed outside")
        if support_margin < 0:
            failures.append(f"base plate overhangs its cover plate by {-support_margin:.5f} m")
        if swept_hits:
            failures.append(f"panning lamp comes within {margin} m of {swept_hits[:6]}")
        if base_hits:
            failures.append(f"base touches {base_hits[:6]}")
        if wing_hits:
            failures.append(f"panning lamp can meet the {wing_hits} wing sweep")
        # the base underside lies on the cap plane, and the stage stores points at float32 precision
        if rows["cap_clearance_m"] < -float(design["skeleton"]["bounds_tolerance_m"]):
            failures.append(f"lamp crosses its cap plane by {-rows['cap_clearance_m']:.3e} m")
        rows["failures"] = failures
        report["lamps"][name] = rows
    names = sorted(cylinders)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ca, cb = cylinders[a], cylinders[b]
            if ca["z"][0] - margin <= cb["z"][1] and cb["z"][0] - margin <= ca["z"][1] and np.linalg.norm(ca["axis_xy"] - cb["axis_xy"]) <= ca["radius"] + cb["radius"] + margin:
                report["lamps"][a]["failures"].append(f"panning lamp can meet {b}")
    report["lamp_cylinders"] = {name: {"axis_xy_m": c["axis_xy"].tolist(), "radius_m": c["radius"], "z_m": list(c["z"])} for name, c in cylinders.items()}
    problems = [f"{side} wing {hit['part']} at {hit['angle_deg']:.1f} deg touches {hit['fixed']}" for side, row in report["wings"].items() for hit in row["hits"]]
    problems += [f"{name}: {text}" for name, row in report["lamps"].items() for text in row["failures"]]
    report["passed"] = not problems
    if problems:
        raise ValueError(f"articulation travel is not clear: {problems[:8]}")
    return report


def cylinder_boundary(axis_xy, radius: float, z_span, spacing: float) -> np.ndarray:
    """Points on the side wall and both end discs of an upright cylinder, no farther apart than the spacing."""
    levels = np.linspace(z_span[0], z_span[1], max(2, int(math.ceil((z_span[1] - z_span[0]) / spacing)) + 1))
    count = max(8, int(math.ceil(math.tau * radius / spacing)))
    theta = np.linspace(0.0, math.tau, count, endpoint=False)
    ring = np.stack([axis_xy[0] + radius * np.cos(theta), axis_xy[1] + radius * np.sin(theta)], axis=1)
    rows = [np.column_stack([np.tile(ring, (len(levels), 1)), np.repeat(levels, count)])]
    for z in z_span:
        for r in np.linspace(0.0, radius, max(2, int(math.ceil(radius / spacing)) + 1)):
            n = max(1, int(math.ceil(math.tau * r / spacing)))
            t = np.linspace(0.0, math.tau, n, endpoint=False)
            rows.append(np.column_stack([axis_xy[0] + r * np.cos(t), axis_xy[1] + r * np.sin(t), np.full(n, z)]))
    return np.concatenate(rows)


def plume_clearance(stage: Usd.Stage, root: str, thrusters: list[dict[str, Any]], half_angle_rad: float, lamps: dict[str, dict[str, Any]], cylinders: dict[str, dict[str, Any]], hinges: dict[str, dict[str, Any]], *, xp: Any = np, step_rad: float, spacing: float, chunk: int, strict: set[str]) -> dict[str, Any]:
    """Where each thruster's exclusion cone reaches the vehicle: every rest-pose vertex outside the lamps and wings, each wing's vertices over its whole drive range, and each lamp's panning swept cylinder; points behind a nozzle's exit plane are its own. A cone reaching a lamp, or any reach of a strict thruster, is a problem; the other thrusters' reaches are findings."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    lamp_prefixes = tuple(f"{root}/{lamp['group']}/" for lamp in lamps.values())
    wing_prefixes = {side: f"{root}/{hinge['prim']}/" for side, hinge in hinges.items()}
    groups: dict[str, list[np.ndarray]] = {"rest": [], **{side: [] for side in wing_prefixes}}
    owners: list[str] = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if path.startswith(lamp_prefixes):
            continue
        matrix = np.array(cache.GetLocalToWorldTransform(prim))
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float) @ matrix[:3, :3] + matrix[3, :3]
        side = next((s for s, prefix in wing_prefixes.items() if path.startswith(prefix)), "rest")
        groups[side].append(points)
        if side == "rest":
            owners.extend([path.removeprefix(root + "/")] * len(points))
    apex = xp.asarray(np.array([t["position_body_m"] for t in thrusters], dtype=float))
    axes = np.array([t["exhaust_direction_body"] for t in thrusters], dtype=float)
    axes = xp.asarray(axes / np.linalg.norm(axes, axis=1, keepdims=True))
    tan_half = math.tan(half_angle_rad)
    # the nozzle lip lies on the exit plane at float32 precision; anything past this is in front of it
    ahead = 1e-4

    def host(a):
        return xp.asnumpy(a) if xp is not np else a

    def inside(points):
        """Per point and thruster: inside the exclusion cone, and the angular margin outside it for points ahead of the exit plane."""
        hits, margins = [], []
        for start in range(0, len(points), chunk):
            p = xp.asarray(points[start : start + chunk], dtype=xp.float64)
            along = p @ axes.T - xp.sum(apex * axes, axis=1)
            square = xp.sum(p * p, axis=1)[:, None] - 2.0 * (p @ apex.T) + xp.sum(apex * apex, axis=1)[None, :]
            perp = xp.sqrt(xp.maximum(square - along * along, 0.0))
            angle = xp.arctan2(perp, xp.maximum(along, 1e-12))
            hits.append(host((along > ahead) & (perp <= along * tan_half)))
            margins.append(host(xp.where(along > ahead, angle - half_angle_rad, xp.inf)))
        return np.concatenate(hits), np.concatenate(margins)

    rows = {t["name"]: {"rest_hits": [], "wing_hits": [], "lamp_hits": []} for t in thrusters}
    rest = np.concatenate(groups["rest"])
    hit, _ = inside(rest)
    for j, t in enumerate(thrusters):
        rows[t["name"]]["rest_hits"] = sorted({owners[i] for i in np.flatnonzero(hit[:, j])})[:12]
    for side, parts in groups.items():
        if side == "rest" or not parts:
            continue
        hinge = hinges[side]
        points = np.concatenate(parts)
        pivot = np.asarray(hinge["hinge_body_m"], dtype=float)
        lo, hi = hinge["limits_rad"]
        for angle in np.unique(np.r_[np.arange(lo, hi, step_rad), hi, 0.0, hinge["stow_rad"]]):
            c, s = math.cos(angle), math.sin(angle)
            turned = points - pivot
            turned = np.column_stack([c * turned[:, 0] - s * turned[:, 1], s * turned[:, 0] + c * turned[:, 1], turned[:, 2]]) + pivot
            found = inside(turned)[0].any(axis=0)
            for j in np.flatnonzero(found):
                wing = rows[thrusters[j]["name"]]["wing_hits"]
                if not wing or wing[-1]["side"] != side:
                    wing.append({"side": side, "angle_deg": math.degrees(angle)})
    lamp_margins = {}
    for name, cyl in cylinders.items():
        samples = cylinder_boundary(np.asarray(cyl["axis_xy_m"], dtype=float), float(cyl["radius_m"]), cyl["z_m"], spacing)
        hit, margin = inside(samples)
        faced = np.isfinite(margin)
        if not faced.any():
            raise ValueError(f"no thruster exit faces lamp {name}; its angular margin is undefined")
        nearest = int(np.argmin(np.where(faced, margin, np.inf).min(axis=0)))
        lamp_margins[name] = {"samples": int(len(samples)), "minimum_angular_margin_deg": float(np.degrees(margin[faced].min())), "nearest_thruster": thrusters[nearest]["name"]}
        for j in np.flatnonzero(hit.any(axis=0)):
            rows[thrusters[j]["name"]]["lamp_hits"].append(name)
    problems = [f"{name}: {kind} {row[kind][:4]}" for name, row in rows.items() for kind in ("rest_hits", "wing_hits", "lamp_hits") if row[kind] and (kind == "lamp_hits" or name in strict)]
    findings = [f"{name}: {kind} {row[kind][:4]}" for name, row in rows.items() for kind in ("rest_hits", "wing_hits") if row[kind] and name not in strict]
    return {"half_angle_deg": math.degrees(half_angle_rad), "thrusters": rows, "lamps": lamp_margins, "sample_spacing_m": spacing, "rest_vertices": int(len(rest)), "strict": sorted(strict), "problems": problems, "findings": findings, "passed": not problems}


def author(stage: Usd.Stage, root: str, ext: Exterior) -> list[str]:
    """Write every collected mesh under the vehicle root, expressing body-frame points in each parent's local frame."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    written = []
    for parent_rel, name, builder in ext.meshes:
        parent_path = f"{root}/{parent_rel}"
        prim = stage.GetPrimAtPath(parent_path)
        if not prim:
            # define intermediate group prims as plain Xforms with identity transforms
            parts = parent_rel.split("/")
            for k in range(1, len(parts) + 1):
                p = f"{root}/" + "/".join(parts[:k])
                if not stage.GetPrimAtPath(p):
                    UsdGeom.Xform.Define(stage, p)
            prim = stage.GetPrimAtPath(parent_path)
        world = cache.GetLocalToWorldTransform(prim)
        mesh_path = f"{parent_path}/{name}"
        existing = stage.GetPrimAtPath(mesh_path)
        if existing:
            if existing.IsA(UsdGeom.Gprim):
                raise ValueError(f"mesh path already exists: {mesh_path}")
            # a source group prim of the same name: nest the mesh inside it
            world = cache.GetLocalToWorldTransform(existing)
            mesh_path = f"{mesh_path}/{name}Mesh"
            if stage.GetPrimAtPath(mesh_path):
                raise ValueError(f"mesh path already exists: {mesh_path}")
        mesh = builder.to_usd(stage, mesh_path, parent_world=Gf.Matrix4d(world))
        extra = ext.attributes.get(f"{parent_rel}/{name}", {})
        if extra and mesh_path != f"{parent_path}/{name}":
            raise ValueError(f"attributed mesh {parent_rel}/{name} landed at {mesh_path}; its consumers select the declared path")
        for key, number in extra.items():
            if isinstance(number, (list, tuple)):
                mesh.GetPrim().CreateAttribute(f"inspector:{key}", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in number]))
            else:
                mesh.GetPrim().CreateAttribute(f"inspector:{key}", Sdf.ValueTypeNames.Double).Set(float(number))
        written.append(mesh_path)
    return written
