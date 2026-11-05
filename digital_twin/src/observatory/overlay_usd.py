"""Orbit paths as rendered scene geometry: every path is a camera-facing ribbon whose centre line is the prepared path, fixed between geometry updates, held at a constant pixel width and a constant display level through the camera exposure.

The renderer shades BasisCurves with its own curve material and ignored the bound emissive surface (every path rendered white under the dark-sky camera, session 1e968084), so the ribbon is a mesh, which takes the bound UsdPreviewSurface like every other observatory mesh. The surface emits from its front face only, so every quad is wound towards the camera, and the emission is the linear palette colour scaled to display as itself through the camera exposure.

A mesh whose points change every frame costs the renderer about 13 ms per frame whatever its vertex count (session 878c07bb coasting a week a second: 35 fps rewriting 9278 path vertices a frame, 65 fps with them still, 47 fps rewriting every fifth frame). So the paths of one reference frame share one mesh, held in that frame about a fixed anchor and placed by a single transform each frame; its points are rewritten, to face the camera again, only when the eye has moved by a set fraction of its distance to the nearest path vertex. The renderer takes a mesh's new points and its new transform in different frames, so a facing changes only the points and the anchor moves only when float32 precision near the eye needs it (session 49d433ed: re-anchoring at every facing shifted the paths a pixel for one frame, 47 flips in 40 s). The open end of a traveled path, from its last sample to the body where it is drawn this frame, is a short segment in one small mesh that follows every frame. Each path owns a slot of fixed capacity, so a growing path changes points, not topology, until it outgrows its slot, and each colour binds its material through a face subset.
"""

import hashlib
import json
import time

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from .common import knob

ROOT = "/World/ObservatoryAnnotations/OrbitPaths"
TIPS = f"{ROOT}/Tips"
LOOKS = "/World/ObservatoryAnnotations/Looks"


def packed_rgba(color):
    """omni.ui packs a colour as ABGR in one integer."""
    value = int(color)
    return tuple(((value >> shift) & 255) / 255.0 for shift in (0, 8, 16, 24))


def decimate(points, limit):
    """Every stride-th sample from the first, with the last kept, the stride the smallest power of two that fits the limit: a growing path keeps every vertex it had until its stride doubles, and the same input always yields the same vertices whatever the camera does."""
    if len(points) <= limit:
        return points
    # a uniform spread over the whole length moved every vertex of a traveled path each time it grew a sample, so its loops changed shape frame to frame
    stride = 1 << int(np.ceil(np.log2((len(points) - 1) / max(limit - 1, 1))))
    index = np.r_[np.arange(0, len(points) - 1, stride), len(points) - 1]
    return points[index]


def densify(points, minimum):
    """Subdivide long segments along the polyline itself, keeping every original vertex, so a sparse path such as a 6 h traveled cadence keeps its width and facing along each segment."""
    if len(points) < 2 or len(points) >= minimum:
        return points
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = float(lengths.sum())
    if total <= 0:
        return points
    pieces = np.maximum(1, np.ceil(lengths / (total / (minimum - 1))).astype(int))
    segment = np.repeat(np.arange(len(pieces)), pieces)
    fraction = (np.arange(int(pieces.sum())) - np.repeat(np.cumsum(pieces) - pieces, pieces)) / np.repeat(pieces, pieces)
    out = points[segment] + (points[segment + 1] - points[segment]) * fraction[:, None]
    return np.vstack((out, points[-1:]))


def srgb_to_linear(rgb):
    """The palette is sRGB-encoded; emission is linear."""
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def ribbon_topology(count):
    """Quads between consecutive centre-line vertices, wound so that with ribbon_points their front face looks at the camera."""
    i = np.arange(count - 1)
    # the renderer emits from the front face only, even on a double-sided mesh
    faces = np.stack((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2), axis=1)
    return np.full(count - 1, 4, dtype=np.int32), faces.ravel().astype(np.int32)


def ribbon_points(centre, eye, half_widths, starts=None, ends=None):
    """Edges of ribbons that face the camera at every vertex: offset across the path, perpendicular to the line of sight; starts and ends mark where concatenated paths begin and stop."""
    starts = np.array([0]) if starts is None else np.asarray(starts)
    ends = np.array([len(centre) - 1]) if ends is None else np.asarray(ends)
    tangent = np.empty_like(centre)
    tangent[1:-1] = centre[2:] - centre[:-2]
    tangent[starts] = centre[starts + 1] - centre[starts]
    tangent[ends] = centre[ends] - centre[ends - 1]
    view = centre - eye
    side = np.cross(tangent, view)
    norm = np.linalg.norm(side, axis=1)
    # a segment seen end-on, or of no length, has no across direction; any perpendicular to the line of sight serves
    bad = norm <= np.finfo(float).tiny
    if bad.any():
        fallback = np.cross(view, np.array([0.0, 0.0, 1.0]))
        fallback[np.linalg.norm(fallback, axis=1) <= np.finfo(float).tiny] = np.array([1.0, 0.0, 0.0])
        side[bad] = fallback[bad]
        norm = np.linalg.norm(side, axis=1)
    side /= norm[:, None]
    offset = side * half_widths[:, None]
    points = np.empty((2 * len(centre), 3))
    points[0::2] = centre + offset
    points[1::2] = centre - offset
    return points


def capacity(count, step):
    return int(-(-count // step) * step)


def stage_placement(origin, basis, frame_origin, frame_basis, units):
    """Rotation and translation taking frame coordinates in metres to the camera-anchored stage, as stage = rotation @ p + translation."""
    to_stage = np.asarray(frame_basis, dtype=np.float64).T / float(units)
    return to_stage @ np.asarray(basis, dtype=np.float64), to_stage @ (np.asarray(origin, dtype=np.float64) - np.asarray(frame_origin, dtype=np.float64))


def subsets_for(stage, mesh, curves, faces, subsets):
    """One materialBind subset per colour on the mesh; defined outside the change block that sets their faces."""
    for name in faces:
        if name not in subsets:
            subset = UsdGeom.Subset.Define(stage, f"{mesh.GetPath()}/{name}")
            subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
            subset.CreateFamilyNameAttr(UsdShade.Tokens.materialBind)
            subset.CreateIndicesAttr(Vt.IntArray())
            look = next(c["look"] for c in curves if c["look"]["name"] == name)
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(look["material"])
            subsets[name] = subset


def define_mesh(stage, path):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.MakeInvisible()
    return mesh


class FrameMesh:
    """The ribbons of one reference frame on two alternating meshes, each holding points relative to its own anchor in stage units and placed by its own transform.

    The renderer takes a mesh's new points, topology and transform in different frames. In the heliocentric frame the stage origin follows the eye, so every group's transform changes every frame, and a mesh whose centre line or anchor changed drew one frame with its new points under the previous frame's transform, displaced by a frame of the eye's motion: the fresh end of JWST's traveled path, sampled just behind the camera, crossed it with the width of a distant stretch and filled the screen (sessions d6250016 and 74cda108: the authored ribbons never exceeded 15 px on screen while the display flashed about twice a second). A new centre line, anchor or topology, or a first appearance, is therefore written whole into the hidden mesh, which is shown OBS_ORBIT_SWAP_SHOW_FRAMES updates later and replaces the old one OBS_ORBIT_SWAP_HIDE_FRAMES after that; the mesh on screen only ever has its facing rewritten, and both are placed and faced correctly while both are shown.
    """

    def __init__(self, stage, path, frame):
        self.frame = frame
        self.path = path
        UsdGeom.Xform.Define(stage, path)
        self.meshes = [define_mesh(stage, f"{path}/{name}") for name in ("A", "B")]
        self.transforms = [mesh.AddTransformOp(UsdGeom.XformOp.PrecisionDouble) for mesh in self.meshes]
        self.subsets = [{}, {}]
        self.anchors = [None, None]
        self.layouts = [None, None]
        # the centre-line buffers each mesh was written from; the mesh on screen keeps its own until it retires
        self.held = [None, None]
        self.last_eye = None
        self.shown = None
        self.swap = None
        self.updates = 0
        self.topology = None
        self.curves = []
        self.layout = None
        self.signature = None
        self.buffers = None
        self.faced = None
        self.metrics_reanchored = 0
        self.metrics_topology = 0
        self.metrics_swaps = 0

    @property
    def mesh(self):
        """The mesh on screen, or the one being prepared before the first appears."""
        return self.meshes[self.shown if self.shown is not None else (self.swap or {}).get("to", 0)]

    def set_topology(self, layout, counts, indices, faces, members):
        """The topology the current curves need; it reaches a mesh only through a swap, except that an empty layout hides both at once."""
        self.layout = layout
        self.topology = (layout, counts, indices, faces, members)
        if not members:
            for mesh in self.meshes:
                mesh.MakeInvisible()
            self.shown, self.swap, self.anchors, self.layouts, self.held = None, None, [None, None], [None, None], [None, None]

    def write_topology(self, index, stage, layer):
        """Counts, indices and per-colour subsets of the current layout into one mesh; prims are defined outside the change block that sets their faces."""
        layout, counts, indices, faces, members = self.topology
        mesh = self.meshes[index]
        with Usd.EditContext(stage, layer):
            subsets_for(stage, mesh, members, faces, self.subsets[index])
        with Usd.EditContext(stage, layer), Sdf.ChangeBlock():
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(counts)) if counts else Vt.IntArray())
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(indices)) if indices else Vt.IntArray())
            for name, subset in self.subsets[index].items():
                subset.GetIndicesAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(faces[name])) if name in faces else Vt.IntArray())
        self.layouts[index] = layout
        self.metrics_topology += 1

    def prepare(self, eye_frame, reanchor):
        """Start a swap when the shown mesh needs a new centre line, anchor or topology, or nothing is shown yet; returns the mesh index that needs the current topology written, or None."""
        if self.swap is not None or self.buffers is None:
            return None
        live = self.shown
        held = None if live is None else self.held[live]
        nearest = max(float(np.linalg.norm((held or self.buffers)["centre"] - eye_frame, axis=1).min()), np.finfo(float).tiny)
        moved = live is not None and float(np.linalg.norm(eye_frame - self.anchors[live])) > reanchor * nearest
        if live is not None and self.layouts[live] == self.layout and held is self.buffers and not moved:
            return None
        target = 0 if live is None else 1 - live
        self.anchors[target] = eye_frame.copy()
        self.held[target] = self.buffers
        show = int(knob("OBS_ORBIT_SWAP_SHOW_FRAMES", 2))
        self.swap = {"to": target, "show": self.updates + show, "hide": self.updates + show + int(knob("OBS_ORBIT_SWAP_HIDE_FRAMES", 2)), "shown": False}
        self.metrics_reanchored += int(moved)
        self.faced = None
        return target if self.layouts[target] != self.layout else None

    def advance(self):
        """One update of the swap: show the prepared mesh once the renderer has had its frames, then retire the old one."""
        self.updates += 1
        swap = self.swap
        if swap is None:
            return
        if not swap["shown"] and self.updates >= swap["show"]:
            self.meshes[swap["to"]].MakeVisible()
            swap["shown"] = True
        if swap["shown"] and self.updates >= swap["hide"]:
            if self.shown is not None and self.shown != swap["to"]:
                self.meshes[self.shown].MakeInvisible()
            self.shown, self.swap = swap["to"], None
            self.metrics_swaps += 1

    def live(self):
        """The meshes that carry the current layout and must follow the eye: the shown one and any being prepared."""
        return [i for i in dict.fromkeys([self.shown, (self.swap or {}).get("to")]) if i is not None and self.anchors[i] is not None]

    def index(self, curves, total):
        if not curves:
            self.buffers = None
            return
        centre = np.concatenate([c["points"] for c in curves])
        counts = np.array([c["count"] for c in curves])
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        ends = starts + counts - 1
        owner = np.repeat(np.arange(len(curves)), counts)
        # each real vertex lands at its slot offset; the slot's unused tail repeats the last vertex, so its quads have no area
        self.buffers = {
            "centre": centre, "starts": starts, "ends": ends, "width_px": np.array([c["width_px"] for c in curves])[owner],
            "slot": np.concatenate([c["offset"] + np.arange(c["count"]) for c in curves]),
            "pad_dest": np.concatenate([c["offset"] + np.arange(c["count"], c["capacity"]) for c in curves]),
            "pad_src": np.concatenate([np.full(c["capacity"] - c["count"], end) for c, end in zip(curves, ends, strict=True)]),
            "points": np.zeros((2 * total, 3), dtype=np.float32),
        }
        self.faced = None

    def needs_facing(self, eye_frame, per_pixel, fraction):
        if self.faced is None:
            return True
        eye, pixel, nearest = self.faced
        return float(np.linalg.norm(eye_frame - eye)) > fraction * nearest or abs(per_pixel / pixel - 1.0) > fraction

    def face(self, eye_frame, per_pixel, units, ahead=None):
        """Rewrite the facing of every live mesh to eye_frame, each from its own centre line about its own anchor, so the vertices nearest the camera keep their precision in float32 and a mesh on screen never changes its centre line.

        A facing the renderer shows a frame out of step with its camera is sized from a distance the camera has already left; while the camera covers large distances a frame (a route between targets crossed a million kilometres a frame), each width is sized from the nearer of eye_frame and ahead, the eye one update on, so an approached stretch can draw thin for a frame but never wide.
        """
        nearest = np.inf
        for index in self.live():
            b = self.held[index]
            if b is None:
                continue
            distance = np.linalg.norm(b["centre"] - eye_frame, axis=1)
            nearest = min(nearest, max(float(distance.min()), np.finfo(float).tiny))
            sized = distance if ahead is None else np.minimum(distance, np.linalg.norm(b["centre"] - ahead, axis=1))
            half = np.maximum(sized * per_pixel * b["width_px"] * 0.5, np.finfo(np.float32).tiny) / float(units)
            anchor = self.anchors[index]
            edges = ribbon_points((b["centre"] - anchor) / float(units), (eye_frame - anchor) / float(units), half, b["starts"], b["ends"]).astype(np.float32)
            points = np.zeros_like(b["points"])
            points[0::2][b["slot"]] = edges[0::2]
            points[1::2][b["slot"]] = edges[1::2]
            points[0::2][b["pad_dest"]] = edges[0::2][b["pad_src"]]
            points[1::2][b["pad_dest"]] = edges[1::2][b["pad_src"]]
            self.meshes[index].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            self.meshes[index].GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*edges.min(axis=0).tolist()), Gf.Vec3f(*edges.max(axis=0).tolist())]))
        self.faced = (eye_frame.copy(), per_pixel, nearest if np.isfinite(nearest) else np.finfo(float).tiny)

    def place(self, rotation, translation, units):
        """The transform of each live mesh from its anchor-relative stage units in the frame to the stage, in USD's row-vector convention."""
        for index in self.live():
            matrix = np.eye(4)
            matrix[:3, :3] = (rotation * float(units)).T
            matrix[3, :3] = rotation @ self.anchors[index] + translation
            self.transforms[index].Set(Gf.Matrix4d(matrix.tolist()))


class UsdPathCurves:
    """Own the session-layer ribbon meshes the orbit annotations draw with."""

    def __init__(self, stage):
        self.stage = stage
        self.layer = stage.GetSessionLayer()
        self.curves = []
        self.looks = {}
        self.groups = {}
        self.tip_subsets = {}
        self.tips = []
        self.tip_layout = None
        self.prepared = {}
        self.suspension = 0
        self.visible = True
        self.resting = False
        self.exposure_scale = None
        self.applied_scale = None
        # one JSON row per update for diagnosing what the ribbons did in a given rendered frame; unset writes nothing
        self.trace_path = str(knob("OBS_RIBBON_TRACE", "")) or None
        self.trace_context = None
        self.trace_rows = []
        self.metrics = {"backend": "usd_ribbon_mesh", "width_units": "pixels via per-vertex camera-facing ribbon width", "meshes": 1, "curves": 0, "vertices": 0, "capacity": 0, "updates": 0, "geometry_updates": 0, "topology_updates": 0, "facings": 0}
        with Usd.EditContext(stage, self.layer):
            root = UsdGeom.Xform.Define(stage, ROOT)
            UsdGeom.Scope.Define(stage, LOOKS)
            prim = root.GetPrim()
            # annotations are seen by the camera only: they cast no shadow, light nothing and appear in no reflection or refraction
            prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("observatory:annotation", Sdf.ValueTypeNames.String).Set("orbit paths; viewport presentation, excluded from scientific captures")
            self.tip_mesh = define_mesh(stage, TIPS)
        self.root = UsdGeom.Imageable(stage.GetPrimAtPath(ROOT))

    def _look(self, rgb):
        key = tuple(round(float(c), 4) for c in rgb)
        if key in self.looks:
            return self.looks[key]
        name = "Path_" + hashlib.sha1(repr(key).encode()).hexdigest()[:10]
        material = UsdShade.Material.Define(self.stage, f"{LOOKS}/{name}")
        shader = UsdShade.Shader.Define(self.stage, f"{LOOKS}/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        emissive = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
        if self.applied_scale:
            emissive.Set(Gf.Vec3f(*(np.asarray(key, dtype=float) * self._level() / self.applied_scale).tolist()))
        else:
            self.exposure_scale = None
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        self.looks[key] = {"name": name, "material": material, "emissive": emissive, "rgb": np.asarray(key, dtype=float)}
        return self.looks[key]

    @staticmethod
    def _group_key(row):
        # paths that grow while time runs share a mesh apart from the fixed reference and design paths of the same frame
        return (row[4], row[3] == "active")

    @staticmethod
    def _level():
        # emission times the camera's linear exposure scale that displays a palette colour as itself under the ACES tonemapper (ladder: inplace_repair/evidence/orbit_emission_ladder.json)
        return float(knob("OBS_ORBIT_DISPLAY_LEVEL", 0.00065))

    def _prepare(self, points, limit, minimum):
        """Decimated and densified centre line, reused while the record's samples are unchanged."""
        points = np.ascontiguousarray(points, dtype=np.float64)
        key = (hashlib.blake2b(points.tobytes(), digest_size=16).digest(), limit, minimum)
        hit = self.prepared.get(key)
        if hit is None:
            hit = densify(decimate(points, limit), minimum)
        return key, hit

    def set_geometry(self, gathered, endpoints, widths):
        """Slots per prepared record in the mesh of its frame; a mesh's topology changes only when a slot is added, dropped or outgrown."""
        started = time.perf_counter()
        limit = int(knob("OBS_ORBIT_USD_MAX_POINTS", 4096))
        minimum = int(knob("OBS_ORBIT_USD_MIN_POINTS", 256))
        step = int(knob("OBS_ORBIT_USD_SLOT_STEP", 256))
        rows, prepared, tips = [], {}, []
        for index, (points, color, style, _simplified, curve_frame, _importance) in enumerate(gathered):
            points = np.asarray(points, dtype=np.float64)
            endpoint = endpoints.get(index)
            if endpoint is not None and len(points) >= 2 and np.array_equal(points[-1], points[-2]):
                # the record repeats its last sample as the open end; that end is drawn by the tip segment to the body
                points = points[:-1]
            rgba = packed_rgba(color)
            # a future or design path keeps its colour at the opacity the knob gives it, as emission; transparency would need a second rendered layer
            rgb = srgb_to_linear(rgba[:3]) * rgba[3]
            if endpoint is not None and len(points):
                tips.append({"frame": curve_frame, "last": points[-1].copy(), "endpoint": endpoint, "rgb": rgb, "width_px": float(widths.get(style, widths["default"]))})
            key, points = self._prepare(points, limit, minimum)
            if len(points) < 2:
                continue
            prepared[key] = points
            rows.append((index, points, rgb, style, curve_frame, endpoint))
        self.prepared = prepared
        with Usd.EditContext(self.stage, self.layer):
            looks = [self._look(row[2]) for row in rows]
            for tip in tips:
                tip["look"] = self._look(tip["rgb"])
            for row in rows:
                if self._group_key(row) not in self.groups:
                    self.groups[self._group_key(row)] = FrameMesh(self.stage, f"{ROOT}/G{len(self.groups):02d}", row[4])
        curves, totals, positions = [], {}, {}
        for row, look in zip(rows, looks, strict=True):
            index, points, _rgb, style, curve_frame, endpoint = row
            key = self._group_key(row)
            group = self.groups[key]
            position = positions.get(key, 0)
            positions[key] = position + 1
            held = group.curves[position] if position < len(group.curves) else None
            offset = totals.get(key, 0)
            # a slot keeps its capacity while the path fits, so a growing path rewrites points, not topology
            size = held["capacity"] if held is not None and held["look"] is look and len(points) <= held["capacity"] else capacity(len(points), step)
            curves.append({"frame": curve_frame, "key": key, "group": group, "points": points, "count": len(points), "capacity": size, "offset": offset, "look": look, "width_px": float(widths.get(style, widths["default"])), "endpoint": endpoint, "style": style})
            totals[key] = offset + size
        for key, group in self.groups.items():
            members = [c for c in curves if c["key"] == key]
            layout = tuple((c["capacity"], c["look"]["name"]) for c in members)
            if layout != group.layout:
                self._topology(group, members, layout)
            # a mesh whose prepared centre lines are the same arrays keeps its facing; only a changed one is indexed and faced again
            signature = [(c["points"], c["offset"], c["width_px"]) for c in members]
            same = group.signature is not None and len(signature) == len(group.signature) and all(a is b and o == p and w == v for (a, o, w), (b, p, v) in zip(signature, group.signature, strict=True))
            group.curves = members
            if not same:
                group.index(members, totals.get(key, 0))
            # the signature holds the arrays themselves, so a freed array's identity cannot be mistaken for a live one
            group.signature = signature
        tip_layout = tuple(t["look"]["name"] for t in tips)
        if tip_layout != self.tip_layout:
            self._tip_topology(tips)
            self.tip_layout = tip_layout
        self.curves, self.tips = curves, tips
        self.metrics.update(
            curves=len(curves), meshes=len(self.groups) + 1, tips=len(tips), vertices=int(sum(c["count"] for c in curves)), capacity=int(sum(totals.values())),
            geometry_updates=self.metrics["geometry_updates"] + 1, geometry_s=time.perf_counter() - started,
        )

    def _topology(self, group, members, layout):
        counts, indices, faces, face = [], [], {}, 0
        for curve in members:
            c, i = ribbon_topology(curve["capacity"])
            counts.append(c)
            indices.append(i + 2 * curve["offset"])
            faces.setdefault(curve["look"]["name"], []).append(np.arange(face, face + len(c), dtype=np.int32))
            face += len(c)
        with Usd.EditContext(self.stage, self.layer):
            group.set_topology(layout, counts, indices, faces, members)
        self.metrics["topology_updates"] += 1

    def _tip_topology(self, tips):
        counts = [np.full(1, 4, dtype=np.int32) for _ in tips]
        indices = [np.array([0, 1, 3, 2], dtype=np.int32) + 4 * i for i in range(len(tips))]
        faces = {}
        for i, tip in enumerate(tips):
            faces.setdefault(tip["look"]["name"], []).append(np.array([i], dtype=np.int32))
        self._write_topology(self.tip_mesh, tips, counts, indices, faces, self.tip_subsets)

    def _write_topology(self, mesh, members, counts, indices, faces, subsets):
        with Usd.EditContext(self.stage, self.layer):
            subsets_for(self.stage, mesh, members, faces, subsets)
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(counts)) if counts else Vt.IntArray())
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(indices)) if indices else Vt.IntArray())
            for name, subset in subsets.items():
                subset.GetIndicesAttr().Set(Vt.IntArray.FromNumpy(np.concatenate(faces[name])) if name in faces else Vt.IntArray())
            if members:
                mesh.MakeVisible()
            else:
                mesh.MakeInvisible()
        self.metrics["topology_updates"] += 1

    def update(self, transforms, endpoint_positions, eye, frame_origin, frame_basis, units, fov, canvas_height, exposure_scale):
        """Place every frame's ribbons, face them again where the eye has moved far enough, and draw the open ends to the bodies."""
        started = time.perf_counter()
        if self.suspension or not self.visible:
            return
        eye = np.asarray(eye, dtype=np.float64)
        per_pixel = 2.0 * np.tan(fov / 2.0) / max(float(canvas_height), 1.0)
        fraction = float(knob("OBS_ORBIT_REFACE_FRACTION", 0.05))
        reanchor = float(knob("OBS_ORBIT_REANCHOR_FRACTION", 4.0))
        faced = 0
        trace = [] if self.trace_path else None
        eyes, before = {}, {}
        # a swap that needs a mesh's topology writes it here, outside the change block, since its subsets are prims defined and bound before their faces are set
        for key, group in self.groups.items():
            if group.buffers is None:
                continue
            origin, basis = transforms[group.frame]
            eyes[key] = np.asarray(basis, dtype=np.float64).T @ (eye - np.asarray(origin, dtype=np.float64))
            before[key] = (group.metrics_reanchored, group.metrics_topology, group.metrics_swaps)
            needs = group.prepare(eyes[key], reanchor)
            if needs is not None:
                group.write_topology(needs, self.stage, self.layer)
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            self._exposure(exposure_scale)
            for key, group in self.groups.items():
                if key not in eyes:
                    continue
                origin, basis = transforms[group.frame]
                basis = np.asarray(basis, dtype=np.float64)
                eye_frame = eyes[key]
                facing = group.needs_facing(eye_frame, per_pixel, fraction)
                if facing:
                    # the eye one update on, extrapolated from its last step in this frame
                    ahead = None if group.last_eye is None else eye_frame + (eye_frame - group.last_eye)
                    group.face(eye_frame, per_pixel, units, ahead)
                    faced += 1
                group.last_eye = eye_frame.copy()
                group.place(*stage_placement(origin, basis, frame_origin, frame_basis, units), units)
                group.advance()
                if trace is not None:
                    # how far the facing lags the eye: a vertex faced from farther than it now sits draws wider than its pixel width by this ratio
                    now = np.linalg.norm(group.buffers["centre"] - eye_frame, axis=1)
                    stale = np.linalg.norm(group.buffers["centre"] - group.faced[0], axis=1) / np.maximum(now, np.finfo(float).tiny)
                    worst = int(np.argmax(stale))
                    reanchored, topology, swaps = before[key]
                    trace.append({"mesh": group.path, "frame": repr(group.frame), "faced": bool(facing), "reanchored": group.metrics_reanchored != reanchored, "topology": group.metrics_topology != topology, "swapped": group.metrics_swaps != swaps,
                                  "shown": group.shown, "swap": dict(group.swap) if group.swap else None, "nearest_m": float(now.min()), "stale_max": float(stale[worst]), "stale_vertex_m": float(now[worst]), "vertices": int(len(now)),
                                  "anchor_m": {str(i): float(np.linalg.norm(eye_frame - group.anchors[i])) for i in group.live()}})
            tips = self._update_tips(transforms, endpoint_positions, eye, frame_origin, frame_basis, units, per_pixel)
        self.metrics.update(updates=self.metrics["updates"] + 1, facings=self.metrics["facings"] + faced, faced_last=faced, reanchored=sum(g.metrics_reanchored for g in self.groups.values()),
                            swaps=sum(g.metrics_swaps for g in self.groups.values()), update_s=time.perf_counter() - started)
        if trace is not None:
            self._trace({"t": time.time(), "update": self.metrics["updates"], "context": self.trace_context, "frame_origin": np.asarray(frame_origin, dtype=float).tolist(), "eye": eye.tolist(), "per_pixel": per_pixel, "groups": trace, "tips": tips})

    def _update_tips(self, transforms, endpoint_positions, eye, frame_origin, frame_basis, units, per_pixel):
        if not self.tips:
            return None
        to_stage = np.asarray(frame_basis, dtype=np.float64).T / float(units)
        frame_origin = np.asarray(frame_origin, dtype=np.float64)
        centre = np.empty((2 * len(self.tips), 3))
        widths = np.empty(2 * len(self.tips))
        for i, tip in enumerate(self.tips):
            origin, basis = transforms[tip["frame"]]
            last = np.asarray(basis, dtype=np.float64) @ tip["last"] + np.asarray(origin, dtype=np.float64)
            body = endpoint_positions.get(tip["endpoint"])
            # a body with no drawn position this frame leaves its tip folded onto the last sample
            centre[2 * i] = to_stage @ (last - frame_origin)
            centre[2 * i + 1] = to_stage @ ((last if body is None else np.asarray(body, dtype=np.float64)) - frame_origin)
            widths[2 * i : 2 * i + 2] = tip["width_px"]
        eye_stage = to_stage @ (eye - frame_origin)
        half = np.maximum(np.linalg.norm(centre - eye_stage, axis=1) * per_pixel * widths * 0.5, np.finfo(np.float32).tiny)
        starts = np.arange(0, len(centre), 2)
        edges = ribbon_points(centre, eye_stage, half, starts, starts + 1).astype(np.float32)
        self.tip_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(edges))
        self.tip_mesh.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*edges.min(axis=0).tolist()), Gf.Vec3f(*edges.max(axis=0).tolist())]))
        if not self.trace_path:
            return None
        distance = np.linalg.norm(centre - eye_stage, axis=1)
        return [{"endpoint": tip["endpoint"], "last_m": float(distance[2 * i]) * float(units), "body_m": float(distance[2 * i + 1]) * float(units), "half_last_m": float(half[2 * i]) * float(units), "length_m": float(np.linalg.norm(centre[2 * i + 1] - centre[2 * i])) * float(units)} for i, tip in enumerate(self.tips)]

    def _trace(self, row):
        self.trace_rows.append(json.dumps(row, default=str))
        if len(self.trace_rows) >= int(knob("OBS_RIBBON_TRACE_FLUSH", 30)):
            with open(self.trace_path, "a") as handle:
                handle.write("\n".join(self.trace_rows) + "\n")
            self.trace_rows = []

    def _exposure(self, scale):
        """Emission that renders at the knob's display level under the current camera exposure, so paths read the same under the daylight and dark-sky cameras."""
        if not scale or scale <= 0:
            return
        if self.exposure_scale is not None and abs(scale / self.exposure_scale - 1.0) < 1e-3:
            return
        level = self._level()
        for look in self.looks.values():
            look["emissive"].Set(Gf.Vec3f(*(look["rgb"] * level / scale).tolist()))
        self.exposure_scale = self.applied_scale = scale
        self.metrics["emission_scale"] = level / scale

    def show(self, visible):
        if bool(visible) == self.visible:
            return
        self.visible = bool(visible)
        self._apply_visibility()

    def rest(self, resting):
        """Hide the paths while the camera flies a long route, still facing them every update, so they return faced for the eye that arrived."""
        if bool(resting) == self.resting:
            return
        self.resting = bool(resting)
        self.metrics["resting"] = self.resting
        self._apply_visibility()

    def _apply_visibility(self):
        with Usd.EditContext(self.stage, self.layer):
            if self.visible and not self.suspension and not self.resting:
                self.root.MakeVisible()
            else:
                self.root.MakeInvisible()

    def suspend(self):
        token = self.suspension
        self.suspension += 1
        self._apply_visibility()
        self.metrics["suspended"] = True
        return token

    def restore(self, token):
        if self.suspension != token + 1:
            raise RuntimeError(f"annotation capture holds must unwind in order: token={token} depth={self.suspension}")
        self.suspension = token
        self._apply_visibility()
        self.metrics["suspended"] = bool(self.suspension)

    def close(self):
        with Usd.EditContext(self.stage, self.layer):
            for path in (ROOT, LOOKS):
                if self.stage.GetPrimAtPath(path):
                    self.stage.RemovePrim(path)
        self.curves, self.looks, self.groups, self.tips, self.tip_subsets, self.tip_layout, self.prepared = [], {}, {}, [], {}, None, {}
