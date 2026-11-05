"""Measure anomaly observability from matched capture buffers on the allocated GPU."""

import copy
import json
import os
from pathlib import Path

import cupy as cp
import numpy as np
from cupyx.scipy import ndimage


def matched_views(records, references, cameras, variant_set):
    """Retain reference controls and add site-centered pairs at a declared range."""
    near = float(os.environ.get("G1_12S_CLOSEUP_RANGE_M", "1.2"))
    below_pixels = float(os.environ.get("G1_12S_CONTROL_FOOTPRINT_PX", "0.5"))
    if near <= 1 or below_pixels <= 0:
        raise ValueError("close-up range must exceed the preset near clip; control footprint must be positive")
    views, pairs = [], []
    for family, record in records.items():
        original = references[cameras[family]]
        center = np.asarray(record["centroid_world_m"]) / record["meters_per_unit"]
        direction = np.asarray(original["position"]) - center
        direction /= np.linalg.norm(direction)
        close = copy.deepcopy(original)
        close.update(position=(center + direction * near / record["meters_per_unit"]).tolist(), look_at=center.tolist())
        configurations = [("closeup", close), ("reference", original)]
        if family == "mli_missing":
            hidden = copy.deepcopy(close)
            hidden["position"] = copy.deepcopy(references[cameras["c3_micrometeoroid"]]["position"])
            configurations.append(("occlusion_control", hidden))
        # Derive the distant control from the reference camera intrinsics, never the inspector footprint table.
        if family == "c3_micrometeoroid":
            far = copy.deepcopy(close)
            fx = float(record["capture_reference_fx"])
            distance = fx * record["characteristic_size_m"] / below_pixels
            far["position"] = (center + direction * distance / record["meters_per_unit"]).tolist()
            configurations.append(("below_resolution", far))
        for purpose, camera in configurations:
            pair_id = f"{family}_{purpose}"
            pair = {"id": pair_id, "family": family, "purpose": purpose}
            for state, selection in (("healthy", "healthy"), ("damaged", family)):
                view = copy.deepcopy(camera)
                view.update(name=f"{pair_id}_{state}", tag=f"G1-12S_{pair_id}", variant={"set": variant_set, "selection": selection})
                view["auxiliary_variants"] = [{"prim": "/World/Environment", "set": "lighting", "selection": record.get("lighting_preset", "mirror_specular")}]
                if purpose in ("closeup", "occlusion_control"):
                    view["require_semantic_classes"] = 1
                views.append(view)
                pair[f"{state}_view"] = view["name"]
            pairs.append(pair)
    return views, pairs


def _load(root, name):
    sidecar = json.loads((root / f"{name}.sidecar.json").read_text())
    labels = json.loads((root / sidecar["labels_json"]).read_text())
    buffers = {key: cp.asarray(np.load(root / sidecar["buffers"][key]["path"], allow_pickle=False)) for key in ("rgb", "distance_to_camera", "instance_id_segmentation", "semantic_segmentation")}
    sidecar["semantic_label_map"] = labels["annotators"]["semantic_segmentation"]["idToLabels"]
    return sidecar, labels["annotators"]["instance_id_segmentation"]["idToLabels"], buffers


def _disk(radius):
    yy, xx = cp.ogrid[-radius:radius + 1, -radius:radius + 1]
    return xx * xx + yy * yy <= radius * radius


def _prim_mask(ids, labels, prim):
    values = [int(key) for key, path in labels.items() if path == prim or path.startswith(prim + "/")]
    return cp.isin(ids, cp.asarray(values, dtype=ids.dtype))


def _prims_mask(ids, labels, prims):
    values = [int(key) for key, path in labels.items() if any(path == prim or path.startswith(prim + "/") for prim in prims)]
    return cp.isin(ids, cp.asarray(values, dtype=ids.dtype))


def triangle_depth(sidecar, triangles):
    """Rasterize removed triangles into expected ray ranges for depth-tested patch visibility."""
    height, width = sidecar["height"], sidecar["width"]
    result = cp.full((height, width), cp.inf, dtype=cp.float64)
    units = sidecar["camera_params"]["metersPerSceneUnit"]
    transform = cp.asarray(sidecar["camera_params"]["cameraViewTransform"]).reshape(4, 4)
    intrinsics = sidecar["camera_intrinsics"]
    epsilon = float(os.environ.get("G1_12S_GEOMETRY_EPS", "1e-9"))
    for triangle in cp.asarray(triangles, dtype=cp.float64):
        camera = cp.concatenate((triangle / units, cp.ones((3, 1))), axis=1) @ transform
        if bool(cp.any(camera[:, 2] >= -epsilon)):
            continue
        u = intrinsics["cx"] - intrinsics["fx"] * camera[:, 0] / camera[:, 2]
        v = intrinsics["cy"] + intrinsics["fy"] * camera[:, 1] / camera[:, 2]
        left, right = max(0, int(cp.floor(u.min()))), min(width, int(cp.ceil(u.max())))
        top, bottom = max(0, int(cp.floor(v.min()))), min(height, int(cp.ceil(v.max())))
        if left >= right or top >= bottom:
            continue
        yy, xx = cp.mgrid[top:bottom, left:right]
        denominator = (v[1]-v[2])*(u[0]-u[2]) + (u[2]-u[1])*(v[0]-v[2])
        if abs(float(denominator)) <= epsilon:
            continue
        a = ((v[1]-v[2])*(xx+0.5-u[2]) + (u[2]-u[1])*(yy+0.5-v[2])) / denominator
        b = ((v[2]-v[0])*(xx+0.5-u[2]) + (u[0]-u[2])*(yy+0.5-v[2])) / denominator
        c = 1-a-b
        z = 1 / (a / -camera[0, 2] + b / -camera[1, 2] + c / -camera[2, 2])
        ray_length = cp.sqrt(1 + ((xx+0.5-intrinsics["cx"])/intrinsics["fx"])**2 + ((yy+0.5-intrinsics["cy"])/intrinsics["fy"])**2)
        ranges = cp.where((a >= 0) & (b >= 0) & (c >= 0), z*ray_length*units, cp.inf)
        result[top:bottom, left:right] = cp.minimum(result[top:bottom, left:right], ranges)
    return result


def measure_pair(root, pair, truth):
    """Measure damage pixels and classify visibility without promoting hidden damage to a positive."""
    root = Path(root)
    healthy, hlabels, hb = _load(root, pair["healthy_view"])
    damaged, dlabels, db = _load(root, pair["damaged_view"])
    for field in ("position", "look_at", "width", "height", "total_spp", "camera_intrinsics", "auxiliary_variants"):
        if healthy[field] != damaged[field]:
            raise ValueError(f"unmatched camera or render setting: {pair['id']} {field}")
    if healthy["exposure"]["readback"] != damaged["exposure"]["readback"]:
        raise ValueError(f"unmatched exposure: {pair['id']}")
    intrinsics = healthy["camera_intrinsics"]
    units = healthy["camera_params"]["metersPerSceneUnit"]
    center = cp.asarray([*truth["centroid_world_m"], 1.0], dtype=cp.float64)
    center[:3] /= units
    camera = center @ cp.asarray(healthy["camera_params"]["cameraViewTransform"]).reshape(4, 4)
    z = -float(camera[2]) * units
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    distance = float(cp.linalg.norm(center[:3] - cp.asarray(healthy["position"]))) * units
    u = intrinsics["cx"] + fx * float(camera[0]) / (-float(camera[2]))
    v = intrinsics["cy"] - fy * float(camera[1]) / (-float(camera[2]))
    footprint = max(fx, fy) * truth["characteristic_size_m"] / max(z, float(os.environ.get("G1_12S_GEOMETRY_EPS", "1e-9")))
    height, width = hb["instance_id_segmentation"].shape
    radius = footprint / 2
    yy, xx = cp.ogrid[:height, :width]
    region = (xx + 0.5-u)**2 + (yy + 0.5-v)**2 <= radius**2
    in_frame = z > 0 and u+radius >= 0 and u-radius < width and v+radius >= 0 and v-radius < height
    # a cut through coincident layer-1 meshes is one physical opening: whichever mesh a pixel meets first carries it, each in its own recorded frame
    parts = list(truth["layer1_meshes"].values()) if truth.get("layer1_meshes") else [truth]
    healthy_target = _prims_mask(hb["instance_id_segmentation"], hlabels, [part["prim"] for part in parts])
    damaged_target = _prims_mask(db["instance_id_segmentation"], dlabels, [part["prim"] for part in parts])
    if truth.get("anomaly_prim"):
        instance = _prims_mask(db["instance_id_segmentation"], dlabels, [part["anomaly_prim"] for part in parts])
        ray = cp.stack(cp.broadcast_arrays((xx+0.5-intrinsics["cx"])/fx, -(yy+0.5-intrinsics["cy"])/fy, cp.full((height, width), -1.0)), axis=-1)
        ray /= cp.linalg.norm(ray, axis=-1, keepdims=True)
        transform = cp.asarray(damaged["camera_to_world"])
        world = (ray @ transform[:3, :3]) * db["distance_to_camera"][..., None] * units + transform[3, :3] * units
        half = truth["characteristic_size_m"] / 2
        circular = truth.get("footprint_shape") == "disc" or truth.get("family_class", "micrometeoroid_crater" if truth["family"] == "c3_micrometeoroid" else "membrane_or_panel_tear") == "micrometeoroid_crater"
        mask = cp.zeros_like(instance)
        for part in parts:
            delta = world - cp.asarray(part["centroid_world_m"])
            a = delta @ cp.asarray(part["surface_tangent_world"])
            b = delta @ cp.asarray(part["surface_bitangent_world"])
            part_half = part["characteristic_size_m"] / 2
            footprint_region = a*a+b*b <= part_half*part_half if circular else (cp.abs(a) <= part_half) & (cp.abs(b) <= part_half*part["tear_width_ratio_assumption"])
            mask = mask | (_prim_mask(db["instance_id_segmentation"], dlabels, part["anomaly_prim"]) & footprint_region)
        replacement = mask
        method = "raw replacement mesh instance and physical footprint in its recorded tangent frame" + (f", over all {len(parts)} layer-1 meshes of the cut" if len(parts) > 1 else "")
        if truth.get("through_hole"):
            # pixels that saw the host inside the footprint and now see past both the host and its replacement look through the hole
            world_h = (ray @ cp.asarray(healthy["camera_to_world"])[:3, :3]) * hb["distance_to_camera"][..., None] * units + cp.asarray(healthy["camera_to_world"])[3, :3] * units
            delta_h = world_h - cp.asarray(truth["centroid_world_m"])
            a_h, b_h = delta_h @ cp.asarray(truth["surface_tangent_world"]), delta_h @ cp.asarray(truth["surface_bitangent_world"])
            mask = mask | (healthy_target & ~instance & ~damaged_target & (a_h*a_h+b_h*b_h <= half*half))
            method += ", plus host pixels inside the footprint that see through the hole in the damaged capture"
    else:
        # Resolve ids to paths independently: numeric instance ids may change on variant recomposition.
        expected_depth = triangle_depth(healthy, truth["removed_triangles_world_m"])
        tolerance = float(os.environ.get("G1_12S_PATCH_DEPTH_TOL_M", "0.001"))
        projected_patch = cp.isfinite(expected_depth)
        visible_patch = projected_patch & (cp.abs(hb["distance_to_camera"] * units - expected_depth) <= tolerance)
        occluded_patch = projected_patch & (hb["distance_to_camera"] * units < expected_depth - tolerance)
        mask = healthy_target & visible_patch & ~damaged_target
        instance = mask
        replacement = mask
        method = "depth-tested removed triangles and healthy target path disappearance in matched raw instance buffers"
    count = int(cp.count_nonzero(mask))
    expected_ids = [int(key) for key, value in damaged["semantic_label_map"].items() if value.get("class") == truth["semantic_class"]]
    semantic_match = cp.isin(db["semantic_segmentation"], cp.asarray(expected_ids, dtype=cp.uint32))
    semantic_pixels = int(cp.count_nonzero(mask & semantic_match))
    # through-hole pixels see whatever lies beyond the hole, so only the replacement mesh must keep the host's class
    replacement_count = int(cp.count_nonzero(replacement))
    replacement_matching = int(cp.count_nonzero(replacement & semantic_match))
    through_pixels = count - replacement_count
    through_classes = {}
    if through_pixels:
        ids, counts = cp.unique(db["semantic_segmentation"][mask & ~replacement], return_counts=True)
        for sid, n in zip(cp.asnumpy(ids).tolist(), cp.asnumpy(counts).tolist(), strict=True):
            label = damaged["semantic_label_map"].get(str(int(sid)), {}).get("class", "unlabelled")
            through_classes[label] = through_classes.get(label, 0) + int(n)
    if truth.get("anomaly_prim") and replacement_count and replacement_matching != replacement_count:
        raise RuntimeError(f"replacement pixels lost their semantic class: {pair['id']} matching={replacement_matching} replacement={replacement_count}")
    foreground = hb["distance_to_camera"][healthy_target & region]
    finite = foreground[cp.isfinite(foreground) & (foreground > 0)]
    range_m = float(cp.median(finite)) * units if finite.size else None
    difference = cp.abs(hb["rgb"][..., :3].astype(cp.float32)-db["rgb"][..., :3].astype(cp.float32)) / 255
    rgb_mae = float(difference[mask].mean()) if count else None
    change_min = float(os.environ.get("G1_12S_RGB_CHANGE_MIN", str(1/255)))
    changed = int(cp.count_nonzero(cp.any(difference > change_min, axis=2) & mask))
    minimum = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", "2"))
    # The same prim just outside the mask carries this pair's render noise; damage must stand out from it.
    quantile = float(os.environ.get("G1_12S_CONTRAST_QUANTILE", "0.99"))
    required_fraction = float(os.environ.get("G1_12S_CONTRAST_CHANCE_MULTIPLE", "10")) * (1 - quantile)
    per_pixel = difference.max(axis=2)
    band = cp.zeros_like(mask)
    if count:
        near = ndimage.binary_dilation(mask, structure=_disk(int(os.environ.get("G1_12S_CONTRAST_BAND_PX", "24"))))
        guard = ndimage.binary_dilation(mask, structure=_disk(int(os.environ.get("G1_12S_CONTRAST_GAP_PX", "2"))))
        band = near & ~guard & healthy_target
    band_pixels = int(cp.count_nonzero(band))
    band_ready = band_pixels >= int(os.environ.get("G1_12S_CONTRAST_MIN_BAND_PX", "64"))
    threshold = max(float(cp.quantile(per_pixel[band], quantile)), change_min) if band_ready else None
    contrast_pixels = int(cp.count_nonzero(mask & (per_pixel > threshold))) if band_ready else 0
    contrast_fraction = contrast_pixels / count if count else 0.0
    contrasted = band_ready and contrast_pixels >= minimum and contrast_fraction >= required_fraction
    if not in_frame:
        status = "out_of_frame"
    elif footprint < minimum:
        status = "below_resolution"
    elif not count:
        hidden = not bool(cp.any(healthy_target & region)) if truth.get("anomaly_prim") else bool(cp.any(occluded_patch)) and not bool(cp.any(visible_patch))
        status = "occluded" if hidden else "unresolved"
    elif not contrasted:
        status = "unresolved"
    else:
        status = "visible"
    mask_path = root / f"{pair['id']}__damage_mask.npy"
    temporary = mask_path.with_suffix(".npy.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, cp.asnumpy(mask), allow_pickle=False)
    temporary.replace(mask_path)
    return {"status": status, "label": f"damaged_{status}", "observable_positive": status == "visible",
            "damage_pixels": count, "damage_pixels_matching_semantic_class": semantic_pixels, "replacement_instance_pixels": int(cp.count_nonzero(instance)), "through_hole_pixels": through_pixels, "through_hole_classes": through_classes,
            "healthy_target_pixels": int(cp.count_nonzero(healthy_target)), "rgb_changed_damage_pixels": changed,
            "rgb_mae_damage": rgb_mae, "rgb_mae_frame": float(difference.mean()),
            "rgb_difference_is_causal_proof": False, "rgb_difference_note": "Visible requires mask pixels above the same-prim surround quantile of this matched pair; the surround carries the pair's render noise, so this is a detection test, not a radiometric measurement.",
            "contrast_band_pixels": band_pixels, "contrast_threshold": threshold, "contrast_quantile": quantile,
            "contrast_pixels": contrast_pixels, "contrast_fraction": contrast_fraction, "contrast_fraction_required": required_fraction,
            "rgb_mae_band": float(difference[band].mean()) if band_pixels else None,
            "projected_center_px": [u, v], "projected_footprint_px": footprint, "resolvable_threshold_px": minimum,
            "geometric_range_m": distance, "healthy_target_depth_median_m": range_m,
            "pixel_footprint_m": z / fx if z > 0 else None, "camera_fx_px": fx,
            "mask": mask_path.name, "mask_method": method,
            "flight_segment_identity_verified": truth.get("segment_mapping", {}).get("record", {}).get("flight_identity_verified")}



def repeat_verdict(results: list[dict]) -> dict:
    """One verdict from measure_pair on repeated same-configuration renders of a pair: marginal when the status flips across repeats or the contrast-pixel count sits within G1_12S_MARGINAL_SPREAD_K repeat standard deviations of the count the visible test needs; a marginal pair is neither an image-only positive nor an image-only negative."""
    need = int(os.environ.get("G1_12S_MARGINAL_REPEATS", "3"))
    k = float(os.environ.get("G1_12S_MARGINAL_SPREAD_K", "2"))
    if len(results) < need:
        raise ValueError(f"{len(results)} repeat measurements, {need} required (G1_12S_MARGINAL_REPEATS)")
    statuses = sorted({r["status"] for r in results})
    counts = np.asarray([float(r.get("contrast_pixels") or 0) for r in results])
    required = [max(float(r["resolvable_threshold_px"]), float(r["contrast_fraction_required"]) * float(r.get("damage_pixels") or 0)) for r in results]
    spread = float(counts.std(ddof=1)) if len(counts) > 1 else 0.0
    gap = abs(float(counts.mean()) - float(np.mean(required)))
    near_threshold = statuses[0] in ("visible", "unresolved") and len(statuses) == 1 and spread > 0 and gap <= k * spread
    flipped = len(statuses) > 1
    first = results[0]
    status = "marginal" if flipped or near_threshold else first["status"]
    return {**first, "status": status, "label": f"damaged_{status}", "observable_positive": status == "visible", "image_only_eligible": status != "marginal",
            "repeats": len(results), "repeat_statuses": [r["status"] for r in results], "repeat_contrast_pixels": counts.tolist(), "repeat_contrast_spread": spread,
            "repeat_contrast_required": float(np.mean(required)), "repeat_gap_in_spreads": gap / spread if spread > 0 else None, "marginal_spread_k": k,
            "marginal_reason": "status flips across repeats" if flipped else ("contrast within the repeat spread of the threshold" if near_threshold else None)}

class ReferenceVisibility:
    """Filter candidate face centers against a published camera's depth and component IDs."""

    def __init__(self, root, name):
        root = Path(root)
        self.sidecar = json.loads((root / f"{name}.sidecar.json").read_text())
        self.labels = json.loads((root / self.sidecar["labels_json"]).read_text())["annotators"]["instance_segmentation"]["idToLabels"]
        self.depth = cp.asarray(np.load(root / self.sidecar["buffers"]["distance_to_camera"]["path"], allow_pickle=False))
        self.ids = cp.asarray(np.load(root / self.sidecar["buffers"]["instance_segmentation"]["path"], allow_pickle=False))
        self.rgb = cp.asarray(np.load(root / self.sidecar["buffers"]["rgb"]["path"], allow_pickle=False))
        self.minimum_signal = float(os.environ.get("G1_12S_SITE_MIN_RGB", "8"))
        self.transform = cp.asarray(self.sidecar["camera_params"]["cameraViewTransform"]).reshape(4, 4)
        self.units = self.sidecar["camera_params"]["metersPerSceneUnit"]
        self.tolerance = float(os.environ.get("G1_12S_VISIBILITY_DEPTH_TOL_M", "0.005"))

    def visible(self, prim_path, centers):
        centers = cp.asarray(centers)
        camera = cp.concatenate((centers, cp.ones((len(centers), 1))), axis=1) @ self.transform
        intrinsics = self.sidecar["camera_intrinsics"]
        z = -camera[:, 2]
        safe_z = cp.maximum(z, float(os.environ.get("G1_12S_GEOMETRY_EPS", "1e-9")))
        u = cp.floor(intrinsics["cx"] + intrinsics["fx"]*camera[:, 0]/safe_z).astype(cp.int64)
        v = cp.floor(intrinsics["cy"] - intrinsics["fy"]*camera[:, 1]/safe_z).astype(cp.int64)
        height, width = self.ids.shape
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v = cp.clip(u, 0, width-1), cp.clip(v, 0, height-1)
        values = [int(key) for key, path in self.labels.items() if path == prim_path or path.startswith(prim_path + "/")]
        own = cp.isin(self.ids[v, u], cp.asarray(values, dtype=self.ids.dtype))
        distance = cp.linalg.norm(centers-cp.asarray(self.sidecar["position"]), axis=1)*self.units
        visible = inside & own & (cp.abs(self.depth[v, u]*self.units-distance) <= self.tolerance) & (cp.max(self.rgb[v, u, :3], axis=-1) >= self.minimum_signal)
        return cp.asnumpy(cp.flatnonzero(visible))


def _segment_hits(origins, targets, triangles, chunk):
    """Nearest hit distance along each origin-to-target segment against world triangles (Moller-Trumbore on the GPU), with the hit triangle index."""
    origins, targets = cp.asarray(origins, dtype=cp.float64), cp.asarray(targets, dtype=cp.float64)
    direction = targets - origins
    length = cp.linalg.norm(direction, axis=1)
    direction /= length[:, None]
    best = cp.full(len(origins), cp.inf)
    which = cp.full(len(origins), -1, dtype=cp.int64)
    epsilon = float(os.environ.get("G1_12S_GEOMETRY_EPS", "1e-9"))
    for start in range(0, len(triangles), chunk):
        block = cp.asarray(triangles[start:start + chunk], dtype=cp.float64)
        e1, e2 = block[:, 1] - block[:, 0], block[:, 2] - block[:, 0]
        p = cp.cross(direction[:, None, :], e2[None])
        det = (e1[None] * p).sum(-1)
        valid = cp.abs(det) > epsilon
        inverse = cp.where(valid, 1.0 / cp.where(valid, det, 1.0), 0.0)
        s = origins[:, None, :] - block[None, :, 0]
        u = (s * p).sum(-1) * inverse
        q = cp.cross(s, e1[None])
        v = (direction[:, None, :] * q).sum(-1) * inverse
        t = (e2[None] * q).sum(-1) * inverse
        hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > epsilon)
        t = cp.where(hit, t, cp.inf)
        index = cp.argmin(t, axis=1)
        nearest = t[cp.arange(len(origins)), index]
        closer = nearest < best
        best = cp.where(closer, nearest, best)
        which = cp.where(closer, index + start, which)
    return cp.asnumpy(best), cp.asnumpy(which), cp.asnumpy(length)


def peel_stack(world_triangles, mesh_triangles, mesh_faces, camera, points, step, reach, max_layers, tolerance):
    """Follow each camera ray through a point of a layered mesh: every face of that mesh the ray crosses before it meets any other surface is peeled, and the first other surface (or open space) is what the loss exposes; a ray that meets another surface before reaching the point is blocked."""
    chunk = int(os.environ.get("G1_12S_RAY_CHUNK", "65536"))
    points = np.asarray(points, dtype=np.float64)
    camera = np.asarray(camera, dtype=np.float64)
    direction = points - camera
    reach_to_point = np.linalg.norm(direction, axis=1)
    direction /= reach_to_point[:, None]
    origins = np.repeat(camera[None], len(points), axis=0)
    travelled = np.zeros(len(points))
    peeled = [set() for _ in points]
    exposed = np.full(len(points), -2, dtype=np.int64)
    blocked = np.zeros(len(points), dtype=bool)
    active = np.ones(len(points), dtype=bool)
    for _ in range(int(max_layers)):
        if not active.any():
            break
        index = np.flatnonzero(active)
        ends = origins[index] + direction[index] * reach
        scene_distance, scene_which, _ = _segment_hits(origins[index], ends, world_triangles, chunk)
        mesh_distance, mesh_which, _ = _segment_hits(origins[index], ends, mesh_triangles, chunk)
        on_mesh = np.isfinite(mesh_distance) & (mesh_distance <= scene_distance + tolerance)
        for slot, ray in enumerate(index):
            if on_mesh[slot]:
                peeled[ray].add(int(mesh_faces[mesh_which[slot]]))
                advance = mesh_distance[slot] + step
            else:
                if travelled[ray] + (scene_distance[slot] if np.isfinite(scene_distance[slot]) else np.inf) < reach_to_point[ray] - tolerance:
                    blocked[ray] = True
                exposed[ray] = int(scene_which[slot]) if np.isfinite(scene_distance[slot]) else -1
                active[ray] = False
                continue
            origins[ray] = origins[ray] + direction[ray] * advance
            travelled[ray] += advance
    return peeled, exposed, blocked, active


def occluding_viewpoints(world_triangles, triangle_prims, site_world, target_prim, positions, tolerance):
    """Candidate camera positions from which the segment to the damage site first meets geometry other than the damaged prim, nearest first, in scene units."""
    chunk = int(os.environ.get("G1_12S_RAY_CHUNK", "65536"))
    origins = np.asarray([position for _, position in positions], dtype=np.float64)
    targets = np.repeat(np.asarray(site_world, dtype=np.float64)[None], len(origins), axis=0)
    distance, which, length = _segment_hits(origins, targets, world_triangles, chunk)
    found = []
    for (name, position), hit, index, full in zip(positions, distance, which, length, strict=True):
        blocker = triangle_prims[index] if index >= 0 else None
        if np.isfinite(hit) and hit < full - tolerance and blocker is not None and not (blocker == target_prim or blocker.startswith(target_prim + "/")):
            found.append({"source_view": name, "position": [float(v) for v in position], "blocker_prim": blocker, "blocker_distance": float(hit), "site_distance": float(full)})
    return sorted(found, key=lambda row: row["site_distance"])


def plan_occlusion_control(record, candidate, clearance_m, minimum_footprint_px):
    """Move along a blocked ray only as far as needed to keep the damage resolvable."""
    units = float(record["meters_per_unit"])
    origin = np.asarray(candidate["position"], dtype=np.float64)
    site = np.asarray(record["centroid_world_m"], dtype=np.float64) / units
    ray = site - origin
    actual_distance = float(np.linalg.norm(ray))
    site_distance = float(candidate["site_distance"])
    blocker_distance = float(candidate["blocker_distance"])
    fx = float(record["capture_reference_fx"])
    size = float(record["characteristic_size_m"])
    # aim a margin above the resolvable floor so rounding cannot turn the control into a below-resolution label
    margin = float(os.environ.get("G1_12S_RESOLVABLE_MARGIN", "1.05"))
    match_tol = float(os.environ.get("G1_12S_GEOMETRY_MATCH_TOL", "1e-6"))
    slack = float(os.environ.get("G1_12S_GEOMETRY_SLACK", "1e-9"))
    if margin < 1 or match_tol < 0 or slack < 0:
        raise ValueError(f"G1_12S_RESOLVABLE_MARGIN must be at least 1 and the geometry tolerances non-negative, got {margin}, {match_tol}, {slack}")
    values = np.asarray((units, actual_distance, site_distance, blocker_distance, fx, size, clearance_m, minimum_footprint_px), dtype=np.float64)
    if not np.isfinite(values).all() or min(units, actual_distance, site_distance, fx, size, clearance_m, minimum_footprint_px) <= 0 or not 0 < blocker_distance < site_distance:
        raise ValueError(f"invalid occlusion geometry or footprint inputs for {record.get('family')}")
    if not np.isclose(actual_distance, site_distance, rtol=match_tol, atol=match_tol):
        raise ValueError(f"occlusion site distance disagrees with candidate geometry for {record.get('family')}")
    clearance = clearance_m / units
    available_advance = blocker_distance - clearance
    if available_advance < 0:
        return None
    target_footprint = minimum_footprint_px * margin
    desired_range = fx * size / target_footprint
    advance = max(0.0, site_distance - desired_range)
    if advance > available_advance + slack:
        return None
    selected_range = site_distance - advance
    estimated_footprint = fx * size / selected_range
    if estimated_footprint + slack < target_footprint:
        return None
    return {"position": (origin + ray / actual_distance * advance).tolist(), "advance": float(advance),
            "blocker_distance": blocker_distance, "site_distance": float(selected_range),
            "estimated_footprint_px": float(estimated_footprint)}


def matched_views_v2(records, references, variant_set, occluders):
    """Create matched capture pairs, keeping occlusion controls both hidden and resolvable."""
    near = float(os.environ.get("G1_12S_CLOSEUP_RANGE_M", "1.2"))
    below_pixels = float(os.environ.get("G1_12S_CONTROL_FOOTPRINT_PX", "0.5"))
    minimum_pixels = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", "2"))
    if near <= 1 or below_pixels <= 0 or minimum_pixels <= 0:
        raise ValueError("close-up range must exceed the preset near clip; control footprints must be positive")
    views, pairs, missing = [], [], {}
    for family, record in records.items():
        original = references[family]
        center = np.asarray(record["centroid_world_m"]) / record["meters_per_unit"]
        direction = np.asarray(original["position"]) - center
        direction /= np.linalg.norm(direction)
        close = copy.deepcopy(original)
        close.update(position=(center + direction * near / record["meters_per_unit"]).tolist(), look_at=center.tolist())
        configurations = [("closeup", close), ("reference", original)]
        occlusion_plan = None
        candidates = []
        for candidate in occluders.get(family, []):
            plan = plan_occlusion_control(record, candidate, near, minimum_pixels)
            if plan is not None:
                candidates.append({**plan, "source_view": candidate["source_view"], "blocker_prim": candidate["blocker_prim"]})
        if candidates:
            occlusion_plan = min(candidates, key=lambda row: (row["advance"], row["site_distance"]))
            hidden = copy.deepcopy(close)
            hidden["position"] = occlusion_plan["position"]
            configurations.append(("occlusion_control", hidden))
        elif occluders.get(family):
            missing[family] = f"no occluding view can retain a resolvable footprint with {near:g}m blocker clearance"
        else:
            missing[family] = "no preset viewpoint sees the site through other geometry"
        far = copy.deepcopy(close)
        distance = float(record["capture_reference_fx"]) * record["characteristic_size_m"] / below_pixels
        far["position"] = (center + direction * distance / record["meters_per_unit"]).tolist()
        configurations.append(("below_resolution", far))
        for purpose, camera in configurations:
            pair_id = f"{family}_{purpose}"
            pair = {"id": pair_id, "family": family, "purpose": purpose, "lighting_preset": record["lighting_preset"]}
            if purpose == "occlusion_control":
                pair["occlusion_plan"] = occlusion_plan
            for state, selection in (("healthy", "healthy"), ("damaged", family)):
                view = copy.deepcopy(camera)
                view.update(name=f"{pair_id}_{state}", tag=f"G1-12S_{pair_id}", variant={"set": variant_set, "selection": selection})
                view["auxiliary_variants"] = [{"prim": "/World/Environment", "set": "lighting", "selection": record["lighting_preset"]}]
                if purpose in ("closeup", "occlusion_control"):
                    view["require_semantic_classes"] = 1
                views.append(view)
                pair[f"{state}_view"] = view["name"]
            pairs.append(pair)
    return views, pairs, missing
