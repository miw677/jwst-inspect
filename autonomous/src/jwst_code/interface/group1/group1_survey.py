"""Read Group 1 semantic mesh surfaces and the configured optical camera into the core survey contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from autonomous.environment.surface_survey import REGIONS, SurveyGeometry
from autonomous.environment.segment_nbv_planner import SEGMENT_CLASSES, SEGMENT_REGIONS, TAXONOMY_VERSION
from interface.group1.asset_baseline import asset_path


JWST_ASSET = str(asset_path("jwst"))
REGION_REGISTRY = asset_path("jwst_regions")
REGION_CLASSES = (("primary_mirror_segment", "secondary_mirror"), ("sunshield_membrane", "sunshield_boom"))
ROMAN_ASSET = str(asset_path("roman"))
ROMAN_REGISTRY = asset_path("roman_regions")
ROMAN_REGION_CLASSES = (("primary_mirror", "secondary_mirror"), ("solar_array_sunshield",))


def read_target_meshes(stage, mount_prim):
    """Yield current target render triangles in mount-local metres, with inherited semantic labels.

    V2 reorganized secondary-mirror meshes. Use the published class mapping, never old registry coordinates.
    Inspector, zone guides, cameras and background geometry cannot become target surfaces or occluders.
    """
    from pxr import Usd, UsdGeom

    mount = stage.GetPrimAtPath(mount_prim)
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(mount).GetInverse()
    for prim in Usd.PrimRange(mount):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        relative = str(prim.GetPath()).removeprefix(mount_prim + "/")
        if relative.split("/")[0] in ("Inspector", "Zones", "InspectionZonesV2", "SpaceBackground", "Environment"):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        semantic = None
        ancestor = prim
        while ancestor and ancestor != mount:
            semantic = ancestor.GetAttribute("semantic:class").Get()
            if semantic:
                break
            ancestor = ancestor.GetParent()
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        points = points @ matrix[:3, :3] + matrix[3, :3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        if counts.sum() != len(indices) or not len(points) or np.any(indices < 0) or np.any(indices >= len(points)):
            raise ValueError(f"Invalid target topology: {prim.GetPath()}")
        # Published surfaces are triangles/quads. Fan triangulation preserves authored winding.
        faces, offset = [], 0
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        for face, count in enumerate(counts):
            polygon = indices[offset:offset + count]
            if face not in holes:
                faces.extend((polygon[0], polygon[k], polygon[k + 1]) for k in range(1, count - 1))
            offset += count
        if not faces:
            continue
        triangles = points[np.asarray(faces)]
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            triangles = triangles[:, [0, 2, 1]]
        if np.linalg.det(matrix[:3, :3]) < 0:
            triangles = triangles[:, [0, 2, 1]]
        yield relative, semantic, triangles, bool(mesh.GetDoubleSidedAttr().Get())


def read_surface_survey(stage, mount_prim, mission_origin_m, *, scene_mode="jwst", registry_path=None,
                        inspection_mode="total_nbv", enable_region_inspection=False):
    """Read target-specific labels and current meshes, plus the configured camera's true extrinsics."""
    from pxr import UsdGeom

    region_classes, provenance = _read_region_contract(scene_mode, registry_path)
    names = REGIONS
    if inspection_mode == "segment_total_nbv" or enable_region_inspection:
        if scene_mode == "roman":
            raise ValueError("Segment Total NBV currently requires the JWST eight-family geometry")
        names, region_classes = SEGMENT_REGIONS, tuple(SEGMENT_CLASSES.values())
        provenance.update(taxonomy_version=TAXONOMY_VERSION, region_classes=SEGMENT_CLASSES)
    sample_order = tuple(name for name in (*REGIONS, *names) if name in names)
    sample_order = tuple(dict.fromkeys(sample_order))
    triangles, labels, sidedness = [], [], []
    mesh_paths = {name: [] for name in names}
    triangle_spans, triangle_offset = [], 0
    for path, semantic, mesh, double_sided in read_target_meshes(stage, mount_prim):
        region = next((i for i, classes in enumerate(region_classes) if semantic in classes), -1)
        triangles.append(mesh - np.asarray(mission_origin_m))
        labels.extend([region] * len(mesh))
        sidedness.extend([double_sided] * len(mesh))
        triangle_spans.append({"mesh_path": path, "semantic_class": semantic,
                               "start": triangle_offset, "count": len(mesh)})
        triangle_offset += len(mesh)
        if region >= 0:
            mesh_paths[names[region]].append(path)
    if not triangles:
        raise ValueError("No Group 1 target render geometry")
    camera_prim = stage.GetPrimAtPath(mount_prim + "/Inspector/InspectionCamera")
    camera = UsdGeom.Camera(camera_prim)
    cache = UsdGeom.XformCache()
    body = stage.GetPrimAtPath(mount_prim + "/Inspector")
    camera_to_body = np.asarray(cache.GetLocalToWorldTransform(camera_prim)
                                * cache.GetLocalToWorldTransform(body).GetInverse())
    focal = float(camera.GetFocalLengthAttr().Get())
    aperture = np.array([camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()])
    from interface.group1.group1_inspector import PROFILE

    # Physical sensor dimensions define the metric, independently of optional image archive downsampling.
    resolution = np.asarray(PROFILE["camera"]["resolution_pixels"], dtype=float)
    source_layers = sorted(layer.realPath for layer in stage.GetUsedLayers() if layer.realPath)
    if provenance["asset"] not in source_layers:
        provenance["asset"] = "custom composition"
    return SurveyGeometry.from_triangles(
        np.concatenate(triangles), labels, sidedness,
        camera_rotation=camera_to_body[:3, :3].T, camera_offset_m=camera_to_body[3, :3],
        tan_half_fov=aperture / (2 * focal), focal_pixels=resolution * focal / aperture,
        region_names=names, sample_order=sample_order,
        provenance={**provenance, "source_layers": source_layers,
                    "mesh_mapping": "current inherited semantic:class and composed mesh coordinates",
                    "mesh_paths": mesh_paths, "triangle_spans": triangle_spans,
                    "sensor_resolution_px": resolution.tolist()},
    )


def _read_region_contract(scene_mode, registry_path=None):
    """Validate each published target's labels; Solar uses the JWST target and its own background only."""
    if scene_mode not in ("jwst", "solar", "roman"):
        raise ValueError(f"Unsupported survey target: {scene_mode}")
    roman = scene_mode == "roman"
    classes = ROMAN_REGION_CLASSES if roman else REGION_CLASSES
    registry_path = Path(registry_path or (ROMAN_REGISTRY if roman else REGION_REGISTRY))
    registry_bytes = registry_path.read_bytes()
    registry = json.loads(registry_bytes)
    if roman:
        if (registry.get("schema_version") != "semantic_labels_v1"
                or registry.get("label_attribute") != "semantic:class"):
            raise ValueError("Unsupported Roman semantic label registry")
        # Roman's solar-array sunshield is not JWST's membrane/boom assembly.
        for region_classes, mask in zip(classes, ("mirror", "solar")):
            for label in region_classes:
                if registry.get("classes", {}).get(label, {}).get("group2_mask") != mask:
                    raise ValueError(f"Roman semantic class contract changed: {label}")
    else:
        if registry.get("schema") != "surface-registry-v2" or registry.get("frame") != "/World":
            raise ValueError("Unsupported Group 1 surface registry")
        for name, region_classes in zip(REGIONS, classes):
            region = next((r for r in registry["regions"] if r["name"] == name + "_survey_zone"), None)
            if region is None or set(region["classes"]) != set(region_classes):
                raise ValueError(f"Group 1 {name} semantic class contract changed")
    return classes, {
        "target": "roman" if roman else "jwst", "asset": ROMAN_ASSET if roman else JWST_ASSET,
        "registry": str(registry_path), "registry_sha256": hashlib.sha256(registry_bytes).hexdigest(),
        "region_classes": dict(zip(REGIONS, classes)),
    }
