"""Read Group 1 semantic mesh surfaces and the configured optical camera into the core survey contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from autonomous.environment.surface_survey import COMPONENT_VISIBILITY_PROFILE, REGIONS, SurveyGeometry
from autonomous.environment.surface_exposure import closed_mesh_normal_signs
from autonomous.environment.segment_nbv_planner import SEGMENT_CLASSES, SEGMENT_REGIONS, TAXONOMY_VERSION
from interface.group1.asset_baseline import asset_path, published_scene_assets
from interface.runtime_assets import published_asset_path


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
                        inspection_mode="total_nbv", enable_region_inspection=False, standoff_m=25.):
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
    geometry = SurveyGeometry.from_triangles(
        np.concatenate(triangles), labels, sidedness,
        camera_rotation=camera_to_body[:3, :3].T, camera_offset_m=camera_to_body[3, :3],
        tan_half_fov=aperture / (2 * focal), focal_pixels=resolution * focal / aperture,
        region_names=names, sample_order=sample_order,
        visibility_profile=COMPONENT_VISIBILITY_PROFILE if names == SEGMENT_REGIONS else 'surface_detail_v1',
        provenance={**provenance, "source_layers": source_layers,
                    "mesh_mapping": "current inherited semantic:class and composed mesh coordinates",
                    "mesh_paths": mesh_paths, "triangle_spans": triangle_spans,
                    "sensor_resolution_px": resolution.tolist()},
    )
    if names == SEGMENT_REGIONS:
        apply_component_surface_scope(geometry, labels, sidedness, standoff_m=standoff_m)
        orient_closed_surface_normals(geometry)
    return geometry


def orient_closed_surface_normals(geometry, exposure=None):
    """Orient optional measurement normals; retain authored topology, coordinates and render data."""
    if geometry.provenance.get("normal_orientation_policy") == "closed-components-outward-v1":
        return
    audit = []
    indexed = {row['mesh_path']: row for row in exposure.mesh_audits} if exposure is not None else {}
    for span in geometry.provenance["triangle_spans"]:
        start, stop = span["start"], span["start"] + span["count"]
        samples = np.flatnonzero((geometry.triangle_ids >= start) & (geometry.triangle_ids < stop))
        if not len(samples):
            continue
        if exposure is None:
            signs, components = closed_mesh_normal_signs(geometry.visibility.triangles[start:stop])
        else:
            signs = exposure.triangle_normal_signs[start:stop]
            components = indexed[span['mesh_path']]['components']
        selected = signs[geometry.triangle_ids[samples] - start]
        geometry.normals[samples] *= selected[:, None]
        audit.append({"mesh_path": span["mesh_path"], "components": components,
                      "flipped_triangle_count": int(np.count_nonzero(signs < 0)),
                      "flipped_sample_count": int(np.count_nonzero(selected < 0))})
    geometry.provenance.update(normal_orientation_policy="closed-components-outward-v1",
                               normal_orientation_audit=audit,
                               normal_orientation_scope="measurement normals only; render topology unchanged")


def apply_component_surface_scope(geometry, triangle_regions, triangle_sidedness, *, standoff_m=25.):
    """Select witnessed exterior samples within each optional family, preserving 512 per family.

    Reviewed mounting tolerances apply only to fingerprinted assets. A changed/custom asset retains its
    original samples and records an explicit unapplied status. Neither path changes G1/G2 render labels.
    """
    from autonomous.environment.surface_exposure import (
        SurfaceExposure, replace_internal_samples, sample_inspectable_exterior,
    )

    path = Path(__file__).with_name('component_surface_scope.json')
    data = path.read_bytes()
    contract = json.loads(data)
    if (contract.get('schema') not in ('jwst-component-surface-scope-v1', 'jwst-component-surface-scope-v2',
                                     'jwst-component-surface-scope-v3')
            or contract.get('samples_per_region') != 512):
        raise ValueError('Unsupported component inspection-surface scope contract')
    if tuple(geometry.region_names) != SEGMENT_REGIONS:
        raise ValueError('Component surface scope requires the optional JWST eight-family geometry')
    if len(geometry.points) != 4096 or any(
            np.count_nonzero(geometry.region == region) != 512 for region in range(len(SEGMENT_REGIONS))):
        raise ValueError('Component surface scope requires exactly 512 samples in every family')
    spans = {span['mesh_path']: span for span in geometry.provenance['triangle_spans']}
    triangles = geometry.visibility.triangles
    mismatches = []
    if hashlib.sha256(np.ascontiguousarray(triangles).tobytes()).hexdigest() != contract['target_triangles_sha256']:
        mismatches.append('target_geometry')
    span_bytes = json.dumps(geometry.provenance['triangle_spans'], sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(span_bytes).hexdigest() != contract['target_mesh_spans_sha256']:
        mismatches.append('target_mesh_spans')
    for name, expected in contract['mesh_fingerprints'].items():
        span = spans.get(name)
        if span is None:
            mismatches.append(name)
            continue
        mesh = triangles[span['start']:span['start'] + span['count']]
        digest = hashlib.sha256(np.ascontiguousarray(mesh).tobytes()).hexdigest()
        if len(mesh) != expected['triangle_count'] or digest != expected['triangles_sha256']:
            mismatches.append(name)
    if geometry.provenance.get('registry_sha256') != contract['asset_registry_sha256']:
        mismatches.append('semantic_registry')
    if mismatches:
        if geometry.provenance.get('inspection_scope'):
            raise ValueError('Cannot change an applied inspection-surface scope to a mismatched asset contract')
        geometry.provenance['inspection_scope_status'] = {
            'applied': False, 'requested_version': contract['version'],
            'reason': 'asset_does_not_match_declared_surface_scope', 'mismatches': mismatches}
        return

    exposure = SurfaceExposure(
        triangles, geometry.provenance['triangle_spans'], contact_pairs=contract['pairs'],
        contact_gap_m=contract['gap_m'], opposition_deg=contract['opposition_deg'],
        boundary_tolerance_m=contract['boundary_tolerance_m'],
        classification_proxies=contract.get('classification_proxies', ()))
    orient_closed_surface_normals(geometry, exposure)
    sampling = sample_inspectable_exterior if contract['schema'].endswith('-v3') else replace_internal_samples
    parameters = {'standoff_m': standoff_m, **contract['witness_sampling']} if sampling is sample_inspectable_exterior else {}
    sampling(geometry, triangle_regions, triangle_sidedness, exposure=exposure,
             version=contract['version'], contract_sha256=hashlib.sha256(data).hexdigest(),
             seed=contract['replacement_seed'], **parameters)
    # Include meshes first sampled during replacement, and report final rather than original row counts.
    audit = []
    for record in exposure.mesh_audits:
        span = spans[record['mesh_path']]
        start, stop = span['start'], span['start'] + span['count']
        rows = np.flatnonzero((geometry.triangle_ids >= start) & (geometry.triangle_ids < stop))
        if len(rows):
            audit.append({**record,
                          'flipped_triangle_count': int(np.count_nonzero(exposure.triangle_normal_signs[start:stop] < 0)),
                          'flipped_sample_count': int(np.count_nonzero(
                              exposure.triangle_normal_signs[geometry.triangle_ids[rows]] < 0))})
    geometry.provenance['normal_orientation_audit'] = audit
    geometry.provenance['inspection_scope_status'] = {'applied': True, 'version': contract['version']}


def jwst_eval_asset():
    """The evaluation mode's JWST root at the pinned published version its wrapper names; only this mode reads the pins."""
    # The evaluation mode composes the same JWST target from that version (labels and zones unchanged).
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES

    names = published_scene_assets(GROUP1_SCENE_FILES["jwst_eval"])
    if len(names) != 1:
        raise ValueError(f"The jwst_eval wrapper must compose exactly one pinned published version; detected {names}")
    return str(published_asset_path(names[0]))


def _read_region_contract(scene_mode, registry_path=None):
    """Validate each published target's labels; Solar and JWST evaluation use the JWST target and its registry."""
    if scene_mode not in ("jwst", "jwst_eval", "solar", "roman"):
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
        "target": "roman" if roman else "jwst",
        "asset": ROMAN_ASSET if roman else jwst_eval_asset() if scene_mode == "jwst_eval" else JWST_ASSET,
        "registry": str(registry_path), "registry_sha256": hashlib.sha256(registry_bytes).hexdigest(),
        "region_classes": dict(zip(REGIONS, classes)),
    }
