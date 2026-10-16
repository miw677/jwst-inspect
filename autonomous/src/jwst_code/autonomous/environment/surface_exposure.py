"""Define optional exterior inspection samples without changing labelled target assets.

Current scope v3 certifies a clear calibrated camera witness for every sampled exterior point. Earlier
explicit contracts retain their geometric enclosure/contact classifier for reproducibility. All source
triangles remain occluders, and neither finite-view rejection nor an open mesh is called a proven solid.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np

from autonomous.environment.surface_survey import aim_camera_rotation

@dataclass
class ExposureClassification:
    """Positive exclusion evidence is separate from unresolved points that must be retained."""

    excluded: np.ndarray
    uncertain: np.ndarray
    records: list[dict]


class SurfaceExposure:
    """Index exact connected components and classify arbitrary points on their source triangles.

    Contact pairs are directed ``(source_mesh, other_mesh)`` pairs, or dictionaries with those names.
    Dictionaries may declare a pair-specific gap; this never enlarges another pair's tolerance.
    A positive gap up to the applicable tolerance counts as assembly contact only for reviewed pairs.
    Other pairs require numerical touching; nearby undeclared gaps are reported as uncertain.
    """

    def __init__(self, triangles, triangle_spans, *, contact_pairs=(), contact_gap_m=1e-5,
                 opposition_deg=.1, boundary_tolerance_m=1e-10, classification_proxies=()):
        self.triangles = np.asarray(triangles, dtype=np.float64)
        if (self.triangles.ndim != 3 or self.triangles.shape[1:] != (3, 3)
                or not len(self.triangles) or not np.isfinite(self.triangles).all()):
            raise ValueError('Exposure geometry must be finite nonempty triangles')
        if (not 0 < boundary_tolerance_m <= contact_gap_m < 1
                or not 0 < opposition_deg < 90):
            raise ValueError('Exposure distance and opposition tolerances must be positive and bounded')
        self.contact_gap_m = float(contact_gap_m)
        self.opposition_deg = float(opposition_deg)
        self.boundary_tolerance_m = max(float(boundary_tolerance_m),
                                        128 * np.finfo(float).eps * max(1., np.abs(self.triangles).max()))
        self.contact_pair_gaps = {}
        for pair in contact_pairs:
            names = (pair['source_mesh'], pair['other_mesh']) if isinstance(pair, dict) else tuple(pair)
            gap = float(pair.get('gap_m', contact_gap_m)) if isinstance(pair, dict) else self.contact_gap_m
            if (len(names) != 2 or not all(isinstance(name, str) and name for name in names)
                    or not self.boundary_tolerance_m <= gap < 1 or names in self.contact_pair_gaps):
                raise ValueError('Contact pairs require unique mesh names and finite bounded gaps')
            self.contact_pair_gaps[names] = gap
        self.contact_pairs = frozenset(self.contact_pair_gaps)
        self.maximum_contact_gap_m = max([self.contact_gap_m, *self.contact_pair_gaps.values()])
        self.geometry_sha256 = hashlib.sha256(np.ascontiguousarray(self.triangles).tobytes()).hexdigest()
        cross = np.cross(self.triangles[:, 1] - self.triangles[:, 0],
                         self.triangles[:, 2] - self.triangles[:, 0])
        self.triangle_areas = np.linalg.norm(cross, axis=1) / 2
        self.triangle_normals = np.divide(cross, 2 * self.triangle_areas[:, None],
                                          out=np.zeros_like(cross), where=self.triangle_areas[:, None] > 0)
        self.triangle_normal_signs = np.ones(len(self.triangles))
        self.triangle_component_ids = np.full(len(self.triangles), -1, dtype=int)
        self.components, self.mesh_audits = [], []
        names = set()
        for span in triangle_spans:
            start, count, name = int(span['start']), int(span['count']), span['mesh_path']
            if (name in names or start < 0 or count < 1 or start + count > len(self.triangles)
                    or np.any(self.triangle_component_ids[start:start + count] != -1)):
                raise ValueError('Triangle spans must name unique meshes and partition target triangles')
            names.add(name)
            audit = []
            for ids, properties in _exact_components(self.triangles[start:start + count]):
                global_ids = ids + start
                component_id = len(self.components)
                self.triangle_component_ids[global_ids] = component_id
                if properties['normal_flipped']:
                    self.triangle_normal_signs[global_ids] = -1
                tri = self.triangles[global_ids]
                self.components.append({'mesh_path': name, 'triangle_ids': global_ids,
                                        'low': tri.min(axis=(0, 1)), 'high': tri.max(axis=(0, 1)),
                                        'component_id': component_id, **properties})
                audit.append({'first_triangle': int(ids[0]), 'triangle_count': len(ids),
                              'triangle_indices_sha256': hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                              'component_id': component_id, **properties})
            self.mesh_audits.append({'mesh_path': name, 'components': audit})
        if np.any(self.triangle_component_ids < 0):
            raise ValueError('Triangle spans must cover all target triangles')
        if any(name not in names for pair in self.contact_pairs for name in pair):
            raise ValueError('Contact scope names a mesh absent from this geometry')
        self.triangle_normals *= self.triangle_normal_signs[:, None]
        self._cosine = math.cos(math.radians(self.opposition_deg))
        self.classification_proxies, self.proxy_audits = self._build_classification_proxies(
            classification_proxies, triangle_spans)

    def _build_classification_proxies(self, definitions, spans):
        """Close only declared, fingerprinted triangular gaps in a separate classification solid.

        Original coordinates, normal orientation and visibility triangles never use these closures.
        Every patch vertex must already be a mesh vertex; exact topology must verify a closed solid.
        """
        spans = {row['mesh_path']: row for row in spans}
        proxies, audits, names = [], [], set()
        for definition in definitions:
            name, proxy_id = definition['mesh_path'], definition['proxy_id']
            if name not in spans or name in names or not isinstance(proxy_id, str) or not proxy_id:
                raise ValueError('Classification proxies must uniquely name an existing reviewed mesh')
            names.add(name)
            span = spans[name]
            mesh = self.triangles[span['start']:span['start'] + span['count']]
            digest = hashlib.sha256(np.ascontiguousarray(mesh).tobytes()).hexdigest()
            if (definition['triangle_count'] != len(mesh) or definition['triangles_sha256'] != digest):
                raise ValueError('Classification proxy fingerprint does not match original mesh')
            patch = np.asarray(definition['closure_triangle_m'], dtype=float)
            if patch.shape != (3, 3) or not np.isfinite(patch).all():
                raise ValueError('Classification proxy requires one finite triangular closure')
            vertices = mesh.reshape(-1, 3)
            if not all(np.any(np.all(vertices == vertex, axis=1)) for vertex in patch):
                raise ValueError('Classification proxy closure must reuse exact original vertices')
            area = float(np.linalg.norm(np.cross(patch[1] - patch[0], patch[2] - patch[0])) / 2)
            longest = float(np.linalg.norm(patch - np.roll(patch, 1, axis=0), axis=1).max())
            width = 2 * area / max(longest, 1e-30)
            if (not 0 < area <= definition['maximum_patch_area_m2']
                    or not 0 < width <= definition['maximum_opening_width_m']):
                raise ValueError('Classification proxy closure exceeds its reviewed bounds')
            solid = np.concatenate((mesh, patch[None]))
            components = list(_exact_components(solid))
            if (len(components) != 1 or not components[0][1]['closed_chain']
                    or not components[0][1]['orientation_usable']):
                raise ValueError('Classification proxy does not close one consistently oriented solid')
            original_components = np.unique(self.triangle_component_ids[
                span['start']:span['start'] + span['count']])
            proxies.append({'mesh_path': name, 'proxy_id': proxy_id, 'classification_triangles': solid,
                            'component_id': -1 - len(proxies), 'source_component_ids': original_components,
                            'low': solid.min(axis=(0, 1)), 'high': solid.max(axis=(0, 1)),
                            **components[0][1]})
            audits.append({**definition, 'patch_area_m2': area, 'opening_width_m': width,
                           'classification_triangles_sha256': hashlib.sha256(solid.tobytes()).hexdigest(),
                           'purpose': 'declared assembly enclosure for sampling only; render and rays unchanged'})
        return proxies, audits

    def classify(self, points, triangle_ids, double_sided):
        """Test other components only, with broadphase AABBs followed by geometric evidence.

        Strict inside uses nonzero integer winding and distance above numerical boundary tolerance.
        The optical ray tracer's endpoint exclusion is deliberately unrelated to this predicate.
        """
        points = np.asarray(points, dtype=float)
        ids = np.asarray(triangle_ids)
        sides = np.asarray(double_sided, dtype=bool)
        if (points.ndim != 2 or points.shape[1:] != (3,) or ids.shape != (len(points),)
                or sides.shape != ids.shape or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0) or np.any(ids >= len(self.triangles)) or not np.isfinite(points).all()):
            raise ValueError('Exposure classification requires finite points and valid source triangle IDs')
        source = self.triangle_component_ids[ids]
        records = [{'source_component_id': int(component), 'status': 'retained',
                    'witnesses': [], 'uncertainties': []} for component in source]
        contacts = [[[], []] for _ in points]
        excluded = np.zeros(len(points), dtype=bool)
        batch_low, batch_high = (points.min(axis=0), points.max(axis=0)) if len(points) else (None, None)
        for component in (*self.components, *self.classification_proxies):
            if not component['closed_chain']:
                continue
            if (not len(points) or np.any(batch_high < component['low'] - self.maximum_contact_gap_m)
                    or np.any(batch_low > component['high'] + self.maximum_contact_gap_m)):
                continue
            own = np.isin(source, component.get('source_component_ids', [component['component_id']]))
            possible = np.flatnonzero(~own & ~excluded
                                      & np.all(points >= component['low'] - self.maximum_contact_gap_m, axis=1)
                                      & np.all(points <= component['high'] + self.maximum_contact_gap_m, axis=1))
            if not len(possible):
                continue
            proxy = 'proxy_id' in component
            triangles = (component['classification_triangles'] if proxy else
                         self.triangles[component['triangle_ids']])
            for row in possible:
                point = points[row]
                distance = _surface_distance(point, triangles)
                witness = {'other_mesh': component['mesh_path'],
                           'other_component_id': component['component_id'], 'distance_m': distance}
                if proxy:
                    witness['classification_proxy_id'] = component['proxy_id']
                if distance > self.boundary_tolerance_m:
                    winding = _winding(point, triangles)
                    integer = int(np.rint(winding))
                    if abs(winding - integer) <= 1e-5 and integer != 0:
                        records[row].update(status='declared_proxy_enclosure' if proxy else 'closed_chain_enclosure',
                                            witnesses=[{**witness, 'winding': winding}])
                        excluded[row] = True
                        continue
                    if abs(winding - integer) > 1e-5:
                        records[row]['uncertainties'].append({**witness, 'reason': 'noninteger_winding',
                                                              'winding': winding})
                else:
                    records[row]['uncertainties'].append({**witness, 'reason': 'numerical_boundary'})
                source_name = self.components[source[row]]['mesh_path']
                gap = self.contact_pair_gaps.get((source_name, component['mesh_path']), self.contact_gap_m)
                if not proxy and distance <= gap and component['orientation_usable']:
                    for side in range(2 if sides[row] else 1):
                        normal = self.triangle_normals[ids[row]] * (1 if side == 0 else -1)
                        accepted, uncertain = self._contact(point, normal, int(source[row]), component)
                        contacts[row][side].extend(accepted)
                        records[row]['uncertainties'].extend(uncertain)
        for row, record in enumerate(records):
            if excluded[row]:
                continue
            if contacts[row][0] and (not sides[row] or contacts[row][1]):
                record.update(status='opposed_contact', witnesses=contacts[row][0] + contacts[row][1])
                excluded[row] = True
            elif record['uncertainties']:
                record['status'] = 'uncertain'
        uncertain = np.asarray([record['status'] == 'uncertain' for record in records], dtype=bool)
        return ExposureClassification(excluded, uncertain, records)

    def _contact(self, point, normal, source_component, other):
        """Require a facing projected triangle ahead of this side, never a thin solid's back face."""
        ids = other['triangle_ids']
        ids = ids[self.triangle_normals[ids] @ normal <= -self._cosine]
        if not len(ids):
            return [], []
        triangles = self.triangles[ids]
        source_name = self.components[source_component]['mesh_path']
        pair = source_name, other['mesh_path']
        gap = self.contact_pair_gaps.get(pair, self.contact_gap_m)
        distance = np.einsum('ij,ij->i', point - triangles[:, 0], self.triangle_normals[ids])
        projected = point - distance[:, None] * self.triangle_normals[ids]
        barycentric = _projected_barycentric(projected, triangles)
        ahead = (projected - point) @ normal
        matches = np.flatnonzero(np.all(barycentric >= -1e-12, axis=1)
                                 & (np.abs(distance) <= gap)
                                 & (ahead >= -self.boundary_tolerance_m))
        reviewed = pair in self.contact_pairs
        accepted, uncertain = [], []
        for index in matches:
            record = {'other_mesh': other['mesh_path'], 'other_component_id': other['component_id'],
                      'other_triangle_id': int(ids[index]), 'signed_plane_distance_m': float(distance[index]),
                      'outward_gap_m': float(ahead[index]), 'reviewed_contact_pair': reviewed,
                      'contact_gap_limit_m': gap}
            if reviewed or abs(distance[index]) <= self.boundary_tolerance_m:
                accepted.append(record)
            else:
                uncertain.append({**record, 'reason': 'undeclared_positive_contact_gap'})
        return accepted, uncertain


def replace_internal_samples(geometry, triangle_regions, triangle_sidedness, *, version, contract_sha256,
                             seed=23018, exposure=None, contact_pairs=(), max_attempts_per_sample=1000,
                             contact_gap_m=1e-5, opposition_deg=.1, boundary_tolerance_m=1e-10):
    """Atomically refill positively excluded slots from area-uniform same-family proposals.

    Retained original rows and normalization weights are unchanged. Rejection sampling does not integrate
    eligible area; neither accepted counts nor the stopping-dependent proposal ratio are an area estimate.
    """
    if type(max_attempts_per_sample) is not int or max_attempts_per_sample < 1:
        raise ValueError('Replacement attempts per sample must be a positive integer')
    if type(seed) is not int or seed < 0 or not version or not contract_sha256:
        raise ValueError('Sampling scope requires a nonnegative seed and explicit version/contract identity')
    if exposure is None:
        exposure = SurfaceExposure(geometry.visibility.triangles, geometry.provenance['triangle_spans'],
                                   contact_pairs=contact_pairs, contact_gap_m=contact_gap_m,
                                   opposition_deg=opposition_deg, boundary_tolerance_m=boundary_tolerance_m)
    elif not np.array_equal(exposure.triangles, geometry.visibility.triangles):
        raise ValueError('Exposure index does not match survey geometry')
    labels = np.asarray(triangle_regions)
    sides = np.asarray(triangle_sidedness, dtype=bool)
    if labels.shape != (len(exposure.triangles),) or sides.shape != labels.shape:
        raise ValueError('Every target triangle requires a region and sidedness')
    parameters = {'replacement_seed': seed, 'max_attempts_per_sample': max_attempts_per_sample,
                  'contact_gap_m': exposure.contact_gap_m, 'opposition_deg': exposure.opposition_deg,
                  'boundary_tolerance_m': exposure.boundary_tolerance_m,
                  'contact_pairs': [list(pair) for pair in sorted(exposure.contact_pairs)],
                  'contact_pair_gaps': [{'source_mesh': pair[0], 'other_mesh': pair[1], 'gap_m': gap}
                                       for pair, gap in sorted(exposure.contact_pair_gaps.items())],
                  'classification_proxies': exposure.proxy_audits}
    inputs = {'geometry_sha256': exposure.geometry_sha256,
              'triangle_regions_sha256': hashlib.sha256(labels.astype('<i8').tobytes()).hexdigest(),
              'triangle_sidedness_sha256': hashlib.sha256(sides.tobytes()).hexdigest()}
    previous = geometry.provenance.get('inspection_scope')
    if previous:
        if (previous.get('version') == version and previous.get('contract_sha256') == contract_sha256
                and previous.get('parameters') == parameters and previous.get('inputs') == inputs
                and geometry.provenance.get('sample_set_sha256') == surface_sample_hash(geometry)):
            return previous
        raise ValueError('Cannot change or layer a sampling scope after it has been applied')
    original_hash = surface_sample_hash(geometry)
    classification = exposure.classify(geometry.points, geometry.triangle_ids, geometry.double_sided)
    fields = ('points', 'normals', 'triangle_ids', 'barycentric', 'double_sided')
    staged = {name: getattr(geometry, name).copy() for name in fields}
    replacements, regions = [], {}
    for region, name in enumerate(geometry.region_names):
        slots = np.flatnonzero(geometry.region == region)
        pending = slots[classification.excluded[slots]]
        pool = np.flatnonzero((labels == region) & (exposure.triangle_areas > 1e-12))
        if not len(pool) or not len(slots):
            raise ValueError(f'No usable labelled surface samples for {name}')
        cumulative = np.cumsum(exposure.triangle_areas[pool])
        rng = np.random.default_rng(np.random.SeedSequence([seed, region]))
        attempts, rejected, uncertain_draws, duplicate_draws = 0, 0, 0, 0
        for slot in pending:
            original = classification.records[int(slot)]
            for _ in range(max_attempts_per_sample):
                attempts += 1
                triangle = int(pool[np.searchsorted(cumulative, rng.random() * cumulative[-1])])
                uv = rng.random(2)
                root = math.sqrt(uv[0])
                barycentric = np.array((1 - root, root * (1 - uv[1]), root * uv[1]))
                point = barycentric @ exposure.triangles[triangle]
                trial = exposure.classify(point[None], np.array([triangle]), np.array([sides[triangle]]))
                if trial.excluded[0] or trial.uncertain[0]:
                    rejected += int(trial.excluded[0])
                    uncertain_draws += int(trial.uncertain[0])
                    continue
                if np.any(np.linalg.norm(staged['points'][slots] - point, axis=1) <= 1e-10):
                    duplicate_draws += 1
                    continue
                staged['points'][slot] = point
                staged['normals'][slot] = exposure.triangle_normals[triangle]
                staged['triangle_ids'][slot] = triangle
                staged['barycentric'][slot] = barycentric
                staged['double_sided'][slot] = sides[triangle]
                replacements.append({'sample_id': int(slot), 'region': name,
                                     'old_triangle_id': int(geometry.triangle_ids[slot]),
                                     'old_barycentric': geometry.barycentric[slot].tolist(),
                                     'reason': original['status'],
                                     'source_component_id': original['source_component_id'],
                                     'witnesses': original['witnesses'], 'new_triangle_id': triangle,
                                     'new_component_id': int(exposure.triangle_component_ids[triangle]),
                                     'new_barycentric': barycentric.tolist()})
                break
            else:
                raise ValueError(f'Exposure sampling exhausted {max_attempts_per_sample} attempts for {name}; '
                                 'original sample geometry was not changed')
        regions[name] = {'sample_count': len(slots), 'replaced_sample_count': len(pending),
                         'enclosed_sample_count': sum(classification.records[int(i)]['status'] ==
                                                      'closed_chain_enclosure' for i in slots),
                         'proxy_enclosed_sample_count': sum(classification.records[int(i)]['status'] ==
                                                            'declared_proxy_enclosure' for i in slots),
                         'contact_sample_count': sum(classification.records[int(i)]['status'] ==
                                                     'opposed_contact' for i in slots),
                         'uncertain_retained_count': int(classification.uncertain[slots].sum()),
                         'proposal_count': attempts, 'excluded_proposal_count': rejected,
                         'uncertain_proposal_count': uncertain_draws, 'duplicate_proposal_count': duplicate_draws,
                         'eligible_area_m2': None}
    # Commit only after every region has enough independently eligible replacements.
    for name, values in staged.items():
        getattr(geometry, name)[:] = values
    scope = {'version': version, 'contract_sha256': contract_sha256,
             'policy': 'closed-components-declared-assembly-proxies-and-contact-point-rejection-v2',
             'parameters': parameters, 'inputs': inputs, 'original_sample_set_sha256': original_hash,
             'sample_count': len(geometry.points), 'replaced_sample_count': len(replacements),
             'regions': regions, 'replacements': replacements,
             'uncertain_retained': [{'sample_id': i, **record} for i, record in enumerate(classification.records)
                                    if classification.uncertain[i]],
             'component_audit': exposure.mesh_audits,
             'coverage_metric': 'eligible_sample_count_fraction', 'eligible_area_m2': None,
             'eligible_area_method': 'not_integrated_point_rejection',
             'occluders': 'all original target triangles retained; opaque two-sided measurement model',
             'interpretation': 'finite geometric sample scope; no candidate visibility filtering '
                               'or reachability guarantee'}
    geometry.provenance.update(
        inspection_scope=scope, labelled_area_m2=dict(geometry.provenance.get('area_m2', {})),
        weight_basis='original_labelled_area_per_sample_normalization_only',
        coverage_metric='eligible_sample_count_fraction', eligible_area_m2=None,
        eligible_area_method='not_integrated_point_rejection',
        denominator='fixed equal-weight regional samples excluding confirmed enclosure and declared contact; '
                    'uncertain original samples retained; area_m2 remains original labelled geometry area')
    geometry.provenance['sample_set_sha256'] = surface_sample_hash(geometry)
    return scope


def sample_inspectable_exterior(geometry, triangle_regions, triangle_sidedness, *, exposure,
                               version, contract_sha256, standoff_m, seed=23019,
                               shell_directions=96, max_proposals_per_region=32768):
    """Freeze a regional exterior population with a real clear-view witness for every point.

    This is an explicitly bounded inspection scope, not a claim that a finite camera search proves
    every omitted face internal. Same-family proposals may move from a hidden membrane layer to an
    exposed layer, but always retain the destination triangle's actual mesh and semantic identity.
    All original opaque triangles remain present for every witness and subsequent measurement ray.
    """
    from copy import copy

    if (not np.isfinite(standoff_m) or standoff_m <= 0 or type(shell_directions) is not int
            or shell_directions < 6 or type(max_proposals_per_region) is not int
            or max_proposals_per_region < 512 or type(seed) is not int or seed < 0
            or not version or not contract_sha256):
        raise ValueError('Exterior sampling requires a positive shell, bounded search and scope identity')
    triangles = geometry.visibility.triangles
    labels, sides = np.asarray(triangle_regions), np.asarray(triangle_sidedness, dtype=bool)
    if (not np.array_equal(exposure.triangles, triangles) or labels.shape != (len(triangles),)
            or sides.shape != labels.shape):
        raise ValueError('Exterior sampling requires matching triangles, family labels and sidedness')
    parameters = {'replacement_seed': seed, 'shell_directions': shell_directions,
                  'max_proposals_per_region': max_proposals_per_region, 'standoff_m': float(standoff_m),
                  'visibility_profile': geometry.visibility_profile,
                  'view_aim': 'area-weighted family centroid', 'sample_count_per_region': 512,
                  'confirmed_internal_veto': 'closed-chain enclosure, declared proxy enclosure and opposed contacts',
                  'contact_gap_m': exposure.contact_gap_m, 'opposition_deg': exposure.opposition_deg,
                  'boundary_tolerance_m': exposure.boundary_tolerance_m,
                  'contact_pair_gaps': [{'source_mesh': pair[0], 'other_mesh': pair[1], 'gap_m': gap}
                                       for pair, gap in sorted(exposure.contact_pair_gaps.items())],
                  'classification_proxies': exposure.proxy_audits}
    inputs = {'geometry_sha256': exposure.geometry_sha256,
              'triangle_regions_sha256': hashlib.sha256(labels.astype('<i8').tobytes()).hexdigest(),
              'triangle_sidedness_sha256': hashlib.sha256(sides.tobytes()).hexdigest(),
              'camera_sha256': hashlib.sha256(b''.join(np.asarray(value, dtype='<f8').tobytes() for value in
                  (geometry.camera_rotation, geometry.camera_offset_m, geometry.tan_half_fov,
                   geometry.focal_pixels))).hexdigest()}
    previous = geometry.provenance.get('inspection_scope')
    if previous:
        if (previous.get('version') == version and previous.get('contract_sha256') == contract_sha256
                and previous.get('parameters') == parameters and previous.get('inputs') == inputs
                and geometry.provenance.get('sample_set_sha256') == surface_sample_hash(geometry)
                and previous.get('witness_sha256') == _witness_hash(geometry.provenance.get('inspection_witnesses'))):
            return previous
        raise ValueError('Cannot change or layer an exterior sampling scope after it has been applied')
    original_hash = surface_sample_hash(geometry)
    fields = ('points', 'normals', 'triangle_ids', 'barycentric', 'double_sided')
    staged = {name: getattr(geometry, name).copy() for name in fields}
    witness_ids = np.full(len(geometry.points), -1, dtype=int)
    positions, aims, rotations, replacements, regions = [], [], [], [], {}
    index = np.arange(shell_directions)
    z = 1 - 2 * (index + .5) / shell_directions
    azimuth = index * math.pi * (3 - math.sqrt(5))
    radial = np.sqrt(1 - z * z)
    directions = np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), z))
    half = len(index) // 2
    order = np.column_stack((index[:half], index[half:2 * half])).ravel()
    order = np.concatenate((order, index[2 * half:]))
    shell = np.vstack((np.eye(3), -np.eye(3), directions[order])) * standoff_m

    def witnesses(points, normals, sidedness, triangle_ids, view_ids):
        """Use the same calibrated optical and finite-ray rule as real regional observations."""
        trial = copy(geometry)
        trial.points, trial.normals, trial.double_sided = points, normals, sidedness
        assigned = np.full(len(points), -1, dtype=int)
        # The optical ray's 10-micrometre endpoint tolerance is not evidence of exterior geometry.
        # Explicit enclosure/contact classification therefore vetoes even a nominally clear ray.
        classification = exposure.classify(points, triangle_ids, sidedness)
        assigned[classification.excluded] = -2
        for view in view_ids:
            pending = np.flatnonzero(assigned == -1)
            if not len(pending):
                break
            visible = trial.visible_sample_pairs(positions[view], rotations[view], pending)
            assigned[pending[visible]] = view
        return assigned, classification

    for region, name in enumerate(geometry.region_names):
        slots = np.flatnonzero(geometry.region == region)
        pool = np.flatnonzero((labels == region) & (exposure.triangle_areas > 1e-12))
        if len(slots) != 512 or not len(pool):
            raise ValueError(f'Exterior sampling requires 512 samples and a labelled surface for {name}')
        areas = exposure.triangle_areas[pool]
        cumulative = np.cumsum(areas)
        center = np.average(triangles[pool].mean(axis=1), weights=areas, axis=0)
        view_ids = np.arange(len(positions), len(positions) + len(shell))
        for position in shell:
            positions.append(position)
            aims.append(center)
            rotations.append(aim_camera_rotation(geometry, position, center))
        assigned, original_classification = witnesses(
            geometry.points[slots], geometry.normals[slots], geometry.double_sided[slots],
            geometry.triangle_ids[slots], view_ids)
        witness_ids[slots] = assigned
        pending = slots[assigned < 0]
        original_pending = pending.copy()
        rng = np.random.default_rng(np.random.SeedSequence([seed, region]))
        proposals, rejected, duplicates = 0, 0, 0
        while len(pending) and proposals < max_proposals_per_region:
            count = min(max(512, len(pending) * 4), max_proposals_per_region - proposals)
            selected = pool[np.searchsorted(cumulative, rng.random(count) * cumulative[-1])]
            uv = rng.random((count, 2))
            root = np.sqrt(uv[:, 0])
            barycentric = np.column_stack((1 - root, root * (1 - uv[:, 1]), root * uv[:, 1]))
            points = np.einsum('ij,ijk->ik', barycentric, triangles[selected])
            normals = exposure.triangle_normals[selected]
            assigned, _ = witnesses(points, normals, sides[selected], selected, view_ids)
            proposals += count
            rejected += int(np.count_nonzero(assigned < 0))
            accepted = 0
            for proposal in np.flatnonzero(assigned >= 0):
                if accepted == len(pending):
                    break
                slot = int(pending[accepted])
                point = points[proposal]
                if np.any(np.linalg.norm(staged['points'] - point, axis=1) <= 1e-10):
                    duplicates += 1
                    continue
                triangle = int(selected[proposal])
                staged['points'][slot], staged['normals'][slot] = point, normals[proposal]
                staged['triangle_ids'][slot], staged['barycentric'][slot] = triangle, barycentric[proposal]
                staged['double_sided'][slot], witness_ids[slot] = sides[triangle], assigned[proposal]
                original = original_classification.records[int(np.searchsorted(slots, slot))]
                reason = original['status'] if original['status'] in (
                    'closed_chain_enclosure', 'declared_proxy_enclosure', 'opposed_contact') else (
                    'no_clear_view_in_declared_exterior_inspection_scope')
                replacements.append({'sample_id': slot, 'region': name,
                    'old_triangle_id': int(geometry.triangle_ids[slot]),
                    'old_barycentric': geometry.barycentric[slot].tolist(),
                    'reason': reason, 'classification_witnesses': original['witnesses'],
                    'new_triangle_id': triangle, 'new_barycentric': barycentric[proposal].tolist()})
                accepted += 1
            pending = pending[accepted:]
        if len(pending):
            raise ValueError(f'Exterior scope has insufficient clear surface for {name} after {proposals} '
                             'proposals; original sample geometry was not changed')
        regions[name] = {'sample_count': len(slots), 'replaced_sample_count': len(original_pending),
                         'retained_sample_count': len(slots) - len(original_pending),
                         'confirmed_internal_or_contact_count': int(original_classification.excluded.sum()),
                         'witnessed_sample_count': len(slots), 'proposal_count': proposals,
                         'no_clear_view_proposal_count': rejected, 'duplicate_proposal_count': duplicates,
                         'eligible_area_m2': None}
    used, remapped = np.unique(witness_ids, return_inverse=True)
    witnesses = {'positions_m': np.asarray(positions)[used].tolist(), 'aim_points_m': np.asarray(aims)[used].tolist(),
                 'body_rotations': np.asarray(rotations)[used].tolist(), 'sample_view_ids': remapped.tolist(),
                 'standoff_m': float(standoff_m), 'visibility_profile': geometry.visibility_profile,
                 'policy': 'same calibrated optics and full original-mesh occlusion as observations'}
    # No point or denominator is changed until all eight families have complete witness evidence.
    for name, values in staged.items():
        getattr(geometry, name)[:] = values
    scope = {'version': version, 'contract_sha256': contract_sha256,
             'policy': 'same-family-outer-surface-clear-view-witnesses-v3',
             'parameters': parameters, 'inputs': inputs, 'original_sample_set_sha256': original_hash,
             'sample_count': len(geometry.points), 'replaced_sample_count': len(replacements),
             'regions': regions, 'replacements': replacements, 'witness_sha256': _witness_hash(witnesses),
             'coverage_metric': 'eligible_sample_count_fraction', 'eligible_area_m2': None,
             'occluders': 'all original target triangles retained, opaque and two-sided',
             'interpretation': 'sampled exterior surfaces visible from the declared inspection shell; '
                               'a missing finite witness does not prove a point physically internal; '
                               'witness predictions never count as observations'}
    geometry.provenance.update(inspection_scope=scope, inspection_witnesses=witnesses,
        labelled_area_m2=dict(geometry.provenance.get('area_m2', {})),
        weight_basis='original_labelled_area_per_sample_normalization_only',
        coverage_metric='eligible_sample_count_fraction', eligible_area_m2=None,
        eligible_area_method='not_integrated_clear_view_rejection',
        denominator='512 fixed equal-weight clear-view exterior samples per semantic family; '
                    'source fine labels remain unchanged; area_m2 is original labelled geometry area')
    geometry.provenance['sample_set_sha256'] = surface_sample_hash(geometry)
    return scope


def _witness_hash(witnesses):
    """Guard cached clear-view evidence together with the immutable sample population."""
    import json

    return hashlib.sha256(json.dumps(witnesses, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def closed_mesh_normal_signs(triangles):
    """Return existing orientation-audit fields using the same exact topology as exposure classification."""
    triangles = np.asarray(triangles, dtype=float)
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 3)
            or not len(triangles) or not np.isfinite(triangles).all()):
        raise ValueError('Mesh normal orientation requires finite nonempty triangles')
    signs, audit = np.ones(len(triangles)), []
    for ids, properties in _exact_components(triangles):
        if properties['normal_flipped']:
            signs[ids] = -1
        audit.append({'first_triangle': int(ids[0]), 'triangle_count': len(ids),
                      'triangle_indices_sha256': hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                      **properties})
    return signs, audit


def surface_sample_hash(geometry):
    """Identify immutable sample arrays independently of later candidate-view exports."""
    digest = hashlib.sha256()
    for name in ('points', 'normals', 'region', 'weights_m2', 'double_sided', 'triangle_ids', 'barycentric'):
        array = np.ascontiguousarray(getattr(geometry, name))
        digest.update(f'{name}:{array.dtype}:{array.shape}\n'.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _exact_components(triangles):
    """Group exact-coordinate edges; never weld cracks or repair nonmanifold input into closed solids."""
    _, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    directed = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
    signs = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    direction_sum = np.bincount(inverse, weights=signs, minlength=len(edges))
    order = np.argsort(inverse, kind='stable')
    starts = np.concatenate(([0], np.cumsum(counts)))
    parents = np.arange(len(triangles))
    edge_faces = order // 3
    while True:
        previous = parents.copy()
        roots = parents[edge_faces]
        minimum = np.minimum.reduceat(roots, starts[:-1])
        np.minimum.at(parents, roots, np.repeat(minimum, counts))
        parents = parents[parents]
        if np.array_equal(previous, parents):
            break
    order = np.argsort(parents, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(parents[order])) + 1)
    for ids in groups:
        used_edges = np.unique(inverse.reshape(-1, 3)[ids])
        closed = bool(np.all(counts[used_edges] == 2))
        consistent = bool(np.all(direction_sum[used_edges] == 0))
        local = triangles[ids] - triangles[ids].mean(axis=(0, 1))
        cross = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
        scale = float(np.ptp(local, axis=(0, 1)).max())
        degenerate = int(np.count_nonzero(np.linalg.norm(cross, axis=1) <=
                                          max(scale ** 2 * 1e-15, 1e-28)))
        volume = float(np.einsum('ij,ij->i', local[:, 0], np.cross(local[:, 1], local[:, 2])).sum() / 6)
        chain = closed and consistent and not degenerate
        oriented = chain and abs(volume) > max(scale ** 3 * 1e-12, 1e-18)
        yield ids, {'closed': closed, 'consistent_winding': consistent, 'closed_chain': chain,
                    'degenerate_triangles': degenerate, 'signed_volume_m3': volume,
                    'orientation_usable': oriented, 'normal_flipped': oriented and volume < 0}


def _winding(point, triangles):
    """Compute signed solid angle / 4pi; any stable nonzero integer gives closed-chain enclosure."""
    a, b, c = np.moveaxis(triangles - point, 1, 0)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum('ij,ij->i', a, np.cross(b, c))
    denominator = (la * lb * lc + np.einsum('ij,ij->i', a, b) * lc
                   + np.einsum('ij,ij->i', b, c) * la + np.einsum('ij,ij->i', c, a) * lb)
    return float(np.arctan2(numerator, denominator).sum() / (2 * np.pi))


def _projected_barycentric(points, triangles):
    """Return planar projection coordinates; degenerate triangles deliberately produce NaNs."""
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    delta = points - triangles[:, 0]
    aa = np.einsum('ij,ij->i', first, first)
    ab = np.einsum('ij,ij->i', first, second)
    bb = np.einsum('ij,ij->i', second, second)
    da = np.einsum('ij,ij->i', delta, first)
    db = np.einsum('ij,ij->i', delta, second)
    determinant = aa * bb - ab * ab
    u = np.divide(da * bb - db * ab, determinant, out=np.full_like(aa, np.nan), where=determinant > 0)
    v = np.divide(db * aa - da * ab, determinant, out=np.full_like(aa, np.nan), where=determinant > 0)
    return np.column_stack((1 - u - v, u, v))


def _surface_distance(point, triangles):
    """Minimum actual point-to-triangle distance including edge and vertex closest points."""
    barycentric = _projected_barycentric(np.broadcast_to(point, (len(triangles), 3)), triangles)
    projected = np.einsum('ij,ijk->ik', barycentric, triangles)
    distance = np.where(np.all(barycentric >= 0, axis=1), np.linalg.norm(projected - point, axis=1), np.inf)
    for first, second in ((0, 1), (1, 2), (2, 0)):
        start, edge = triangles[:, first], triangles[:, second] - triangles[:, first]
        length2 = np.einsum('ij,ij->i', edge, edge)
        t = np.clip(np.divide(np.einsum('ij,ij->i', point - start, edge), length2,
                              out=np.zeros_like(length2), where=length2 > 0), 0., 1.)
        distance = np.minimum(distance, np.linalg.norm(point - start - t[:, None] * edge, axis=1))
    return float(distance.min())
