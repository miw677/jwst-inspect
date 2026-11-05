"""Compare the published Group 1 scene with the live Factory ingestion stage.

Opt-in nominal gate. Takes a plain-data baseline BEFORE SceneManager.load,
then checks the live stage after SemanticManager.apply and stage updates.
Never writes USD assets. This verifies preservation, not source optical truth.
"""
import csv
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    """Write through a temporary file and rename, so a concurrent reader (another shard
    hashing ingestion_live.json into its frame metadata) never sees a partial file."""
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2))
    os.replace(temp, path)


def snapshot(stage, attribute):
    from pxr import Usd, UsdGeom, UsdShade
    errors = [str(e) for e in stage.GetCompositionErrors()]
    if errors:
        raise ValueError(f'Composition errors: {errors}')
    result = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        attr = prim.GetAttribute(attribute)
        api = UsdShade.MaterialBindingAPI(prim)
        subsets = api.GetMaterialBindSubsets()
        bindings = {}
        for target in [prim] + [s.GetPrim() for s in subsets]:
            for purpose in ('', 'preview', 'full'):
                material, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial(purpose)
                bindings[str(target.GetPath()) + '|' + (purpose or 'allPurpose')] = str(material.GetPath()) if material else ''
        inherited = set()
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            labels = ancestor.GetAttribute('semantics:labels:class')
            if labels:
                inherited.update(str(x) for x in (labels.Get() or []))
            ancestor = ancestor.GetParent()
        result[str(prim.GetPath())] = {
            'class': str(attr.Get()) if attr and attr.Get() is not None else '',
            'renderer_labels': sorted(inherited),
            'bindings': bindings,
            'subset_indices': {str(s.GetPath()): list(s.GetIndicesAttr().Get() or []) for s in subsets},
            'subset_family_type': str(api.GetMaterialBindSubsetsFamilyType()),
        }
    if not result:
        raise ValueError('Empty mesh inventory')
    return result


def compare(before, after, classes):
    issues = []
    for path in sorted(set(before) | set(after)):
        if path not in before or path not in after:
            issues.append({'prim': path, 'field': 'mesh_inventory', 'before': path in before, 'after': path in after})
            continue
        source, live = before[path], after[path]
        if source['class'] not in classes:
            issues.append({'prim': path, 'field': 'source_class_not_declared', 'value': source['class']})
        for field in ('class', 'bindings', 'subset_indices', 'subset_family_type'):
            if source[field] != live[field]:
                issues.append({'prim': path, 'field': field, 'before': source[field], 'after': live[field]})
        if live['renderer_labels'] != [source['class']]:
            issues.append({'prim': path, 'field': 'renderer_labels', 'expected': [source['class']], 'actual': live['renderer_labels']})
        if any(not value for value in source['bindings'].values()):
            issues.append({'prim': path, 'field': 'source_unbound_material'})
    return issues


class IngestionCheck:
    def __init__(self, settings, output):
        from pxr import Usd
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.scene = Path(settings['source_scene']).resolve()
        self.contract = Path(settings['contract']).resolve()
        self.labels = json.loads(self.contract.read_text())
        manifest = self.scene.parent / 'asset_manifest.csv'
        records = {r['path']: r['sha256'] for r in csv.DictReader(manifest.open())}
        stage = Usd.Stage.Open(str(self.scene))
        if not stage:
            raise ValueError(f'Cannot open reference scene {self.scene}')
        paths = {self.scene, self.contract, self.scene.parent / 'material_library_v1.json'}
        paths.update(Path(l.realPath).resolve() for l in stage.GetUsedLayers() if l.realPath)
        self.hashes = {str(p): digest(p) for p in sorted(paths)}
        for p in paths:
            if p.is_relative_to(self.scene.parent):
                relative = str(p.relative_to(self.scene.parent))
                if records.get(relative) != self.hashes[str(p)]:
                    raise ValueError(f'Published manifest mismatch or missing entry: {relative}')
        self.before = snapshot(stage, self.labels['label_attribute'])
        write_json(self.output / 'ingestion_source.json', self.before)

    def verify(self, stage):
        after = snapshot(stage, self.labels['label_attribute'])
        issues = compare(self.before, after, self.labels['classes'])
        changed = [p for p, value in self.hashes.items() if not Path(p).is_file() or digest(p) != value]
        if changed:
            issues.append({'field': 'source_files_changed', 'paths': changed})
        report = {
            'scope': 'Published source versus live Factory after load, semantic application and initialization; before randomization/rendering',
            'status': 'pass' if not issues else 'fail',
            'mesh_count': len(self.before), 'live_mesh_count': len(after),
            'material_binding_checks': sum(len(x['bindings']) for x in self.before.values()),
            'issue_count': len(issues), 'issues': issues,
            'source_scene': str(self.scene), 'contract': str(self.contract),
            'source_file_sha256': self.hashes,
            'contract_ids_and_families': self.labels['classes'],
            'limits': 'Verifies class and material-binding preservation at ingestion, including subset indices and inherited renderer labels. Does not certify shader parameters/execution, texture correctness, subset coverage validity, post-randomization state or rendered pixel alignment. Nominal rendered-output evidence is a separate gate.',
        }
        write_json(self.output / 'ingestion_live.json', after)
        write_json(self.output / 'ingestion_validation.json', report)
        print(f'Ingestion comparison: {report["status"]}; meshes={len(after)}; issues={len(issues)}', flush=True)
        if issues:
            raise RuntimeError(f'Ingestion changed semantic/material assignments: {self.output / "ingestion_validation.json"}')
        return report
