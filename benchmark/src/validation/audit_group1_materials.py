"""Read-only Group 1 class/material reconciliation. No renderer or stage writes.

USD binding resolution includes ancestor/collection bindings and material subsets.
Reference: https://openusd.org/release/api/class_usd_shade_material_binding_a_p_i.html
Run with workstation jwst-dt Python. Reports are new files in --output only.
"""
import argparse
import csv
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expectations(library, classes):
    result = defaultdict(set)
    for item in library['materials']:
        names = item.get('applies_to_class', [])
        if isinstance(names, str):
            names = [names]
        for name in names:
            if name not in classes:
                raise ValueError(f'Material library references undeclared class: {name}')
            path = item['path']
            if not path.startswith('/'):
                raise ValueError(f'Expected absolute material prim path: {path}')
            result[name].add(path)
    return result


def classify(label, declared, expected, actual):
    if label not in declared:
        return 'missing_or_unknown_class'
    if not actual:
        return 'unbound'
    if not expected:
        return 'not_specified'
    if len(expected) != 1:
        return 'ambiguous_expectation'
    return 'match' if actual in expected else 'mismatch'


def inspect(scene, labels_path, materials_path):
    from pxr import Usd, UsdGeom, UsdShade
    labels = json.loads(labels_path.read_text())
    library = json.loads(materials_path.read_text())
    expected = expectations(library, labels['classes'])
    stage = Usd.Stage.Open(str(scene))
    if not stage:
        raise ValueError(f'Cannot open scene: {scene}')
    errors = [str(e) for e in stage.GetCompositionErrors()]
    if errors:
        raise ValueError(f'Scene composition errors: {errors}')
    rows, notices, material_cache = [], [], {}
    semantic_run = labels.get('frozen_by_run', labels.get('run_id'))
    material_run = library.get('authored_by_run', library.get('run_id'))
    if not semantic_run or not material_run or semantic_run != material_run:
        notices.append('Contract run IDs differ or are missing. Confirm this material library belongs to this scene release; difference alone does not prove incompatibility.')
    missing_materials = sorted({p for paths in expected.values() for p in paths
                                if not UsdShade.Material(stage.GetPrimAtPath(p))})
    if missing_materials:
        notices.append('Declared material prims absent: ' + ', '.join(missing_materials))

    def surfaces(material):
        path = str(material.GetPath()) if material else ''
        if path not in material_cache:
            found = {}
            if material:
                for context in ('', 'mdl'):
                    shader, _, _ = material.ComputeSurfaceSource(context)
                    found[context or 'universal'] = str(shader.GetPath()) if shader else ''
            material_cache[path] = found
        return material_cache[path]

    meshes = [p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
              if p.IsA(UsdGeom.Mesh)]
    if not meshes:
        raise ValueError('No meshes found; refusing an empty audit')
    for mesh in meshes:
        attr = mesh.GetAttribute(labels['label_attribute'])
        label = str(attr.Get()) if attr and attr.Get() is not None else ''
        api = UsdShade.MaterialBindingAPI(mesh)
        subsets = api.GetMaterialBindSubsets()
        if subsets:
            notices.append(f'{mesh.GetPath()}: material subsets present; rows include mesh fallback and each subset. Face coverage/overlaps require review; rows are not face-weighted.')
        targets = [(mesh, 'mesh', '')] + [
            (s.GetPrim(), 'subset', len(s.GetIndicesAttr().Get() or [])) for s in subsets]
        for target, kind, faces in targets:
            for purpose in ('', 'preview', 'full'):
                material, relationship = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial(purpose)
                actual = str(material.GetPath()) if material else ''
                surface = surfaces(material)
                state = classify(label, labels['classes'], expected.get(label, set()), actual)
                if state == 'match' and not any(surface.values()):
                    state = 'missing_surface_source'
                rows.append({
                    'mesh': str(mesh.GetPath()), 'prim': str(target.GetPath()),
                    'kind': kind, 'subset_faces': faces, 'class': label,
                    'group2_family': labels['classes'].get(label, {}).get('group2_mask', ''),
                    'purpose': purpose or 'allPurpose',
                    'expected': ' | '.join(sorted(expected.get(label, []))),
                    'actual': actual,
                    'binding_relationship': str(relationship.GetPath()) if relationship else '',
                    'universal_surface': surface.get('universal', ''),
                    'mdl_surface': surface.get('mdl', ''), 'status': state,
                })
    counts = Counter(r['status'] for r in rows)
    # A differing release, subsets, unspecified classes or binding issue prevents
    # an overall pass. The table preserves exact matches independently.
    review = bool(notices) or any(k != 'match' for k in counts)
    return {
        'scope': 'G2-04.1 read-only authored class / effective material binding audit',
        'status': 'needs_review' if review else 'declared_bindings_match',
        'mesh_count': len(meshes), 'row_count': len(rows), 'counts': dict(counts),
        'semantic_run': semantic_run, 'material_run': material_run,
        'classes_without_material_expectation': sorted(set(labels['classes']) - set(expected)),
        'declared_but_absent_classes': sorted(set(labels['classes']) - {r['class'] for r in rows}),
        'notices': notices,
        'inputs': {str(p): sha(p) for p in (scene, labels_path, materials_path)},
        'used_layers': [l.identifier for l in stage.GetUsedLayers()],
        'limits': 'Default-time composed scene only. Surface connections are inventoried, not shader execution, texture resolution, optical parameter validation, face coverage, rendered appearance or live Factory state. Current package may differ from the package used by job 4943. No assets are written.',
        'rows': rows,
    }


def write_reports(report, output):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'reconciliation.json').write_text(json.dumps(report, indent=2))
    rows = report['rows']
    with (output / 'reconciliation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    esc = lambda x: html.escape(str(x))
    grouped = Counter((r['class'], r['purpose'], r['expected'], r['actual'], r['status']) for r in rows)
    table = ''.join('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in (*key, n)) + '</tr>'
                    for key, n in sorted(grouped.items()))
    notices = ''.join(f'<li>{esc(n)}</li>' for n in report['notices'])
    (output / 'reconciliation.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Group 1 material reconciliation</title>'
        '<style>body{font:15px system-ui;margin:32px;color:#183044}table{border-collapse:collapse;width:100%}'
        'td,th{border:1px solid #ccd7dc;padding:8px;text-align:left;overflow-wrap:anywhere}'
        'th{background:#183044;color:white}tr:nth-child(even){background:#edf4f5}</style>'
        '<h1>Group 1: classes and materials</h1>'
        f'<p><b>{esc(report["status"])}</b> | {report["mesh_count"]} meshes | {esc(report["counts"])}</p>'
        '<p>Match = declared path matches effective binding and a surface source exists. '
        'Not specified = Group 1 supplied no material expectation for this class; it is not automatically a defect. '
        'Rows include three binding purposes and subsets, so counts are not unique meshes.</p>'
        f'<p>{esc(report["limits"])}</p><details><summary>Review notes</summary><ul>{notices}</ul></details>'
        '<table><tr><th>Class</th><th>Purpose</th><th>Expected</th><th>Actual</th><th>Result</th><th>Rows</th></tr>'
        + table + '</table>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('/data/shared/assets/jwst_inspect_scene_v1_1'))
    parser.add_argument('--scene', type=Path, help='Optional exact composed scene/overlay to inspect')
    parser.add_argument('--output', type=Path, required=True, help='New report directory; refuses overwrite')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Refusing to overwrite {args.output}')
    scene = args.scene or args.assets / 'jwst_inspect_scene_v1_1.usda'
    report = inspect(scene, args.assets / 'semantic_labels_v1.json', args.assets / 'material_library_v1.json')
    write_reports(report, args.output)
    print(json.dumps({k: report[k] for k in ('status', 'mesh_count', 'counts', 'semantic_run', 'material_run')}, indent=2))
    print('Review:', args.output / 'reconciliation.html')
    # Findings are reported, not a crash. An audit completion is not acceptance.


if __name__ == '__main__':
    main()
