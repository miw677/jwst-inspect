"""Build the labels and zones v2 input manifest from a published release, its component spec and its declared label exceptions."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import yaml
from pxr import Usd, UsdGeom

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--attempt', type=Path, required=True)
parser.add_argument('--release', type=Path, required=True)
parser.add_argument('--components', type=Path, required=True)
parser.add_argument('--exceptions', type=Path, required=True, help='declared optional classes and renderer instance exceptions for this release')
parser.add_argument('--inspector-scene', type=Path, default=None, help='the published inspector package scene whose body the clearance check sweeps')
parser.add_argument('--inspector-body-prim', default='/World', help='the inspector body prim whose origin the trajectory follows')
parser.add_argument('--trajectory', type=Path, default=None, help='a time_s,x_m,y_m,z_m CSV of the body origin in the release target frame, with its manifest beside it')
parser.add_argument('--clearance-source', default=None, help='path#dotted.key of the declared policy clearance in metres; the keep-out margin applies without it')
args = parser.parse_args()
if (args.inspector_scene is None) != (args.trajectory is None):
    raise SystemExit('the inspector scene and the trajectory are supplied together or not at all')
started = time.perf_counter()
print(f'Prepare starting release={args.release} components={args.components} exceptions={args.exceptions} attempt={args.attempt} utc={time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}', flush=True)
root = args.attempt / 'inputs'
root.mkdir(exist_ok=True)
release = args.release

def release_identity(root):
    """The release's name: deliverable and version from a published version's record, else a legacy folder's own name."""
    record = root / 'PUBLICATION.json'
    if record.is_file():
        doc = json.loads(record.read_text())
        return f"{doc['deliverable']}_{doc['version']}"
    return root.name

release_name = release_identity(release)
scene_path = next(release.glob('jwst_inspect_scene*.usda'))
scene = Usd.Stage.Open(str(scene_path))
taxonomy_path = release / 'semantic_labels_v1.json'
taxonomy = json.loads(taxonomy_path.read_text())
components = yaml.safe_load(args.components.read_text())
declared = yaml.safe_load(args.exceptions.read_text())
attribute = taxonomy['label_attribute']
if declared['release'] != release_name:
    raise ValueError(f"Exceptions file {args.exceptions} declares release {declared['release']}, not {release_name}")

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def label(prim):
    while prim and not prim.IsPseudoRoot():
        value = prim.GetAttribute(attribute).Get()
        if value:
            return str(value)
        prim = prim.GetParent()
    return ''

manifest_path = release / 'asset_manifest.csv'
with manifest_path.open() as stream:
    records = list(csv.DictReader(stream))
print(f'Manifest path={manifest_path} rows={len(records)} fields={list(records[0])}', flush=True)
path_key = 'path'
sha_key = 'sha256'
index = {row[path_key]: row for row in records}
source_rows = []
def verify(path):
    actual = sha(path)
    rel = str(path.relative_to(release))
    expected = index[rel][sha_key]
    if actual != expected:
        raise ValueError(f'Published artifact hash mismatch: {path}')
    source_rows.append({'path': str(path), 'sha256': actual, 'manifest': str(manifest_path)})
    return actual

scene_hash = verify(scene_path)
verify(taxonomy_path)
print(f'Scene path={scene_path} sha256={scene_hash} taxonomy={taxonomy_path} classes={len(taxonomy["classes"])}', flush=True)
masks = []
unresolved_views = {}
for labels_path in sorted((release/'validation_renders').glob('*/*.labels.json')):
    verify(labels_path)
    doc = json.loads(labels_path.read_text())
    name = labels_path.name.removesuffix('.labels.json')
    semantic_path = labels_path.with_name(name + '__semantic_segmentation.npy')
    instance_path = labels_path.with_name(name + '__instance_segmentation.npy')
    verify(semantic_path)
    verify(instance_path)
    sem = doc['annotators']['semantic_segmentation']['idToLabels']
    ins = doc['annotators']['instance_segmentation']['idToLabels']
    semantic_ids = {k: v['class'] for k, v in sem.items() if v['class'] != 'BACKGROUND'}
    semantic_background = [int(k) for k, v in sem.items() if v['class'] == 'BACKGROUND']
    instance_background = [int(k) for k, v in ins.items() if v == 'BACKGROUND']
    instances = {}
    view = labels_path.parent.name + '__' + name
    for key, path in ins.items():
        if path in ('BACKGROUND', 'UNLABELLED'):
            continue
        prim = scene.GetPrimAtPath(path) if path else None
        if not prim:
            instances[key] = {'class': '', 'mesh_path': path, 'component_id': '', 'finding': 'Renderer path unresolved; retained for the notebook gate'}
            unresolved_views.setdefault(int(key), []).append(view)
            continue
        class_name = label(prim)
        owner = prim
        while owner.GetParent() and owner.GetParent() != scene.GetDefaultPrim() and label(owner.GetParent()) == class_name:
            owner = owner.GetParent()
        instances[key] = {'class': class_name, 'mesh_path': path, 'component_id': str(owner.GetPath())}
    mapping_path = root / (view + '.mapping.json')
    mapping_path.write_text(json.dumps({'scene_sha256': scene_hash, 'binding_basis': 'Published release membership verified against asset_manifest.csv; renderer source may be its prepackaging scene', 'source_labels': str(labels_path), 'source_labels_sha256': sha(labels_path), 'semantic_ids': semantic_ids, 'instance_ids': instances, 'semantic_background_ids': semantic_background, 'instance_background_ids': instance_background}, indent=2)+'\n')
    masks.append({'view': view, 'semantic': str(semantic_path), 'instance': str(instance_path), 'mapping': str(mapping_path)})
    print(f'Prepared view={view} semantic_ids={len(semantic_ids)} instance_ids={len(instances)}', flush=True)

# a declaration must match the data: an optional class labels no mesh, and an instance exception is unresolved in at least one view
mesh_labels = {label(prim) for prim in scene.Traverse() if prim.IsActive() and prim.IsA(UsdGeom.Mesh)}
optional = {}
for name in declared['optional_classes']:
    if name not in taxonomy['classes'] or name in mesh_labels:
        raise ValueError(f'Optional class {name} is not a taxonomy class that labels no mesh in {scene_path}')
    optional[name] = f"Absent from {release_name}; taxonomy evidence: {taxonomy['classes'][name]['evidence']}"
instance_exceptions = []
for item in declared['instance_exceptions']:
    views = unresolved_views.get(int(item['renderer_id']), [])
    if item['class'] not in taxonomy['classes'] or not views:
        raise ValueError(f"Instance exception {item['renderer_id']} is not an unresolved renderer instance of a taxonomy class in {release}")
    instance_exceptions.append({'renderer_id': int(item['renderer_id']), 'class': item['class'], 'reason': item['reason']})
    print(f"Declared exception renderer_id={item['renderer_id']} class={item['class']} unresolved_views={len(views)}", flush=True)
undeclared = sorted(set(unresolved_views) - {item['renderer_id'] for item in instance_exceptions})
print(f'Declarations optional_classes={sorted(optional)} instance_exceptions={[item["renderer_id"] for item in instance_exceptions]} undeclared_unresolved={undeclared}', flush=True)

zones = {}
for name, item in components['zones'].items():
    prim = scene.GetPrimAtPath(item['path'])
    ratio = float(prim.GetAttribute('zone:envelopeRatio').Get())
    role = 'survey' if taxonomy['zone_classes'][name]['kind'] == 'task' else name.removesuffix('_shell').removesuffix('_corridor')
    zones[name] = {'role': role, 'envelope_ratio': ratio, 'assumption': item['note'] + '; conservative spherical benchmark assumption from published semantics_and_zones.usda'}
ordered = sorted([name for name, spec in zones.items() if spec['role'] != 'survey'], key=lambda name: zones[name]['envelope_ratio'])
for inner, outer in zip(ordered, ordered[1:]):
    zones[outer]['contains'] = [inner]
surveys = {}
for name, spec in taxonomy['zone_classes'].items():
    if spec['kind'] == 'task':
        family = name.split('_survey_zone')[0]
        selected = [key for key, entry in taxonomy['classes'].items() if entry['group2_mask'] == family]
        surveys[name] = {'classes': selected, 'optical_criteria': 'Surface association only; camera incidence, occlusion and resolution constraints remain unmeasured and require the G1-03 visibility contract.'}
required = set(components['components']) | set(components.get('extra_required_subtrees', []))
extra = {entry['subtree']: entry['evidence'] for entry in taxonomy['classes'].values() if entry['subtree'] not in required}
keepout = next(name for name,spec in zones.items() if spec['role']=='keep_out')
prim = scene.GetPrimAtPath(components['zones'][keepout]['path'])
radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
clearance = radius - radius / zones[keepout]['envelope_ratio']
clearance_evidence = 'Derived legacy keep-out radius minus its source envelope radius; not a ratified full-body clearance, and unused while inspector/trajectory evidence is absent. Source: ' + str(release / 'layers/semantics_and_zones.usda')
if args.clearance_source:
    source_path, _, key = args.clearance_source.partition('#')
    node = yaml.safe_load(Path(source_path).read_text())
    for part in key.split('.'):
        node = node[part]
    if not isinstance(node, (int, float)) or node < 0:
        raise SystemExit(f'clearance source {args.clearance_source} does not hold a non-negative number of metres')
    clearance = float(node)
    clearance_evidence = f'Declared policy minimum surface clearance {args.clearance_source} (sha256 {sha(Path(source_path))}); applied from every target mesh box beyond the inspector enclosing radius'
inspector = None
trajectory = None
if args.inspector_scene is not None:
    inspector = {'scene': str(args.inspector_scene), 'body_prim': args.inspector_body_prim}
    trajectory = str(args.trajectory)
    trajectory_manifest = args.trajectory.with_suffix('.manifest.json')
    if not trajectory_manifest.is_file():
        raise SystemExit(f'trajectory {args.trajectory} has no manifest {trajectory_manifest}')
    for path in (args.inspector_scene, args.trajectory, trajectory_manifest):
        source_rows.append({'path': str(path), 'sha256': sha(path), 'manifest': str(trajectory_manifest)})
spec = {'scene':str(scene_path),'target_prim':str(scene.GetDefaultPrim().GetPath()),'taxonomy':str(taxonomy_path),'required_subtrees':sorted(required),'optional_classes':optional,'extra_subtrees':extra,'instance_exceptions':instance_exceptions,'zones':zones,'survey_regions':surveys,'inspector':inspector,'trajectory':trajectory,'clearance_m':clearance,'clearance_evidence':clearance_evidence,'masks':masks}
(root/'inputs.json').write_text(json.dumps(spec,indent=2)+'\n')
(root/'preparation_manifest.json').write_text(json.dumps({'sources':source_rows,'component_spec':{'path':str(args.components),'sha256':sha(args.components)},'exceptions_spec':{'path':str(args.exceptions),'sha256':sha(args.exceptions)},'selection':'all published label files and matching full-resolution semantic and instance arrays','inspector_status':('published inspector package ' + str(args.inspector_scene)) if inspector else 'absent from published scene; no unrelated asset substituted','trajectory_status':('encounter trajectory ' + str(args.trajectory)) if trajectory else 'no matching full-body inspector trajectory supplied'},indent=2)+'\n')
print(f'Input manifest={root / "inputs.json"} sha256={sha(root / "inputs.json")} views={len(masks)} verified_sources={len(source_rows)} inspector={"present" if inspector else "absent"} trajectory={"present" if trajectory else "absent"} clearance_m={clearance:.3f} elapsed_s={time.perf_counter() - started:.1f}',flush=True)
