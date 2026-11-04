"""Prepare a small source capsule only after exact independent Root acceptance.

--check-sources checks source syntax/closure only and creates nothing. No science,
rendering, fitting, inference, viewer/PDF export, Git or network operations.
"""
from pathlib import Path, PurePosixPath, PureWindowsPath
from datetime import datetime, timezone
import argparse
import ast
import hashlib
import importlib.util
import json
import re
import sys

HERE = Path(__file__).resolve().parent
OWN = HERE.parents[1]
CAMPAIGN = OWN.parents[1]
PREFIX = 'autonomous/src/ppo_unet_campaign/ppo/methodology_correction'
DOC = 'autonomous/docs/ppo_unet_campaign/ppo_methodology_correction014'
CATALOG = OWN / 'report/CURATED-SOURCES-014.json'
MAX_FILE = 2_000_000
MAX_TOTAL = 5_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(path, expected):
    require(re.fullmatch('[a-f0-9]{64}', expected or '') is not None, 'Exact SHA256 required')
    require(path.is_file() and not path.is_symlink(), 'Missing file or symbolic link')
    require(sha(path) == expected, 'SHA256 differs: ' + path.name)


def relative(value):
    require(isinstance(value, str) and bool(value) and '\\' not in value and ':' not in value,
            'Portable relative path required')
    q = PurePosixPath(value)
    require(not q.is_absolute() and all(part not in ('', '.', '..') for part in value.split('/')),
            'Unsafe relative path')
    return q


def read(path):
    return json.loads(path.read_bytes())


def source_path(name):
    q = relative(name)
    require(q.parts[:2] == ('ppo', 'methodology-correction-001'), 'Source outside owned tree')
    p = CAMPAIGN.joinpath(*q.parts)
    require(p.resolve().is_relative_to(OWN) and not p.is_symlink(), 'Source escapes owned tree')
    require(p.is_file() and p.stat().st_size <= MAX_FILE, 'Missing or oversized source: ' + name)
    require(p.suffix in {'.py', '.md', '.txt', '.json', '.html', '.js', '.css'}, 'Non-source extension')
    # The only scientific JSON payloads allowed are declarative schemas.
    if p.suffix == '.json':
        require(p.name in {'INPUT-SCHEMA.json', 'ROOT-ACCEPTANCE-SCHEMA.json'}, 'Result JSON excluded')
    data = p.read_bytes()
    require(b'\x00' not in data, 'Binary payload excluded')
    data.decode('utf-8-sig')
    return p


def check_sources():
    catalog = read(CATALOG)
    require(catalog['schema'] == 'curated-ppo-source-plan014-v2', 'Wrong source plan schema')
    names = catalog['intended_source_only_whitelist']
    require(isinstance(names, list) and len(names) == len(set(names)) and names == sorted(names),
            'Source plan must be sorted and unique')
    paths = [(name, source_path(name)) for name in names]
    require(sum(p.stat().st_size for _, p in paths) <= MAX_TOTAL, 'Capsule is not small')
    selected = {p.resolve() for _, p in paths}
    for _, p in paths:
        if p.suffix != '.py':
            continue
        tree = ast.parse(p.read_text(encoding='utf-8-sig'), filename=p.name)
        for node in ast.walk(tree):
            roots = ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module
                     else [item.name.split('.')[0] for item in node.names] if isinstance(node, ast.Import) else [])
            for module in roots:
                for base in (p.parent, OWN, OWN / 'report/full-study012'):
                    dep = base / (module + '.py')
                    if dep.is_file():
                        require(dep.resolve() in selected, 'Missing local import source: ' + dep.name)
    return catalog, paths


def refs(value):
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256', 'bytes'}:
            yield value
        else:
            for item in value.values():
                yield from refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from refs(item)


def artifact(path):
    # Public identity deliberately excludes host paths and unreviewed source prose.
    return dict(artifact_name=path.name, sha256=sha(path), bytes=path.stat().st_size)


def validate_actual(args, paths):
    require(__debug__, 'Python -O is forbidden: scientific contracts use assertions')
    for name in ('inputs', 'root_acceptance', 'contracts_sha256', 'inputs_sha256',
                 'root_acceptance_sha256', 'catalog_sha256', 'delivery_index', 'delivery_index_sha256'):
        require(getattr(args, name), 'Actual finalization prerequisite missing: --' + name.replace('_', '-'))
    input_path = args.inputs.resolve()
    acceptance_path = args.root_acceptance.resolve()
    require(input_path != acceptance_path, 'Separate independent acceptance receipt required')
    require(not input_path.is_relative_to(HERE) and not acceptance_path.is_relative_to(HERE),
            'Scientific inputs/acceptance must originate outside publication tooling')
    pinned(input_path, args.inputs_sha256)
    pinned(acceptance_path, args.root_acceptance_sha256)
    pinned(CATALOG, args.catalog_sha256)
    module_path = OWN / 'report/full-study012/contracts.py'
    pinned(module_path, args.contracts_sha256)
    sys.path.insert(0, str(module_path.parent))
    spec = importlib.util.spec_from_file_location('publication014_scientific_contracts', module_path)
    contracts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contracts)
    require(read(module_path.parent / 'INPUT-SCHEMA.json') == contracts.SCHEMA,
            'Published input schema differs from current contracts')
    require(read(module_path.parent / 'ROOT-ACCEPTANCE-SCHEMA.json') == contracts.ACCEPTANCE_SCHEMA,
            'Published acceptance schema differs from current contracts')
    data, acceptance = read(input_path), read(acceptance_path)
    contracts.validate(data, acceptance, input_path)
    # Verify every directly bound retained artifact, including binary evidence,
    # without copying any of those artifacts to the source capsule.
    evidence = {}
    for document, base in ((data, input_path.parent), (acceptance, acceptance_path.parent)):
        for row in refs(document):
            p = Path(row['path'])
            require(not PureWindowsPath(row['path']).is_absolute() or p.is_absolute(),
                    'Restore retained evidence on its original platform/layout')
            p = p if p.is_absolute() else base / p
            pinned(p, row['sha256'])
            require(p.stat().st_size == row['bytes'], 'Artifact byte count differs: ' + p.name)
            identity = artifact(p)
            evidence[(identity['artifact_name'], identity['sha256'])] = identity
    replay_source = OWN / 'replay_observations.py'
    require(any(row['sha256'] == sha(replay_source) for row in data['replay']['evidence']),
            'Current replay source differs from accepted executed implementation')
    weights = [dict(seed=m['seed'], training_domain=m['training_domain'],
                    **{k: v for k, v in artifact_ref(m['weights']).items()}) for m in data['models']]
    final_delivery = validate_delivery(args, data)
    # Freeze source bytes only after successful actual acceptance/reference checks.
    frozen = [(name, path.read_bytes()) for name, path in paths]
    frozen_by_name = {name: hashlib.sha256(content).hexdigest() for name, content in frozen}
    require(frozen_by_name['ppo/methodology-correction-001/report/full-study012/contracts.py']
            == args.contracts_sha256, 'Contracts changed during finalization')
    require(frozen_by_name['ppo/methodology-correction-001/replay_observations.py']
            == sha(replay_source), 'Replay source changed during finalization')
    pinned(CATALOG, args.catalog_sha256)
    pinned(input_path, args.inputs_sha256)
    pinned(acceptance_path, args.root_acceptance_sha256)
    bindings = dict(normalized_inputs=artifact(input_path), root_acceptance=artifact(acceptance_path),
                    contracts=artifact(module_path), selected_weights=weights,
                    retained_artifacts=sorted(evidence.values(), key=lambda x: (x['artifact_name'], x['sha256'])))
    bindings['final_delivery'] = final_delivery
    return frozen, bindings


def validate_delivery(args, data):
    index_path = args.delivery_index.resolve()
    pinned(index_path, args.delivery_index_sha256)
    delivery = read(index_path)
    require(delivery['schema'] == 'ppo-actual-delivery-bindings014-v1', 'Wrong delivery index')
    require(delivery['normalized_input_sha256'] == args.inputs_sha256
            and delivery['root_acceptance_sha256'] == args.root_acceptance_sha256,
            'Delivery does not bind these accepted scientific inputs')
    required = {'pdf', 'pdf_visual_review', 'root_pdf_visual_review', 'package_archive',
                'package_manifest', 'package_verification', 'node_source_binding', 'node_push_receipt',
                'study_delivery_pins'}
    require(set(delivery['artifacts']) == required, 'Incomplete actual delivery identities')
    actual, public = {}, {}
    for name, row in delivery['artifacts'].items():
        require(set(row) == {'path', 'sha256', 'bytes'}, 'Exact delivery reference required')
        path = Path(row['path'])
        path = path if path.is_absolute() else index_path.parent / path
        pinned(path, row['sha256'])
        require(path.stat().st_size == row['bytes'], 'Delivery byte count differs: ' + name)
        actual[name], public[name] = path, artifact(path)
    visual, root = read(actual['pdf_visual_review']), read(actual['root_pdf_visual_review'])
    pdf_sha = public['pdf']['sha256']
    require(visual['visual_pass'] is True and visual['pages'] == 4 and visual['PDF_sha256'] == pdf_sha,
            'Actual all-page PDF review differs')
    for page in visual['page_images']:
        page_path = Path(page['path'])
        page_path = page_path if page_path.is_absolute() else actual['pdf_visual_review'].parent / page_path
        pinned(page_path, page['sha256'])
        require(page_path.stat().st_size == page['bytes'], 'PDF page image differs')
    require(len(visual['page_images']) == 4 and root['pages'] == 4 and root['PDF']['sha256'] == pdf_sha
            and root['decision'] in {'ACCEPT_ACTUAL_FOUR_PAGE_PDF_FOR_DELIVERY_WITH_DISCLOSED_LIMITATIONS',
                                     'ACCEPT_FINAL_READABILITY_REVISION_FOR_DELIVERY_WITH_DISCLOSED_LIMITATIONS'},
            'Independent Root PDF review differs')
    check, package = read(actual['package_verification']), read(actual['package_manifest'])
    study = read(actual['study_delivery_pins'])
    require(study['current_matched_study_delivery_complete'] is True
            and study['broad_original_PPO_goal_complete'] is False
            and study['actual_artifacts']['PDF']['sha256'] == pdf_sha
            and study['actual_artifacts']['archive']['sha256'] == public['package_archive']['sha256'],
            'Study final delivery pins differ')
    require(check['archive']['sha256'] == public['package_archive']['sha256']
            and check['manifest']['sha256'] == public['package_manifest']['sha256'], 'Package check identities differ')
    for name in ('extracted_self_manifest_byte_identical', 'all_display_asset_hashes_pass',
                 'PDF_byte_identical_to_visually_reviewed', 'all_internal_static_links_pass',
                 'JS_syntax_pass', 'current_matched_study_delivery_complete'):
        require(check[name] is True, 'Incomplete actual extraction verification: ' + name)
    require(check['broad_PPO_improvement_established'] is False and check['browser_rehearsal'] is False,
            'Package scope differs')
    require(package['normalized_input_sha256'] == args.inputs_sha256
            and package['root_acceptance_sha256'] == args.root_acceptance_sha256, 'Package accepted-input binding differs')
    models = {(m['seed'], m['training_domain']): m['weights']['sha256'] for m in data['models']}
    coverage = {(m['seed'], m['training_domain']): m['files']['weights']['sha256'] for m in package['model_coverage']}
    require(len(coverage) == len(package['model_coverage']) and coverage == models, 'Package model coverage differs')
    node, push = read(actual['node_source_binding']), read(actual['node_push_receipt'])
    require(node['team_repository_of_record_updated'] is False
            and node['repository'] == 'https://gitlab.com/nvidia-harvard/jwst_inspect-autonomous'
            and node['branch'] == 'ccoffrant/ppo-unet-source-wrapup-20261018', 'Node sponsor binding scope differs')
    require(push['remote_ref_verified'] is True and push['push_exit'] == 0
            and push['commit'] == node['commit'] and node['push_receipt_sha256'] == public['node_push_receipt']['sha256'],
            'Node publication is not verified')
    require({m['sha256'] for m in node['selected_weights']} == set(models.values()), 'Node selected weight binding differs')
    return dict(index=artifact(index_path), artifacts=public,
                node_source_publication=dict(commit=node['commit'], branch=node['branch'],
                                             source_manifest_sha256=node['source_manifest_sha256']),
                browser_rehearsal=False, broad_PPO_improvement_established=False)


def artifact_ref(row):
    name = row['path'].replace('\\', '/').rsplit('/', 1)[-1]
    relative(name)
    return dict(artifact_name=name, sha256=row['sha256'], bytes=row['bytes'])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-sources', action='store_true')
    mode.add_argument('--finalize', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--inputs-sha256')
    parser.add_argument('--root-acceptance', type=Path)
    parser.add_argument('--root-acceptance-sha256')
    parser.add_argument('--contracts-sha256')
    parser.add_argument('--catalog-sha256')
    parser.add_argument('--delivery-index', type=Path)
    parser.add_argument('--delivery-index-sha256')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    catalog, paths = check_sources()
    if args.check_sources:
        print(json.dumps(dict(state='SOURCE_PLAN_SYNTAX_AND_LOCAL_IMPORT_CLOSURE_CHECKED',
                              source_count=len(paths), scientific_acceptance=False,
                              source_snapshot_created=False, source_pins_refreshed=False)))
        return
    require(args.output, 'Fresh owned output required')
    output = args.output.resolve()
    require(output.is_relative_to(HERE) and output != HERE and not output.exists(), 'Fresh owned output required')
    frozen, bindings = validate_actual(args, paths)
    # Read-only gates above must all pass before creating any capsule directory.
    output.mkdir(parents=True)
    payload = output / 'payload'
    rows = []

    def add(name, content):
        relative(name)
        require(name.startswith(PREFIX + '/') or name.startswith(DOC + '/'), 'Unowned destination')
        target = payload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(content)
        rows.append(dict(path=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))

    source_rows = []
    for name, content in frozen:
        suffix = '/'.join(PurePosixPath(name).parts[2:])
        destination = PREFIX + '/' + suffix
        add(destination, content)
        source_rows.append(dict(campaign_path=name, repository_path=destination,
                                sha256=hashlib.sha256(content).hexdigest(), bytes=len(content)))
    attributes = b'* -text\n'
    add(PREFIX + '/.gitattributes', attributes)
    add(DOC + '/.gitattributes', attributes)
    guide = dict(frozen)[catalog['reproduction_guide']]
    add(DOC + '/REPRODUCTION-014.md', guide)
    final_catalog = dict(schema='curated-ppo-source-plan014-v2',
                         state='ACTUAL_ACCEPTED_INPUTS_BOUND_SOURCE_BYTES_FROZEN',
                         plan_sha256=sha(CATALOG), source_files=source_rows,
                         intended_source_only_whitelist=catalog['intended_source_only_whitelist'],
                         reproduction_guide=catalog['reproduction_guide'],
                         source_pins_state='Actual finalization pins; verify against source-manifest and external Git binding',
                         original_layout='work/ppo-unet-integration-20h',
                         source_only=True, team_repository_of_record_updated=False)
    add(PREFIX + '/report/CURATED-SOURCES-014.json', (json.dumps(final_catalog, indent=2, sort_keys=True) + '\n').encode())
    manifest = dict(schema='ppo-source-manifest014-v1',
                    state='ACTUAL_ACCEPTED_INPUTS_BOUND_SOURCE_BYTES_FROZEN',
                    utc=datetime.now(timezone.utc).isoformat(), bindings=bindings,
                    files=sorted(rows, key=lambda x: x['path']),
                    source_plan_sha256=args.catalog_sha256, source_only=True,
                    scientific_payloads_included=False, source_relocation_is_standalone_runtime=False,
                    commit_binding='external_after_commit_to_avoid_self_reference')
    manifest_name = PREFIX + '/SOURCE-MANIFEST-014.json'
    add(manifest_name, (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode())
    publication = dict(schema='ppo-scoped-publication014-v1',
                       state=manifest['state'], source_prefix=PREFIX, docs_prefix=DOC,
                       source_manifest=dict(path=manifest_name, sha256=sha(payload / manifest_name)),
                       bindings=bindings, files=sorted(rows, key=lambda x: x['path']),
                       branch='ccoffrant/ppo-unet-source-wrapup-20261018',
                       remote='git@gitlab.com:nvidia-harvard/jwst_inspect-autonomous.git',
                       expected_parent='MUST_BE_SUPPLIED_FRESH_AFTER_NODE_PUBLICATION',
                       team_repository_of_record_updated=False)
    write_json(output / 'PUBLICATION-INPUTS-014.json', publication)
    print(json.dumps(dict(state=manifest['state'], files=len(rows),
                          publication_inputs_sha256=sha(output / 'PUBLICATION-INPUTS-014.json'),
                          source_manifest_sha256=sha(payload / manifest_name), git_performed=False)))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, AssertionError, OSError, KeyError) as error:
        raise SystemExit('REFUSED: ' + str(error))
