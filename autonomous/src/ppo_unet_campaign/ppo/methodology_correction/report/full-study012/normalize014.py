"""Normalize completed root audits into CANDIDATE report inputs, never acceptance.

Only JSON/source binding and field adaptation occur here. No audit is rerun, no
prediction or metric is regenerated, and no incomplete result gets a default.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError('Run without -O: the pinned contract validator uses assertions')

import contracts
from schema_check import validate as validate_schema

HERE = Path(__file__).resolve().parent
SOURCE_NAMES = {'training_audit', 'final_pixel_audit', 'replay_output',
                'panel_context', 'original_flight_context', 'all_models_freeze',
                'final_index', 'replay_contract', 'replay_implementation'}
META_NAMES = {'protocol', 'qualification_completion', 'model_supplements',
              'cell_supplements', 'examples', 'timing', 'cost', 'scope',
              'replay_description', 'replay_extra_evidence', 'provenance',
              'replay_not_used_for_selection', 'replay_nonselection_source',
              'reproduction_entry_point'}
MODEL_EXTRA = {'seed', 'training_domain', 'model_key', 'config', 'weights',
               'fit_receipt', 'fit_started_utc', 'selection_wall_s',
               'timing_availability', 'timing_source', 'chronology_evidence',
               'chronology_definition'}
CELL_EXTRA = {'seed', 'training_domain', 'evaluation_domain',
              'scoring_started_utc', 'scoring_wall_s', 'timing_availability',
              'timing_source', 'chronology_evidence', 'chronology_definition'}
TIMING_EVIDENCE = ['timing_availability', 'timing_source', 'chronology_evidence',
                   'chronology_definition']


def fail(message):
    raise ValueError(message)


def require(condition, message):
    if not condition:
        fail(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      parse_constant=lambda value: fail('Nonfinite JSON value: ' + value))


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')


def is_ref(value):
    return isinstance(value, dict) and set(value) == {'path', 'sha256', 'bytes'}


def is_source_ref(value):
    return isinstance(value, dict) and set(value) in [{'path', 'sha256'}, {'path', 'sha256', 'bytes'}]


def absolutize(value, base):
    """Normalize source locations only; scientific values and nulls are untouched."""
    value = copy.deepcopy(value)
    if is_source_ref(value):
        path = Path(value['path'])
        value['path'] = str((base / path if not path.is_absolute() else path).resolve())
    elif isinstance(value, dict):
        value = {key: absolutize(child, base) for key, child in value.items()}
    elif isinstance(value, list):
        value = [absolutize(child, base) for child in value]
    return value


def refs(value):
    if is_ref(value):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from refs(child)


def source_refs(value):
    if is_source_ref(value):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from source_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from source_refs(child)


def checked(ref):
    require(is_source_ref(ref), 'Wrong source-reference shape')
    if 'bytes' in ref:
        validate_schema(ref, contracts.REF)
    path = Path(ref['path'])
    require(path.is_file(), 'Missing actual source: ' + str(path))
    require(('bytes' not in ref or path.stat().st_size == ref['bytes']) and sha(path) == ref['sha256'],
            'Source hash/size mismatch: ' + str(path))
    return path


def document(ref):
    path = checked(ref)
    return absolutize(read(path), path.parent)


def keyed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[field].lower() if field.endswith('domain') else row[field]
                    for field in fields)
        require(key not in result, 'Duplicate identity: ' + str(key))
        result[key] = row
    return result


def merge_preserving_context(existing, completion, path='qualification'):
    """Explicit completion may add fields, but cannot revise retained context."""
    result = copy.deepcopy(existing)
    for key, value in completion.items():
        if key not in result:
            result[key] = copy.deepcopy(value)
        elif isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_preserving_context(result[key], value, path + '.' + key)
        else:
            require(result[key] == value, 'Context override refused: ' + path + '.' + key)
    return result


def require_unrecorded_timing(extra, fields, availability):
    """Node120/127 did not record these fields; never infer them from elapsed time."""
    require(extra['timing_availability'] == availability,
            'Actual source did not record isolated timing: ' + availability)
    require(all(extra[field] is None for field in fields),
            'Unavailable source timing must remain null: ' + ', '.join(fields))
    validate_schema(extra['timing_source'], contracts.REF)
    require(isinstance(extra['chronology_evidence'], list) and extra['chronology_evidence'],
            'Explicit chronology evidence required for unavailable timing')
    for ref in extra['chronology_evidence']:
        validate_schema(ref, contracts.REF)
    validate_schema(extra['chronology_definition'], contracts.TEXT)


def describe():
    return {
        'supplement_schema': 'root-report-normalizer014-supplement-v1',
        'top_fields': ['schema', 'contracts_sha256', 'sources', 'metadata'],
        'source_ref_names': sorted(SOURCE_NAMES),
        'metadata_fields': sorted(META_NAMES),
        'protocol': 'Current normalized protocol fields except expected_seeds/default_seeds, derived from actual freeze',
        'qualification_completion': 'Only missing current-contract fields; retained context values cannot be overwritten',
        'model_supplement_fields': sorted(MODEL_EXTRA),
        'cell_supplement_fields': sorted(CELL_EXTRA),
        'remaining_sections': 'Actual examples/timing/cost/scope/provenance/reproduction in current INPUT-SCHEMA.json',
        'candidate_only': True, 'root_acceptance_created': False,
    }


def assemble(supplement, output_dir, supplement_ref):
    require(set(supplement) == {'schema', 'contracts_sha256', 'sources', 'metadata'}, 'Wrong supplement fields')
    require(supplement['schema'] == 'root-report-normalizer014-supplement-v1', 'Wrong supplement schema')
    require(supplement['contracts_sha256'] == sha(Path(contracts.__file__)), 'Contract changed; refresh the explicit supplement')
    require(set(supplement['sources']) == SOURCE_NAMES, 'Missing or undeclared source refs')
    require(set(supplement['metadata']) == META_NAMES, 'Missing or undeclared metadata fields')
    source = supplement['sources']
    for ref in source.values():
        validate_schema(ref, contracts.REF)
    docs = {name: document(ref) for name, ref in source.items() if name != 'replay_implementation'}
    checked(source['replay_implementation'])
    meta = supplement['metadata']
    training, final, replay = docs['training_audit'], docs['final_pixel_audit'], docs['replay_output']
    freeze, index, replay_contract = docs['all_models_freeze'], docs['final_index'], docs['replay_contract']
    panel, flight = docs['panel_context'], docs['original_flight_context']
    require('qualification_subset' in panel and 'original_flight' in flight, 'Real partial contexts required')
    require(panel.get('no_scores_models_or_report_export_created') is True, 'Unexpected panel context')
    require(training.get('CPU_only_no_inference') is True and training.get('FINAL_access_by_checker') is False, 'Wrong training audit')
    for field in ['shared_TRAIN_counts_and_median_frequency_weights_recomputed', 'all_selected_models_frozen_before_model_deadline']:
        require(training.get(field) is True, 'Training audit incomplete: ' + field)
    require(training['all_model_freeze_sha256'] == source['all_models_freeze']['sha256'], 'Training/freeze join failed')
    require(final.get('all_expected_cells_recounted') is True and final.get('all20_FINAL_views_retained') is True
            and final.get('all_shared_GT_supports_exactly_match') is True, 'FINAL audit incomplete')
    require(final.get('CPU_pixel_arithmetic_only') is True and final.get('model_inference_or_fit_or_new_flight') is False, 'Wrong FINAL audit')
    require(final['index_sha256'] == source['final_index']['sha256']
            and final['all_model_freeze_sha256'] == source['all_models_freeze']['sha256'], 'FINAL source join failed')
    seeds = training['selected_seed_prefix']
    require(1 <= len(seeds) <= 3 and seeds == [50, 51, 52][:len(seeds)], 'Not a complete fixed seed prefix')
    require(seeds == final['selected_seed_prefix'] == freeze['selected_seed_prefix'] == replay_contract['expected_seeds'], 'Seed identities differ')
    for field in ['all_equal_updates', 'paired_initial_states_and_orders_match', 'no_winner_seed_selection', 'seed_count_stopped_only_by_clock_not_accuracy']:
        require(freeze.get(field) is True, 'Freeze does not prove ' + field)
    require(freeze.get('planned_seeds') == [50, 51, 52] and freeze.get('FINAL_images_GT_scores_opened') == 0, 'Wrong model freeze')
    protocol = copy.deepcopy(meta['protocol'])
    require('expected_seeds' not in protocol and 'default_seeds' not in protocol, 'Do not override audited seed identities')
    protocol.update(expected_seeds=copy.deepcopy(seeds), default_seeds=copy.deepcopy(freeze['planned_seeds']))
    require(protocol['source']['sha256'] == training['protocol_sha256'] == freeze['protocol_sha256'], 'Protocol pin differs')
    qualification = merge_preserving_context(panel['qualification_subset'], meta['qualification_completion'])
    require(len(qualification['component_HDR_diagnostics']) == 72, 'All72 component HDR diagnostics required')
    expected_models = {(seed, domain) for seed in seeds for domain in ['raster', 'pt']}
    expected_cells = {(seed, train, target) for seed in seeds for train in ['raster', 'pt'] for target in ['raster', 'pt']}
    audited_models = keyed(training['models'], ['seed', 'domain'])
    frozen_models = keyed(freeze['models'], ['seed', 'domain'])
    model_extras = keyed(meta['model_supplements'], ['seed', 'training_domain'])
    require(set(audited_models) == set(frozen_models) == set(model_extras) == expected_models, 'Missing model or supplementary metadata')
    models = []
    for key in sorted(expected_models):
        audit, raw, extra = audited_models[key], frozen_models[key], model_extras[key]
        require(set(extra) == MODEL_EXTRA, 'Wrong model supplement fields: ' + str(key))
        require_unrecorded_timing(extra, ['fit_started_utc', 'selection_wall_s'],
                                  'selection_and_start_not_recorded')
        for field in ['all30_epoch_frame_and_pooled_confusions_consistent', 'all20_actual_selected_DEV_prediction_confusions_recounted', 'fresh_initial_and_selected_tensors_finite']:
            require(audit.get(field) is True, 'Model audit incomplete: ' + field)
        require(audit['changed_initial_tensors'] > 0 and raw['updates'] == 1950 and raw['epochs'] == 30, 'Fresh equal-update fit required')
        require(extra['fit_receipt']['sha256'] == audit['MODEL_FREEZE_sha256'], 'Wrong actual model freeze receipt')
        require(extra['weights']['sha256'] == audit['weights_sha256'] == raw['weights_sha256'], 'Wrong model weights')
        models.append({
            'model_key': extra['model_key'], 'seed': key[0], 'training_domain': key[1],
            'fresh_random_initialization': True,
            **{field: copy.deepcopy(audit[field]) for field in ['initial_tensor_sha256', 'sample_order_sha256', 'architecture_sha256', 'selected_epoch', 'frozen_utc']},
            **{field: copy.deepcopy(extra[field]) for field in ['config', 'weights', 'fit_receipt', 'fit_started_utc', 'selection_wall_s', *TIMING_EVIDENCE]},
            'updates': raw['updates'], 'TRAIN_views': 65, 'DEV_views': 20,
            'selection_domain': key[1], 'selection_rule': 'own_DEV_core_then_bus_then_earliest_epoch',
            'training_wall_s': audit['epoch_training_wall_seconds'],
        })
    audited_cells = keyed(final['cells'], ['seed', 'training_domain', 'evaluation_domain'])
    index_cells = keyed(index['cells'], ['seed', 'training_domain', 'evaluation_domain'])
    cell_extras = keyed(meta['cell_supplements'], ['seed', 'training_domain', 'evaluation_domain'])
    require(set(audited_cells) == set(index_cells) == set(cell_extras) == expected_cells, 'Missing actual2x2 cell or metadata')
    pending = {}

    def small_ref(name, value):
        path = (output_dir / 'cell-sources' / name).resolve()
        payload = encoded(value)
        pending[path] = payload
        return {'path': str(path), 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}

    cells = []
    for key in sorted(expected_cells):
        audited, raw, extra = audited_cells[key], index_cells[key], cell_extras[key]
        require(set(extra) == CELL_EXTRA, 'Wrong cell supplement fields: ' + str(key))
        require_unrecorded_timing(extra, ['scoring_started_utc', 'scoring_wall_s'],
                                  'per_cell_not_recorded')
        require(audited['view_ids'] == protocol['FINAL_view_ids'] == index['FINAL_view_ids'] == list(range(85, 105)), 'All20 FINAL views required')
        require(audited['score_receipt_sha256'] == raw['score_receipt']['sha256'], 'Wrong score receipt')
        require(audited['weights_sha256'] == raw['weights']['sha256'] == audited_models[key[:2]]['weights_sha256'], 'Cell/model weights differ')
        require(len(raw['frames']) == len(audited['frames']) == 20, 'Incomplete source frame list')
        for indexed, counted in zip(raw['frames'], audited['frames']):
            require(indexed['capture_index'] == counted['capture_index'], 'Frame order differs')
            for label in ['RGB', 'GT', 'prediction']:
                require(indexed[label]['sha256'] == counted[label + '_sha256'], 'Actual pixel/source join differs')
        stem = 'seed' + str(key[0]) + '-' + key[1] + '-on-' + key[2]
        audit_ref = source['final_pixel_audit']
        cm = small_ref(stem + '-confusion.json', {'schema': 'audited-confusion-byte-value-copy-v1', 'audit': audit_ref,
                                                  'seed': key[0], 'training_domain': key[1], 'evaluation_domain': key[2],
                                                  'confusion': audited['confusion']})
        images = small_ref(stem + '-images.json', {'audit': audit_ref, 'frames': [{'view_id': row['capture_index'], 'RGB': row['RGB'], 'prediction': row['prediction']} for row in raw['frames']]})
        labels = small_ref(stem + '-GT.json', {'audit': audit_ref, 'frames': [{'view_id': row['capture_index'], 'GT': row['GT']} for row in raw['frames']]})
        copied = ['seed', 'training_domain', 'evaluation_domain', 'weights_sha256', 'view_ids', 'view_count',
                  'valid_pixels', 'ignored_pixels', 'core_IoU', 'all_foreground_IoU',
                  'background_to_sunshield_fraction', 'class_metrics']
        cells.append({**{field: copy.deepcopy(audited[field]) for field in copied},
                      'image_manifest': images, 'GT_manifest': labels, 'confusion_matrix': cm,
                      'score_receipt': copy.deepcopy(raw['score_receipt']),
                      **{field: copy.deepcopy(extra[field]) for field in ['scoring_started_utc', 'scoring_wall_s', *TIMING_EVIDENCE]}})
    normalized_replay = adapt_replay(replay, replay_contract, source, seeds, models, flight['original_flight'], meta)
    provenance = copy.deepcopy(meta['provenance'])
    provenance += copy.deepcopy(panel.get('provenance', [])) + copy.deepcopy(flight.get('provenance', []))
    provenance += list(copy.deepcopy(source).values()) + [supplement_ref]
    for row in [*meta['model_supplements'], *meta['cell_supplements']]:
        provenance += [copy.deepcopy(row['timing_source']), *copy.deepcopy(row['chronology_evidence'])]
    candidate = {
        'schema': 'jwst-matched-full-study-inputs-v1', 'protocol': protocol,
        'qualification': qualification, 'models': models, 'cells': cells,
        'primary_contrasts': copy.deepcopy(final['primary_contrasts']),
        'primary_mean_difference_pp': final['primary_mean_difference_pp'],
        'examples': copy.deepcopy(meta['examples']), 'original_flight': copy.deepcopy(flight['original_flight']),
        'replay': normalized_replay, 'timing': copy.deepcopy(meta['timing']), 'cost': copy.deepcopy(meta['cost']),
        'scope': copy.deepcopy(meta['scope']), 'provenance': provenance,
        'reproduction_entry_point': meta['reproduction_entry_point'],
    }
    validate_schema(candidate, contracts.SCHEMA)
    require(candidate['replay']['status'] == 'completed', 'Required actual replay absent')
    require({row['seed'] for row in protocol['attempts']} == set(protocol['all_attempted_seeds']), 'All attempts must be explicit')
    attempt_keys = keyed(protocol['attempts'], ['seed', 'training_domain'])
    require(set(attempt_keys) == {(seed, domain) for seed in protocol['all_attempted_seeds'] for domain in ['raster', 'pt']}, 'Both attempt statuses required, including incomplete pairs')
    for key in expected_models:
        require(attempt_keys[key]['status'] == 'complete', 'Selected model attempt is not complete')
    for ref in [*refs(candidate), *refs(meta), *source_refs(index), *source_refs(replay_contract)]:
        path = Path(ref['path'])
        if path in pending:
            require(ref['sha256'] == hashlib.sha256(pending[path]).hexdigest() and ref['bytes'] == len(pending[path]), 'Generated source binding differs')
        else:
            checked(ref)
    return candidate, pending


def adapt_replay(report, contract, source, seeds, models, original, meta):
    require(meta['replay_not_used_for_selection'] is True, 'Explicit root nonselection declaration required')
    checked(meta['replay_nonselection_source'])
    require(report.get('schema') == 'native63-fixed-trajectory-observation-replay-v1'
            and report.get('mode') == 'qualified_paired_predictions'
            and report.get('unflown_alternative_proposals') is True, 'Original seam replay cannot substitute for new-model replay')
    require(report['contract_sha256'] == source['replay_contract']['sha256'], 'Replay contract pin differs')
    require(report.get('semantic_GT_consumed') is False and report.get('original_RGB_depth_quality_fixed') is True
            and report.get('identity_registry_only_change') is True, 'Replay scope/gate changed')
    require(report['policy_checkpoint_sha256'] == original['actor_checkpoint_sha256'], 'Replay changed actor')
    require(report['decisions'] == 127 and report['captures'] == 63
            and len(report['decision_rows']) == 127 and len(report['capture_rows']) == 63, 'Replay incomplete')
    require([row['capture_index'] for row in report['capture_rows']] == list(range(63)), 'Actual63 capture order differs')
    require(contract.get('schema') == 'qualified-paired-predictions-native63-fixed-trace-v1'
            and contract.get('qualified') is True and contract.get('models_frozen_before_final_scores') is True, 'Unqualified replay inputs')
    implementation = source['replay_implementation']
    implementation_pins = [value for path, value in report['source_files'].items()
                           if Path(path).name == Path(implementation['path']).name]
    require(implementation_pins == [implementation['sha256']], 'Replay implementation/source identity differs')
    by_model = {row['id']: row for row in contract['models']}
    weights = {(row['seed'], row['training_domain']): row['weights']['sha256'] for row in models}
    require(len(by_model) == len(weights), 'Replay model count differs')
    for row in by_model.values():
        require(row['weights']['sha256'] == weights[(row['seed'], row['training_domain'])], 'Replay used a different model')
    streams = {row['id']: row for row in contract['streams']}
    require(len(streams) == 4 * len(seeds) and set(report['summary']) == set(streams), 'Replay streams incomplete')
    results = []
    for name, summary in report['summary'].items():
        stream, model = streams[name], by_model[streams[name]['model_id']]
        identity = (summary['seed'], summary['training_domain'], summary['render_domain'])
        require(identity == (model['seed'], model['training_domain'], stream['render_domain']), 'Replay stream identity differs')
        require([row['capture_index'] for row in stream['captures']] == list(range(63)), 'Replay stream lacks actual63poses')
        for index, capture in enumerate(stream['captures']):
            details = report['capture_rows'][index]['streams'][name]
            require(details['RGB_sha256'] == capture['rgb']['sha256'] and details['prediction_mask_sha256'] == capture['mask']['sha256'], 'Replay mask/RGB binding differs')
            camera = document(capture['camera_qualification'])
            require(camera.get('passed') is True and camera.get('independent_I4_review_still_required') is False,
                    'Independent actual camera qualification absent')
            checked(camera['independent_actual_camera_review'])
        results.append({'seed': identity[0], 'training_domain': identity[1], 'render_domain': identity[2],
                        'decisions': report['decisions'],
                        'changed_inputs': summary['numeric_inputs_different_from_recorded_at_original_1e_7_tolerance'],
                        'changed_argmax_actions': summary['proposals_different_from_recorded_action'],
                        'max_absolute_input_difference': summary['max_absolute_observation_difference_from_recorded'],
                        'max_absolute_probability_difference': summary['max_absolute_probability_difference_from_recorded']})
    require({(row['seed'], row['training_domain'], row['render_domain']) for row in results}
            == {(seed, train, render) for seed in seeds for train in ['raster', 'pt'] for render in ['raster', 'pt']}, 'Replay matrix incomplete')
    pairs = []
    actual_pairs = set()
    for row in report['pairwise_fixed_trace_comparisons']:
        require(row['left_stream'] in streams and row['right_stream'] in streams, 'Unknown pairwise replay stream')
        left,right=streams[row['left_stream']],streams[row['right_stream']]
        lm,rm=by_model[left['model_id']],by_model[right['model_id']]
        require(lm['seed']==rm['seed']==row['seed'],'Pairwise model seed differs')
        if row['kind']=='same_model_two_render_inputs':
            require(left['model_id']==right['model_id'] and lm['weights']['sha256']==rm['weights']['sha256'],'Same-model comparison changed weights')
            training_domain,render_domain=lm['training_domain'],None
        else:
            require(left['render_domain']==right['render_domain'],'Same-render comparison changed render input')
            training_domain,render_domain=None,left['render_domain']
        identity = (row['seed'], row['kind'], frozenset([row['left_stream'], row['right_stream']]))
        require(identity not in actual_pairs, 'Duplicate pairwise comparison')
        actual_pairs.add(identity)
        pairs.append({'seed': row['seed'], 'comparison': row['kind'], 'left_stream': row['left_stream'],
                      'training_domain':training_domain,'render_domain':render_domain,
                      'right_stream': row['right_stream'], 'decisions': row['decisions'],
                      'changed_inputs': row['changed_numeric_inputs_at_original_1e_7_tolerance'],
                      'changed_argmax_actions': row['changed_proposed_argmax_actions'],
                      'max_absolute_input_difference': row['max_absolute_observation_difference']})
    require(len(pairs) == 4 * len(seeds), 'Replay pairwise results incomplete')
    stream_keys = {(by_model[row['model_id']]['seed'], by_model[row['model_id']]['training_domain'], row['render_domain']): name
                   for name, row in streams.items()}
    expected_pairs = set()
    for seed in seeds:
        for train in ['raster', 'pt']:
            expected_pairs.add((seed, 'same_model_two_render_inputs', frozenset([stream_keys[(seed, train, 'raster')], stream_keys[(seed, train, 'pt')]])))
        for render in ['raster', 'pt']:
            expected_pairs.add((seed, 'same_render_two_models', frozenset([stream_keys[(seed, 'raster', render)], stream_keys[(seed, 'pt', render)]])))
    require(actual_pairs == expected_pairs, 'Pairwise identities do not match every model/render comparison')
    return {'status': 'completed', 'kind': 'offline_fixed_trajectory', 'is_new_flight': False,
            'description': meta['replay_description'], 'source_trace_sha256': original['original_trace_sha256'],
            'evidence': [source['replay_output'], source['replay_contract'], source['replay_implementation'], meta['replay_nonselection_source'], *meta['replay_extra_evidence']],
            'results': results, 'pairwise_results': pairs, 'all63_actual_flight_poses_verified': True,
            'not_used_for_recipe_checkpoint_seed_selection': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-source', action='store_true')
    parser.add_argument('--describe-supplement', action='store_true')
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--supplement-sha256')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.check_source:
        ast.parse(Path(__file__).read_text(encoding='utf-8'))
        print(json.dumps({'source_parses': True, 'candidate_created': False, 'acceptance_created': False}))
        return
    if args.describe_supplement:
        print(json.dumps(describe(), indent=2))
        return
    require(args.supplement and args.supplement_sha256 and args.output_dir,
            'Pinned real supplement and fresh explicit candidate output directory required')
    require(not args.output_dir.exists(), 'Existing output refused')
    require(sha(args.supplement) == args.supplement_sha256, 'Supplement hash differs')
    supplement_ref = {'path': str(args.supplement.resolve()), 'sha256': args.supplement_sha256,
                      'bytes': args.supplement.stat().st_size}
    supplement = absolutize(read(args.supplement), args.supplement.resolve().parent)
    candidate, pending = assemble(supplement, args.output_dir.resolve(), supplement_ref)
    if args.validate_only:
        print(json.dumps({'candidate_schema_and_source_joins_valid': True, 'written': False,
                          'scientific_acceptance': False}))
        return
    args.output_dir.mkdir(parents=True)
    for path, payload in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(payload)
    target = args.output_dir / 'CANDIDATE-INPUTS.json'
    with target.open('xb') as stream:
        stream.write(encoded(candidate))
    receipt = {'schema': 'candidate-normalization014-v1', 'candidate_only': True,
               'candidate_sha256': sha(target), 'normalizer_sha256': sha(__file__),
               'contracts_sha256': supplement['contracts_sha256'], 'supplement': supplement_ref,
               'sources': supplement['sources'], 'small_actual_source_copies': len(pending),
               'no_metric_recount_inference_training_or_report_export': True,
               'root_acceptance_created': False, 'scientific_acceptance': False}
    (args.output_dir / 'CANDIDATE-RECEIPT.json').write_bytes(encoded(receipt))
    print(json.dumps({'candidate': str(target), 'sha256': receipt['candidate_sha256'],
                      'candidate_only': True, 'scientific_acceptance': False}))


if __name__ == '__main__':
    main()
