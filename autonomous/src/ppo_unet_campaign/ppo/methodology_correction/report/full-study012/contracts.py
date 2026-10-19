"""Strict normalization contract. Root owns qualification and score recounts."""
from datetime import datetime
from pathlib import Path
import hashlib
import json


def obj(properties, required=None):
    return {'type': 'object', 'additionalProperties': False, 'properties': properties,
            'required': list(properties) if required is None else required}


def array(item, minimum=1):
    return {'type': 'array', 'minItems': minimum, 'items': item}


TEXT = {'type': 'string', 'minLength': 1}
HASH = {'type': 'string', 'pattern': '^[a-f0-9]{64}$'}
NUMBER = {'type': 'number', 'minimum': 0}
COUNT = {'type': 'integer', 'minimum': 0}
FRACTION = {'type': ['number', 'null'], 'minimum': 0, 'maximum': 1}
TIME = {'type': 'string', 'format': 'date-time'}
OPTIONAL_TIME = {'type': ['string', 'null'], 'format': 'date-time'}
OPTIONAL_NUMBER = {'type': ['number', 'null'], 'minimum': 0}
DOMAIN = {'enum': ['raster', 'pt']}
SEED = {'type': 'integer', 'minimum': 0}
TRUE = {'const': True}
FALSE = {'const': False}
REF = obj({'path': TEXT, 'sha256': HASH, 'bytes': COUNT})
CLASS = obj({'class_id': {'type': 'integer', 'minimum': 0, 'maximum': 9},
             'name': TEXT, 'support_px': COUNT, 'predicted_px': COUNT,
             'intersection_px': COUNT, 'union_px': COUNT, 'false_positive_px': COUNT,
             'IoU': FRACTION, 'precision': FRACTION, 'recall': FRACTION})
GATE_ROW = obj({'gate_name': TEXT, 'metric_definition': TEXT, 'component': TEXT,
                'class_id': {'type': ['integer', 'null'], 'minimum': 0, 'maximum': 9},
                'support_px': COUNT, 'denominator_definition': TEXT,
                'observed_fraction': NUMBER, 'limit_fraction': NUMBER,
                'status': {'enum': ['pass', 'fail', 'not_evaluated']}})
HISTORY = obj({'audience_label': TEXT, 'performed_utc': TIME, 'source': REF,
               'status': {'enum': ['pass', 'fail', 'unexecuted']},
               'condition_description': TEXT, 'selection_chronology': TEXT,
               'rows': array(GATE_ROW, 0)})
STABILITY_MEASUREMENT = obj({'space': {'enum': ['native', 'exact_letterboxed_input']},
                             'fixture_or_view': TEXT, 'metric_definition': TEXT,
                             'component': TEXT, 'support_px': COUNT,
                             'denominator_definition': TEXT, 'observed': NUMBER,
                             'limit': NUMBER, 'unit': {'enum': ['RGB_counts', 'percentage_points', 'fraction']},
                             'status': {'const': 'pass'}, 'source': REF})
STABILITY = obj({'name': {'const': 'RGB and model-input stability'},
                  'design_acceptance': REF, 'frozen_Node_amendment': REF,
                  'Node_amendment_frozen_utc': TIME, 'exact_metric_definitions': REF,
                  'component_HDR_is_disclosed_diagnostic_only': TRUE,
                  'body_HDR_limit_fraction': {'const': 0.05},
                  'body_MAE_limit_counts': {'const': 2}, 'body_P99_limit_counts': {'const': 20},
                  'every_visible_family_MAE_limit_counts': {'const': 3},
                  'classifier_core_and_each_core_limit_pp': {'const': 1},
                  'native_and_exact_letterboxed_inputs_checked': TRUE,
                  'camera_units_GT_profiles_reset_fixtures_features_verified': TRUE,
                  'no_native_visible_family_disappears_at_model_input': TRUE,
                  'full_panel_acceptance': REF, 'measurements': array(STABILITY_MEASUREMENT)})
AMENDMENT = obj({'source': REF, 'accepted_utc': TIME, 'effective_utc': TIME,
                 'reason': TEXT, 'selection_uses_model_scores': FALSE,
                 'declared_before_affected_generation_fits_and_FINAL': TRUE})
MODEL = obj({'model_key': TEXT, 'seed': SEED, 'training_domain': DOMAIN,
             'fresh_random_initialization': TRUE, 'initial_tensor_sha256': HASH,
             'sample_order_sha256': HASH, 'architecture_sha256': HASH,
             'config': REF, 'weights': REF, 'fit_receipt': REF,
             'updates': {'const': 1950}, 'TRAIN_views': {'const': 65}, 'DEV_views': {'const': 20},
             'selected_epoch': {'type': 'integer', 'minimum': 1, 'maximum': 30},
             'selection_domain': DOMAIN,
             'selection_rule': {'const': 'own_DEV_core_then_bus_then_earliest_epoch'},
             'fit_started_utc': OPTIONAL_TIME, 'frozen_utc': TIME,
             'training_wall_s': NUMBER, 'selection_wall_s': OPTIONAL_NUMBER,
             'timing_availability': {'enum': ['recorded', 'selection_and_start_not_recorded']},
             'timing_source': REF, 'chronology_evidence': array(REF), 'chronology_definition': TEXT})
CELL = obj({'seed': SEED, 'training_domain': DOMAIN, 'evaluation_domain': DOMAIN,
            'weights_sha256': HASH, 'image_manifest': REF, 'GT_manifest': REF,
            'score_receipt': REF, 'confusion_matrix': REF,
            'view_ids': array({'type': 'integer'}), 'view_count': {'const': 20},
            'valid_pixels': COUNT, 'ignored_pixels': COUNT,
            'core_IoU': FRACTION, 'all_foreground_IoU': FRACTION,
            'background_to_sunshield_fraction': FRACTION,
            'class_metrics': {'type': 'array', 'minItems': 10, 'maxItems': 10, 'items': CLASS},
            'scoring_started_utc': OPTIONAL_TIME, 'scoring_wall_s': OPTIONAL_NUMBER,
            'timing_availability': {'enum': ['recorded', 'per_cell_not_recorded']},
            'timing_source': REF, 'chronology_evidence': array(REF), 'chronology_definition': TEXT})
MASK = obj({'raw_ids': REF, 'display_png': REF, 'class_map': REF,
            'display_source_sha256': HASH, 'display_is_palette_only': TRUE})
PREDICTION = obj({'seed': SEED, 'training_domain': DOMAIN, 'evaluation_domain': DOMAIN,
                  'weights_sha256': HASH, 'input_RGB_sha256': HASH, 'GT_sha256': HASH,
                  'prediction': MASK})
EXAMPLE = obj({'view_id': {'type': 'integer'}, 'selection_frozen_utc': TIME,
               'purpose': {'enum': ['fixed', 'descriptive_best_case', 'descriptive_worst_case']},
               'selection_rule': {'enum': ['fixed_FINAL85_or94_before_outcomes', 'seed50_PT_on_PT_best_core_after_freeze_lowest_index_tie', 'seed50_PT_on_PT_worst_core_after_freeze_lowest_index_tie']},
               'ranking_scores': {'anyOf': [{'type': 'null'}, REF]},
               'no_training_or_aggregate_filtering': TRUE,
               'camera_receipt': REF, 'raster_RGB': REF, 'pt_RGB': REF,
               'reference': MASK, 'predictions': array(PREDICTION),
               'region_comparison': obj({'correct_regions_png': REF, 'missed_or_confused_regions_png': REF,
                                          'source_prediction_sha256': HASH, 'source_GT_sha256': HASH,
                                          'display_derivation_receipt': REF})})
ATTEMPT = obj({'seed': SEED, 'training_domain': DOMAIN,
               'status': {'enum': ['complete', 'failed', 'stopped', 'not_started']},
               'reason': TEXT, 'started_utc': {'type': ['string', 'null'], 'format': 'date-time'},
               'receipt': REF, 'available_results': array(REF, 0),
               'updates_completed': COUNT, 'wall_s': NUMBER})

SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    '$id': 'urn:jwst:matched-full-study-inputs:1',
    **obj({
        'schema': {'const': 'jwst-matched-full-study-inputs-v1'},
        'protocol': obj({'source': REF, 'frozen_utc': TIME, 'expected_seeds': array(SEED),
                         'default_seeds': {'const': [50, 51, 52]},
                         'seed_amendment': {'anyOf': [{'type': 'null'}, AMENDMENT]},
                         'all_attempted_seeds': array(SEED), 'attempts': array(ATTEMPT),
                         'primary_contrast': {'const': 'PT_target_PT_trained_minus_raster_trained_core_IoU'},
                         'split_manifest': REF, 'TRAIN_views_per_domain': {'const': 65},
                         'DEV_views_per_domain': {'const': 20},
                         'FINAL_view_ids': {'type': 'array', 'minItems': 20, 'maxItems': 20,
                                            'uniqueItems': True, 'items': {'type': 'integer'}},
                         'scope_amendment': AMENDMENT,
                         'FINAL_generation_started_utc': OPTIONAL_TIME,
                         'FINAL_generation_start_availability': {'enum': ['recorded', 'not_recorded']},
                         'FINAL_generation_gate_opened_utc': TIME,
                         'FINAL_generation_chronology_evidence': array(REF),
                         'FINAL_generation_chronology_definition': TEXT,
                         'confirmatory_results_frozen_utc': TIME,
                         'model_freeze_deadline_utc': TIME, 'science_freeze_deadline_utc': TIME,
                         'target_delivery_utc': TIME, 'hard_delivery_deadline_utc': TIME}),
        'qualification': obj({'active_contract': REF, 'design_accepted_utc': TIME,
                              'first_NEW_post_amendment_capture_utc': {'anyOf': [{'type': 'null'}, TIME]},
                              'new_post_amendment_capture_count': COUNT,
                              'capture_chronology_definition': TEXT,
                              'reused_pre_amendment_captures': array(obj({'source': REF,
                                                                          'original_capture_utc': TIME,
                                                                          'original_condition_description': TEXT,
                                                                          'allowed_use_under_amendment': TEXT,
                                                                          'reuse_authorization': REF,
                                                                          'not_regenerated_or_redated': TRUE}), 0),
                              'qualification_completed_utc': TIME,
                              'active_condition_description': TEXT,
                              'active_gate_definitions': array(GATE_ROW),
                              'body_5_percent_definition': TEXT,
                              'body_5_percent_limit_unchanged': {'const': 0.05},
                              'stability_design': STABILITY,
                              'component_HDR_diagnostics': array(obj({'view_id': {'type': 'integer'},
                                                                       'comparison': TEXT,
                                                                       'class_id': {'type': 'integer', 'minimum': 1, 'maximum': 9},
                                                                       'name': TEXT, 'support_px': COUNT,
                                                                       'relative_L1': {'anyOf': [{'type': 'null'}, NUMBER]},
                                                                       'reference_abs_RGB_sum': {'anyOf': [{'type': 'null'}, NUMBER]},
                                                                       'absolute_mean_RGB_change': {'anyOf': [{'type': 'null'}, NUMBER]},
                                                                       'old10_percent_sensitivity_pass': {'type': ['boolean', 'null']},
                                                                       'rejected15_percent_sensitivity_pass': {'type': ['boolean', 'null']},
                                                                       'is_hard_gate': FALSE, 'source': REF})),
                              'all85_TRAIN_DEV_inputs_qualified': TRUE,
                              'complete_input_manifest': REF,
                              'paired_camera_geometry_GT_verified': TRUE,
                              'raster_verified_not_path_tracing': TRUE,
                              'raster_mode_name': TEXT, 'pt_mode_name': TEXT,
                              'all_declared_views_retained': TRUE,
                              'no_report_added_support_exclusions': TRUE,
                              'original10_percent_failure': HISTORY,
                              'all_component15_percent_precheck': HISTORY,
                              'single_pair_stability_diagnostic': HISTORY,
                              'other_history': array(HISTORY, 0),
                              'native_material_readiness': TEXT,
                              'independent_qualification_receipt': REF}),
        'models': array(MODEL), 'cells': array(CELL),
        'primary_contrasts': array(obj({'seed': SEED, 'difference_pp': {'type': 'number'}})),
        'primary_mean_difference_pp': {'type': 'number'},
        'examples': array(EXAMPLE),
        'original_flight': obj({'source': REF, 'image': REF, 'image_caption': TEXT,
                                'movie': REF, 'movie_caption': TEXT, 'movie_QA': REF,
                                'preserved_flight_recheck': REF,
                                'inspection_targets_met': TRUE, 'safe_return': TRUE,
                                'coverage_definition': TEXT, 'image_detail_proxy_definition': TEXT,
                                'component_coverage': array(obj({'name': TEXT,
                                                                 'credited_geometric_fraction': FRACTION,
                                                                 'accepted_image_detail_proxy_fraction': FRACTION,
                                                                 'declared_proxy_target_fraction': FRACTION})),
                                'capture_count': {'const': 63}, 'decisions': {'const': 127},
                                'contacts': {'const': 0}, 'path_length_m': NUMBER,
                                'home_error_m': NUMBER, 'mission_time_s': NUMBER,
                                'changed_feedback_inputs': {'const': 105},
                                'changed_argmax_actions': {'const': 0},
                                'original_model_weights_sha256': HASH,
                                'actor_checkpoint_sha256': HASH,
                                'original_trace_sha256': HASH,
                                'PPO_ancestry_and_control_scope': TEXT}),
        'replay': obj({'status': {'enum': ['not_performed', 'completed']},
                       'kind': {'const': 'offline_fixed_trajectory'}, 'is_new_flight': FALSE,
                       'description': TEXT, 'source_trace_sha256': HASH,
                       'evidence': array(REF, 0),
                       'results': array(obj({'seed': SEED, 'training_domain': DOMAIN,
                                             'render_domain': DOMAIN,
                                             'decisions': {'const': 127}, 'changed_inputs': COUNT,
                                             'changed_argmax_actions': COUNT,
                                             'max_absolute_input_difference': NUMBER,
                                             'max_absolute_probability_difference': NUMBER}), 0),
                       'pairwise_results': array(obj({'seed': SEED,
                                                       'comparison': {'enum': ['same_model_two_render_inputs', 'same_render_two_models']},
                                                       'training_domain': {'enum': ['raster', 'pt', None]},
                                                       'render_domain': {'enum': ['raster', 'pt', None]},
                                                       'left_stream': TEXT, 'right_stream': TEXT,
                                                       'decisions': {'const': 127}, 'changed_inputs': COUNT,
                                                       'changed_argmax_actions': COUNT,
                                                       'max_absolute_input_difference': NUMBER}), 0),
                       'all63_actual_flight_poses_verified': {'type': 'boolean'},
                       'not_used_for_recipe_checkpoint_seed_selection': TRUE}),
        'timing': obj({'input_generation_wall_s': NUMBER, 'qualification_wall_s': OPTIONAL_NUMBER,
                       'qualification_timing_availability': {'enum': ['recorded', 'not_recorded']},
                       'qualification_timing_source': REF, 'qualification_timing_scope': TEXT,
                       'FINAL_generation_wall_s': NUMBER, 'total_fit_wall_s': NUMBER,
                       'total_scoring_wall_s': NUMBER, 'wall_time_definition': TEXT,
                       'hardware_and_concurrency': TEXT, 'timing_receipt': REF,
                       'renderer_records': array(obj({'domain': DOMAIN, 'frames': COUNT,
                                                       'wall_s': NUMBER,
                                                       'measurement_kind': {'enum': ['whole_frame_wall', 'GPU_stage_timer', 'process_wall']},
                                                       'scope': TEXT, 'hardware': TEXT, 'receipt': REF}))}),
        'cost': obj({'status': {'enum': ['reconciliation_pending', 'settled']},
                      'commitment_bound_USD': {'anyOf': [{'type': 'null'}, NUMBER]},
                      'settled_spend_USD': {'anyOf': [{'type': 'null'}, NUMBER]},
                      'storage_transfer_pending': {'type': 'boolean'},
                      'definition': TEXT, 'receipt': REF}),
        'scope': obj({'FINAL_geometric_shift': TEXT, 'historical_direction_overlap': TEXT,
                      'fresh_fit_holdout_definition': TEXT, 'material_and_label_limitations': TEXT,
                      'result_interpretation': TEXT, 'physical_camera_generalization_claim': FALSE,
                      'navigation_superiority_claim': FALSE, 'smaller_gap_is_acceptance_gate': FALSE}),
        'provenance': array(REF), 'reproduction_entry_point': TEXT,
    })
}

for optional in ['coverage_definition', 'image_detail_proxy_definition', 'component_coverage']:
    SCHEMA['properties']['original_flight']['required'].remove(optional)

ACCEPTANCE_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    **obj({'schema': {'const': 'root-accepted-full-study-report-inputs-v1'},
           'normalized_input_sha256': HASH, 'accepted_utc': TIME,
           'independent_scientific_review': {'const': 'accepted'},
           'active_protocol_sha256': HASH, 'active_qualification_contract_sha256': HASH,
           'all_expected_seed_pairs_complete': TRUE, 'all_attempts_disclosed': TRUE,
           'all_2x2_cells_and_class_supports_recounted': TRUE,
           'all_class_and_input_failures_retained': TRUE,
           'actual_example_pixels_and_predictions_verified': TRUE,
           'descriptive_example_rule_and_ties_verified': TRUE,
           'all_FINAL_views_retained_in_aggregates': TRUE,
           'source_freeze_and_selection_chronology_verified': TRUE,
           'required_native63_replay_completed': TRUE,
           'not_old_GN_or_adaptation_results': TRUE,
           'source_review_receipt': REF})
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def timestamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def validate(data, acceptance, input_path):
    from schema_check import validate as validate_schema
    for value, schema in [(data, SCHEMA), (acceptance, ACCEPTANCE_SCHEMA)]:
        validate_schema(value, schema)
    assert acceptance['normalized_input_sha256'] == sha(input_path)
    protocol, qualification = data['protocol'], data['qualification']
    stability = qualification['stability_design']
    assert timestamp(qualification['design_accepted_utc']) <= timestamp(qualification['qualification_completed_utc'])
    first_new = qualification['first_NEW_post_amendment_capture_utc']
    if qualification['new_post_amendment_capture_count'] == 0:
        assert first_new is None
    else:
        assert first_new is not None
        assert timestamp(qualification['design_accepted_utc']) <= timestamp(first_new) <= timestamp(qualification['qualification_completed_utc'])
        assert timestamp(stability['Node_amendment_frozen_utc']) <= timestamp(first_new)
    for reused in qualification['reused_pre_amendment_captures']:
        assert timestamp(reused['original_capture_utc']) <= timestamp(stability['Node_amendment_frozen_utc'])
    assert {row['space'] for row in stability['measurements']} == {'native', 'exact_letterboxed_input'}
    assert acceptance['active_protocol_sha256'] == protocol['source']['sha256']
    assert acceptance['active_qualification_contract_sha256'] == qualification['active_contract']['sha256']
    seeds = protocol['expected_seeds']
    assert len(set(seeds)) == len(seeds) and set(seeds).issubset(protocol['all_attempted_seeds'])
    assert seeds == [50, 51, 52][:len(seeds)], 'The accepted clock policy requires a fixed seed prefix'
    if seeds != [50, 51, 52]:
        assert protocol['seed_amendment'] is not None, 'Explicit accepted prospective seed amendment required'
    attempts = protocol['attempts']
    assert {row['seed'] for row in attempts} == set(protocol['all_attempted_seeds'])
    attempt_keys = [(row['seed'], row['training_domain']) for row in attempts]
    assert len(set(attempt_keys)) == len(attempt_keys)
    assert set(attempt_keys) == {(seed, domain) for seed in protocol['all_attempted_seeds'] for domain in ['raster', 'pt']}
    expected_models = {(seed, domain) for seed in seeds for domain in ['raster', 'pt']}
    models = {(row['seed'], row['training_domain']): row for row in data['models']}
    assert len(models) == len(data['models']) == len(expected_models) and set(models) == expected_models
    final_gate = timestamp(protocol['FINAL_generation_gate_opened_utc'])
    if protocol['FINAL_generation_start_availability'] == 'not_recorded':
        assert protocol['FINAL_generation_started_utc'] is None
        assert protocol['FINAL_generation_chronology_evidence'] and acceptance['source_freeze_and_selection_chronology_verified']
        final_recorded_start = None
    else:
        assert protocol['FINAL_generation_started_utc'] is not None
        final_recorded_start = timestamp(protocol['FINAL_generation_started_utc'])
        assert final_gate <= final_recorded_start
    for key, model in models.items():
        assert model['selection_domain'] == model['training_domain']
        assert next(row for row in attempts if (row['seed'], row['training_domain']) == key)['status'] == 'complete'
        if model['timing_availability'] == 'recorded':
            assert model['fit_started_utc'] is not None and model['selection_wall_s'] is not None
            assert timestamp(qualification['qualification_completed_utc']) <= timestamp(model['fit_started_utc']) <= timestamp(model['frozen_utc'])
        else:
            assert model['fit_started_utc'] is None and model['selection_wall_s'] is None
            assert model['chronology_evidence'] and acceptance['source_freeze_and_selection_chronology_verified']
            assert timestamp(qualification['qualification_completed_utc']) <= timestamp(model['frozen_utc'])
        assert timestamp(model['frozen_utc']) < final_gate
        if final_recorded_start is not None:
            assert timestamp(model['frozen_utc']) < final_recorded_start
        assert timestamp(model['frozen_utc']) <= timestamp(protocol['model_freeze_deadline_utc'])
    for seed in seeds:
        for name in ['initial_tensor_sha256', 'sample_order_sha256', 'architecture_sha256']:
            assert models[(seed, 'raster')][name] == models[(seed, 'pt')][name]
    expected_cells = {(seed, train, target) for seed in seeds for train in ['raster', 'pt'] for target in ['raster', 'pt']}
    cells = {(row['seed'], row['training_domain'], row['evaluation_domain']): row for row in data['cells']}
    assert len(cells) == len(data['cells']) == len(expected_cells) and set(cells) == expected_cells
    supports = []
    for key, cell in cells.items():
        assert cell['view_ids'] == protocol['FINAL_view_ids']
        assert cell['weights_sha256'] == models[key[:2]]['weights']['sha256']
        assert {row['class_id'] for row in cell['class_metrics']} == set(range(10))
        assert cell['core_IoU'] is not None
        if cell['timing_availability'] == 'recorded':
            assert cell['scoring_started_utc'] is not None and cell['scoring_wall_s'] is not None
            assert timestamp(cell['scoring_started_utc']) >= (final_recorded_start or final_gate)
        else:
            assert cell['scoring_started_utc'] is None and cell['scoring_wall_s'] is None
            assert cell['chronology_evidence'] and acceptance['source_freeze_and_selection_chronology_verified']
        assert sum(row['support_px'] for row in cell['class_metrics']) == cell['valid_pixels']
        core = [next(row['IoU'] for row in cell['class_metrics'] if row['class_id'] == cid) for cid in [1, 3, 4]]
        assert all(value is not None for value in core) and abs(sum(core) / 3 - cell['core_IoU']) < 1e-12
        for row in cell['class_metrics']:
            assert row['intersection_px'] <= min(row['support_px'], row['predicted_px'])
            assert row['union_px'] == row['support_px'] + row['predicted_px'] - row['intersection_px']
            assert row['false_positive_px'] == row['predicted_px'] - row['intersection_px']
            for value, denominator in [(row['IoU'], row['union_px']), (row['precision'], row['predicted_px']), (row['recall'], row['support_px'])]:
                assert value is None if denominator == 0 else value is not None and abs(value - row['intersection_px'] / denominator) < 1e-12
        supports.append({row['class_id']: row['support_px'] for row in cell['class_metrics']})
    assert all(row == supports[0] for row in supports), 'Shared reference support must remain identical across cells'
    assert {row['seed'] for row in data['primary_contrasts']} == set(seeds)
    assert len(data['primary_contrasts']) == len(seeds)
    differences = {seed: 100 * (cells[(seed, 'pt', 'pt')]['core_IoU'] - cells[(seed, 'raster', 'pt')]['core_IoU']) for seed in seeds}
    assert all(abs(row['difference_pp'] - differences[row['seed']]) < 1e-10 for row in data['primary_contrasts'])
    assert abs(data['primary_mean_difference_pp'] - sum(differences.values()) / len(seeds)) < 1e-10
    assert data['examples'][0]['view_id'] == 85
    assert data['examples'][0]['purpose'] == 'fixed'
    for example in data['examples']:
        assert example['view_id'] in protocol['FINAL_view_ids']
        predictions = {(row['seed'], row['training_domain'], row['evaluation_domain']): row for row in example['predictions']}
        assert len(predictions) == len(example['predictions'])
        if example['purpose'] == 'fixed':
            assert example['view_id'] in [85, 94] and example['ranking_scores'] is None
            assert example['selection_rule'] == 'fixed_FINAL85_or94_before_outcomes'
            assert timestamp(example['selection_frozen_utc']) < final_gate
            assert set(predictions) == expected_cells
        else:
            assert example['ranking_scores'] is not None and set(predictions) == {(50, 'pt', 'pt')}
            assert timestamp(example['selection_frozen_utc']) >= timestamp(protocol['confirmatory_results_frozen_utc'])
            which = 'best' if example['purpose'] == 'descriptive_best_case' else 'worst'
            assert example['selection_rule'] == 'seed50_PT_on_PT_' + which + '_core_after_freeze_lowest_index_tie'
        for key, prediction in predictions.items():
            assert prediction['weights_sha256'] == models[key[:2]]['weights']['sha256']
            assert prediction['input_RGB_sha256'] == example[key[2] + '_RGB']['sha256']
            assert prediction['GT_sha256'] == example['reference']['raw_ids']['sha256']
        assert example['region_comparison']['source_GT_sha256'] == example['reference']['raw_ids']['sha256']
        assert example['region_comparison']['source_prediction_sha256'] in {row['prediction']['raw_ids']['sha256'] for row in example['predictions']}
    assert qualification['original10_percent_failure']['status'] == 'fail'
    assert any(row['status'] == 'fail' and row['class_id'] == 4 and row['limit_fraction'] == 0.10 for row in qualification['original10_percent_failure']['rows'])
    assert qualification['all_component15_percent_precheck']['status'] == 'fail'
    assert {row['class_id'] for row in qualification['all_component15_percent_precheck']['rows']} >= {2, 7}
    assert all(any(row['class_id'] == class_id and row['status'] == 'fail' and row['limit_fraction'] == 0.15 for row in qualification['all_component15_percent_precheck']['rows']) for class_id in [2, 7])
    assert timestamp(qualification['all_component15_percent_precheck']['performed_utc']) <= timestamp(stability['Node_amendment_frozen_utc'])
    assert qualification['single_pair_stability_diagnostic']['status'] == 'pass'
    assert data['replay']['source_trace_sha256'] == data['original_flight']['original_trace_sha256']
    if data['cost']['status'] == 'reconciliation_pending':
        assert data['cost']['settled_spend_USD'] is None
    else:
        assert data['cost']['settled_spend_USD'] is not None
    timing = data['timing']
    if timing['qualification_timing_availability'] == 'not_recorded':
        assert timing['qualification_wall_s'] is None
    else:
        assert timing['qualification_wall_s'] is not None
    if data['replay']['status'] == 'not_performed':
        assert data['replay']['results'] == [] and data['replay']['evidence'] == []
    else:
        assert data['replay']['evidence']
    assert data['replay']['status'] == 'completed', 'Integrated delivery requires the actual native63 frozen-actor replay'
    assert data['replay']['all63_actual_flight_poses_verified'] is True
    replay_keys = [(row['seed'], row['training_domain'], row['render_domain']) for row in data['replay']['results']]
    assert len(replay_keys) == len(set(replay_keys)) and set(replay_keys) == expected_cells
    assert all(row['changed_inputs'] <= 127 and row['changed_argmax_actions'] <= 127 for row in data['replay']['results'])
    assert len(data['replay']['pairwise_results']) == 4 * len(seeds)
    assert all(row['seed'] in seeds and row['changed_inputs'] <= 127 and row['changed_argmax_actions'] <= 127 for row in data['replay']['pairwise_results'])
    same_model=[r for r in data['replay']['pairwise_results'] if r['comparison']=='same_model_two_render_inputs']
    same_render=[r for r in data['replay']['pairwise_results'] if r['comparison']=='same_render_two_models']
    assert {(r['seed'],r['training_domain']) for r in same_model}==expected_models
    assert all(r['render_domain'] is None for r in same_model)
    assert {(r['seed'],r['render_domain']) for r in same_render}==expected_models
    assert all(r['training_domain'] is None for r in same_render)
    return data
