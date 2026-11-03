"""Bind the actual candidate to completed audits after Root's visual/source review.

No inference, fitting, pixel scoring or report rendering. Refuses optimized Python.
Visual judgments were performed by Root on the actual paired and fixed85 sheets.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('Assertions are required')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'report/full-study012'))
import contracts
from schema_check import validate as schema_validate


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ref(path):
    return {'path': str(path.resolve()), 'sha256': sha(path), 'bytes': path.stat().st_size}


def read(path):
    return json.loads(Path(path).read_bytes())


def refs(value):
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256', 'bytes'}:
            yield value
        else:
            for child in value.values():
                yield from refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from refs(child)


def main():
    candidate = HERE / 'report/candidate014/CANDIDATE-INPUTS.json'
    expected = '05df6dd45b3fac72aa558c709b7ba08c6800a559b815e661f496ad1c61090b93'
    assert sha(candidate) == expected
    data = read(candidate)
    schema_validate(data, contracts.SCHEMA)
    unique = {}
    for item in refs(data):
        path = Path(item['path'])
        path = path if path.is_absolute() else candidate.parent / path
        key = str(path.resolve())
        if key not in unique:
            unique[key] = ref(path)
        assert unique[key]['bytes'] == item['bytes'] and unique[key]['sha256'] == item['sha256'], key
    pins = {
        'TRAINING120-AUDIT-014.json': '3c2f056ea9995442bfa0bfa777a69ee34e7b82629f28590c7004d4e48f9a448f',
        'TRAINING120-ATTEMPTS-014.json': '22d794eb29101eae66b0bb25fce2f562b2a5ce3421cd82843d0fc312e1c6d5dd',
        'FINAL20-PIXEL-AUDIT-014.json': '0e2f353385a05c7a40b81a44f91dfd687e43d462cb65567012897e4b258f5e3e',
        'FINAL20-TECHNICAL-AUDIT-014.json': '1e39c014abe8950c9a8dbc69cab40561c7365f88a64559951760fdd3fabc0be4',
        'NATIVE63-REPLAY-RECOUNT-014.json': '7056e824866713c88aea1c59c16db557c6508772acee88a9f3430980dd42db1e'
    }
    for name, digest in pins.items():
        assert sha(HERE / name) == digest
    training = read(HERE / 'TRAINING120-AUDIT-014.json')
    attempts = read(HERE / 'TRAINING120-ATTEMPTS-014.json')
    pixels = read(HERE / 'FINAL20-PIXEL-AUDIT-014.json')
    technical = read(HERE / 'FINAL20-TECHNICAL-AUDIT-014.json')
    recount = read(HERE / 'NATIVE63-REPLAY-RECOUNT-014.json')
    assert attempts['no_started_model_omitted'] and attempts['no_winner_seed_selection']
    assert len(data['protocol']['attempts']) == 6
    assert {(a['seed'], a['training_domain'], a['status']) for a in data['protocol']['attempts']} == {
        (s, d, 'complete' if s in [50, 51] else 'not_started') for s in [50, 51, 52] for d in ['raster', 'pt']}
    for model in data['models']:
        audited = next(x for x in training['models'] if x['seed'] == model['seed'] and x['domain'].lower() == model['training_domain'])
        for key in ['selected_epoch', 'initial_tensor_sha256', 'sample_order_sha256', 'architecture_sha256', 'frozen_utc']:
            assert model[key] == audited[key]
        assert model['weights']['sha256'] == audited['weights_sha256']
        assert model['updates'] == 1950 and model['selection_domain'] == model['training_domain']
        assert model['fit_started_utc'] is None and model['selection_wall_s'] is None
    assert len(data['models']) == 4 and len(data['cells']) == 8
    for cell in data['cells']:
        audited = next(x for x in pixels['cells'] if all(x[k] == cell[k] for k in ['seed', 'training_domain', 'evaluation_domain']))
        for key in ['weights_sha256', 'view_ids', 'view_count', 'valid_pixels', 'ignored_pixels', 'core_IoU', 'all_foreground_IoU', 'background_to_sunshield_fraction', 'class_metrics']:
            assert cell[key] == audited[key], key
        cm = read(cell['confusion_matrix']['path'])['confusion']
        assert cm == audited['confusion'] and cell['view_ids'] == list(range(85, 105))
        for cid, metric in enumerate(cell['class_metrics']):
            support, predicted = sum(cm[cid]), sum(row[cid] for row in cm)
            intersection = cm[cid][cid]
            union = support + predicted - intersection
            assert metric['support_px'] == support and metric['predicted_px'] == predicted
            assert metric['false_positive_px'] == predicted - intersection
            assert metric['IoU'] == (intersection / union if union else None)
        core = sum(cell['class_metrics'][c]['IoU'] for c in [1, 3, 4]) / 3
        assert abs(core - cell['core_IoU']) < 1e-12
        assert cell['scoring_started_utc'] is None and cell['scoring_wall_s'] is None
    deltas = [100 * (next(c['core_IoU'] for c in data['cells'] if c['seed'] == s and c['training_domain'] == 'pt' and c['evaluation_domain'] == 'pt') - next(c['core_IoU'] for c in data['cells'] if c['seed'] == s and c['training_domain'] == 'raster' and c['evaluation_domain'] == 'pt')) for s in [50, 51]]
    assert abs(sum(deltas) / 2 - data['primary_mean_difference_pp']) < 1e-12
    assert data['primary_contrasts'] == pixels['primary_contrasts']
    assert technical['every_selected_model_frozen_before_gate']
    assert technical['all100_raw_arrays_pass'] and sum(f['native_GT_mismatch_pixels'] for f in technical['frames']) == 26447
    assert data['protocol']['FINAL_generation_started_utc'] is None
    assert data['protocol']['FINAL_generation_gate_opened_utc'] == technical['generation_gate_opened_utc']
    assert recount['all8_streams_127_decisions_63_captures_verified'] and recount['all_stream_and_pairwise_counts_recomputed']
    pairs = {(r['seed'], r['training_domain']): r['changed_argmax_actions'] for r in data['replay']['pairwise_results'] if r['comparison'] == 'same_model_two_render_inputs'}
    assert pairs == {(50, 'raster'): 18, (50, 'pt'): 27, (51, 'raster'): 9, (51, 'pt'): 30}
    assert len(data['replay']['results']) == 8 and len(data['replay']['pairwise_results']) == 8
    assert not data['replay']['is_new_flight'] and data['replay']['not_used_for_recipe_checkpoint_seed_selection']
    assert len(data['examples']) == 1 and data['examples'][0]['view_id'] == 85
    assert data['examples'][0]['ranking_scores'] is None and len(data['examples'][0]['predictions']) == 8
    assert data['original_flight']['changed_argmax_actions'] == 0
    assert data['original_flight']['capture_count'] == 63 and data['original_flight']['decisions'] == 127
    assert not data['scope']['navigation_superiority_claim'] and not data['scope']['physical_camera_generalization_claim']
    assert data['cost']['settled_spend_USD'] is None and data['timing']['qualification_wall_s'] is None
    now = datetime.now(timezone.utc).isoformat()
    review_path = HERE / 'report/ROOT-SCIENTIFIC-REVIEW-014.json'
    acceptance_path = HERE / 'report/ROOT-ACCEPTANCE-014.json'
    assert not review_path.exists() and not acceptance_path.exists()
    review = {
        'schema': 'root-scientific-candidate-review014-v1', 'reviewed_utc': now,
        'reviewer': '/root', 'candidate': ref(candidate), 'review_implementation': ref(Path(__file__)),
        'unique_actual_references_rehashed': len(unique),
        'independent_audits': [ref(HERE / name) for name in pins],
        'Root_actual_visual_review': ref(HERE / 'ROOT-FINAL20-VISUAL-REVIEW-014.json'),
        'fixed85_sheet_actually_viewed': ref(HERE / 'fixed-example014/FIXED85-REVIEW-SHEET.png'),
        'reviewed': ['All four actual model weights, saved initialization/order/architecture and own-DEV selections match the independent training audit.', 'All six planned arm statuses are disclosed; seed52 was unstarted under the prospective clock rule.', 'Every scalar, class count/IoU/false positive and confusion matrix in all eight 20-view cells matches the independent pixel audit; core means and primary contrasts independently recomputed.', 'All20 actual paired panels and the complete fixed85 RGB/reference/all8-prediction/correct-missed sheet were viewed. Dark views, 26447 native GT differences, failed recognition and absent-class nulls retained.', 'Actual model freezes precede the permit enforced by exact executed producer guards. Unlogged generation/fit/selection/per-cell/qualification timing stays null.', 'All eight original63-camera replay streams and eight paired comparisons retained; all four same-model counts18/27/9/30 distinguish unflown sensitivity from historical105-input/0-action evidence.'],
        'limitations': ['Mean PT-target core IoU is approximately33.19% versus16.47%; the positive16.72pp contrast does not imply reliable inspection. Bus IoU remains below7.5% and antenna/sensor IoU zero on both PT/PT seeds.', 'Synthetic shared materials/lighting, revised RGB stability, prior failed HDR diagnostics, historical direction overlap and common train/test geometric shift limit generalization.', 'No new-model physical flight, navigation benefit, camera generalization, radiometric truth, browser playback or settled cost is accepted.'],
        'decision': 'ACCEPT_COMPLETE_MATCHED_STUDY_INPUTS_FOR_REPORT_EXPORT',
        'no_new_inference_pixel_scoring_remote_job_or_broad_goal_completion': True
    }
    review_path.write_text(json.dumps(review, indent=2) + '\n', encoding='utf-8')
    acceptance = {key: True for key in contracts.ACCEPTANCE_SCHEMA['required'] if key not in ['schema', 'normalized_input_sha256', 'accepted_utc', 'independent_scientific_review', 'active_protocol_sha256', 'active_qualification_contract_sha256', 'source_review_receipt']}
    acceptance.update(schema='root-accepted-full-study-report-inputs-v1', normalized_input_sha256=expected,
                      accepted_utc=now, independent_scientific_review='accepted',
                      active_protocol_sha256=data['protocol']['source']['sha256'],
                      active_qualification_contract_sha256=data['qualification']['active_contract']['sha256'],
                      source_review_receipt=ref(review_path))
    contracts.validate(data, acceptance, candidate)
    acceptance_path.write_text(json.dumps(acceptance, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'review': ref(review_path), 'acceptance': ref(acceptance_path), 'candidate_sha256': expected, 'primary_mean_difference_pp': data['primary_mean_difference_pp']}))


if __name__ == '__main__':
    main()
