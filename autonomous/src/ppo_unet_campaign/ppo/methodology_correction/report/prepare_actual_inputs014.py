"""Prepare real report metadata from completed audits; never accept or export."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil
HERE=Path(__file__).resolve().parent;OWN=HERE.parent
NODE=OWN.parents[1]/'perception/methodology-correction-001'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(p):
    p=Path(p);return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def bound(r):
    p=Path(r['path']);assert sha(p)==r['sha256'];return p
def save_once(path,value):
    data=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if path.exists():assert read(path)==value,'Existing sidecar differs; preserve and diagnose'
    else:path.write_text(data,encoding='utf-8')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['final-index','final-pixel-audit','final-technical-audit','fixed-example-supplement','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args();assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    freeze_path=NODE/'ALL-MODELS-FROZEN120.json';freeze=read(freeze_path)
    protocol_path=NODE/'PROTOCOL-FROZEN033.json';protocol=read(protocol_path)
    tree=NODE/'training132-retained/retained/matched-training120';portable=tree.parent/'portable126'
    train_path=OWN/'TRAINING120-AUDIT-014.json';train=read(train_path)
    attempt_path=OWN/'TRAINING120-ATTEMPTS-014.json';attempts=read(attempt_path)
    technical=read(a.final_technical_audit);pixels=read(a.final_pixel_audit);index=read(a.final_index)
    assert train['all_model_freeze_sha256']==pixels['all_model_freeze_sha256']==sha(freeze_path)
    assert pixels['all_expected_cells_recounted'] and pixels['all20_FINAL_views_retained']
    assert pixels['index_sha256']==sha(a.final_index) and attempts['all_started_failed_incomplete_attempts_reconciled']
    permit_path=NODE/'FINAL-PERMIT033.json';permit=read(permit_path)
    assert technical['every_selected_model_frozen_before_gate'] and technical['generation_gate_opened_utc']==permit['frozen_utc']
    assert technical['actual_generation_started_utc'] is None
    pm_path=bound(technical['PT_manifest']);rm_path=bound(technical['raster_manifest'])
    pm,rm=read(pm_path),read(rm_path)
    assert pm['completed'] and rm['completed'] and len(pm['frames'])==len(rm['frames'])==20
    score_path=bound(index['cells'][0]['score_receipt']);score=read(score_path)
    final_data_path=bound(index['source_data_index']);data=read(final_data_path)
    assert score['all20FINAL_included'] and score['source_sha256']==sha(NODE/'score_final127.remote.py')
    examples=read(a.fixed_example_supplement)['examples'];assert examples[0]['view_id']==85
    source_names=dict(training_audit=train_path,final_pixel_audit=a.final_pixel_audit,
        replay_output=OWN/'NATIVE63-QUALIFIED-REPLAY-014.json',panel_context=HERE/'context014/PANEL-HISTORY-CONTEXT.json',
        original_flight_context=HERE/'context014/ORIGINAL-FLIGHT-CONTEXT.json',all_models_freeze=freeze_path,
        final_index=a.final_index,replay_contract=OWN/'replay014-enriched/QUALIFIED-PAIRED-REPLAY-INPUTS.json',
        replay_implementation=OWN/'replay_observations.py')
    sources={k:ref(v) for k,v in source_names.items()}
    chrono=[ref(permit_path),ref(freeze_path),ref(a.final_technical_audit),ref(pm_path),ref(rm_path)]
    for guard in technical['executed_FINAL_producer_guards']:chrono.extend([guard['source'],guard['launch_receipt']])
    for role in ['pt','raster']:
        for kind in ['compact','raw']:
            folder=NODE/f'final133-{role}-{kind}'
            assert read(folder/'COMPLETE.json')['local_and_owned_custody_verified']
            chrono.extend(ref(folder/name) for name in ['COMPLETE.json','LOCAL-VERIFIED.json','OWNED-CUSTODY.json'])
    prefix=NODE/'TRAINING-TIME-PREFIX-AMENDMENT-120.json';scope_path=NODE/'SPLIT-PROTOCOL-SCOPE-AMENDMENT-056.json'
    scope=read(scope_path)
    normalized_protocol=dict(source=ref(protocol_path),frozen_utc=protocol['frozen_utc'],
        seed_amendment=dict(source=ref(prefix),accepted_utc='2026-10-19T16:15:00Z',effective_utc=protocol['frozen_utc'],
            reason='Prospective fixed50/51/52 complete-pair clock prefix authored16:12UTC; review015 records acceptance16:15UTC to minute precision. Effective binding is the actual frozen protocol before fitting. No score-based seed ranking.',
            selection_uses_model_scores=False,declared_before_affected_generation_fits_and_FINAL=True),
        all_attempted_seeds=attempts['all_planned_seed_ids'],attempts=attempts['attempts'],
        primary_contrast='PT_target_PT_trained_minus_raster_trained_core_IoU',split_manifest=ref(NODE/'SPLIT.json'),
        TRAIN_views_per_domain=65,DEV_views_per_domain=20,FINAL_view_ids=list(range(85,105)),
        scope_amendment=dict(source=ref(scope_path),accepted_utc='2026-10-19T12:17:00Z',effective_utc=scope['frozen_utc'],
            reason='Review005 at20:17Singapore (minute precision) accepts the explicit historical-direction/claim scope while preserving all20 poses and fresh random-init model holdout.',
            selection_uses_model_scores=False,declared_before_affected_generation_fits_and_FINAL=True),
        FINAL_generation_started_utc=None,FINAL_generation_start_availability='not_recorded',
        FINAL_generation_gate_opened_utc=permit['frozen_utc'],FINAL_generation_chronology_evidence=chrono,
        FINAL_generation_chronology_definition='No actual generation-start timestamp was recorded. The stated gate time is the separately recorded permit opening. Every model freeze precedes it; exact executed source guards require that permit and all-model freeze before FINAL output creation. Launch/source/complete manifest and custody bindings establish ordering without inferring a start from wall durations or file times.',
        confirmatory_results_frozen_utc=score['utc'],model_freeze_deadline_utc='2026-10-19T20:00:00Z',
        science_freeze_deadline_utc='2026-10-19T22:00:00Z',target_delivery_utc='2026-10-20T00:00:00Z',hard_delivery_deadline_utc='2026-10-20T02:00:00Z')
    model_supplements=[]
    for m in freeze['models']:
        name=f"seed{m['seed']}-{m['domain']}";fit=tree/name/'MODEL-FREEZE.json'
        manifest=portable/name/'manifest.json';weights=portable/name/'weights.pt'
        assert sha(weights)==m['weights_sha256']
        model_supplements.append(dict(seed=m['seed'],training_domain=m['domain'].lower(),model_key=name,
            config=ref(manifest),weights=ref(weights),fit_receipt=ref(fit),fit_started_utc=None,selection_wall_s=None,
            timing_availability='selection_and_start_not_recorded',timing_source=ref(fit),
            chronology_evidence=[ref(OWN/'TRAINING-INPUT-FREEZE-REVIEW-014.json'),ref(NODE/'fit-start124/COMPLETE.json'),ref(fit),ref(freeze_path),ref(permit_path),ref(train_path)],
            chronology_definition='Source120 did not log an individual fit start or isolated selection wall. Actual data/protocol acceptance and single launch precede actual selected freezes. All30 own-domain DEV candidates and selected masks were independently audited; every selected model froze before the FINAL permit. No timestamp is derived from completion minus elapsed duration. The1950 updates are the full candidate budget; chosen checkpoint ages are selected_epoch*65.'))
    cell_supplements=[dict(seed=c['seed'],training_domain=c['training_domain'],evaluation_domain=c['evaluation_domain'],
        scoring_started_utc=None,scoring_wall_s=None,timing_availability='per_cell_not_recorded',timing_source=ref(score_path),
        chronology_evidence=[ref(permit_path),ref(a.final_technical_audit),ref(final_data_path),ref(score_path),ref(a.final_pixel_audit)],
        chronology_definition='Source127 recorded only total scoring wall and results completion, not individual cell starts/walls. Frozen weights and the completed20-view source index are checked before scores; every saved mask and integer confusion was independently recounted. Total time is not apportioned across cells.') for c in pixels['cells']]
    main_timing=read(OWN/'MAIN85-RENDER-TIMING-014.json')
    timing_receipt=HERE/'context014/STUDY-TIMING-RECEIPT-014.json'
    timing_values=dict(input_generation_stage_sum_s=main_timing['PT_whole_frame']['sum_wall_s']+main_timing['raster_whole_frame']['sum_wall_s'],
        FINAL_generation_stage_sum_s=sum(f['wall_seconds'] for f in pm['frames'])+sum(f['wall_seconds'] for f in rm['frames']),
        all_fit_wall_sum_s=sum(m['fit_wall_seconds'] for m in train['models']),
        all_epoch_training_wall_sum_s=sum(m['epoch_training_wall_seconds'] for m in train['models']),
        scoring_total_wall_s=score['wall_seconds'],qualification_total_wall_s=None,FINAL_generation_started_utc=None,
        sources=[ref(OWN/'MAIN85-RENDER-TIMING-014.json'),ref(pm_path),ref(rm_path),ref(train_path),ref(score_path),ref(NODE/'fit-start124/QA119-RESULTS.json')],
        definition='Sums of source-specific recorded stage timers are not end-to-end campaign elapsed time. Separate workers/stages can overlap. No qualification total, individual fit start, isolated selection, per-cell scoring wall or FINAL generation start is inferred.')
    save_once(timing_receipt,timing_values)
    records=[]
    for domain,key,kind,scope_text in [('pt','PT_whole_frame','whole_frame_wall',main_timing['PT_scope']),('raster','raster_whole_frame','whole_frame_wall',main_timing['raster_whole_frame_scope']),('raster','raster_GPU_stage','GPU_stage_timer',main_timing['raster_GPU_scope'])]:
        records.append(dict(domain=domain,frames=85,wall_s=main_timing[key]['sum_wall_s'],measurement_kind=kind,scope=scope_text,
            hardware='RTX5090; source-specific worker/concurrency and timer boundaries, not a matched speedup experiment',receipt=ref(OWN/'MAIN85-RENDER-TIMING-014.json')))
    timing=dict(input_generation_wall_s=timing_values['input_generation_stage_sum_s'],qualification_wall_s=None,
        qualification_timing_availability='not_recorded',qualification_timing_source=ref(NODE/'fit-start124/QA119-RESULTS.json'),
        qualification_timing_scope='Distributed numerical/raw/camera/semantic checks and manual image review were not instrumented as one total wall time. Acceptance-helper tool wall, selected check sums and calendar spans are not substituted.',
        FINAL_generation_wall_s=timing_values['FINAL_generation_stage_sum_s'],total_fit_wall_s=timing_values['all_fit_wall_sum_s'],
        total_scoring_wall_s=score['wall_seconds'],wall_time_definition=timing_values['definition'],
        hardware_and_concurrency='Training/portable inference used one replacement RTX5090, PyTorch2.7.1+cu128/CUDA12.8, FP32 with AMP/TF32 off. Main PT and raster capture roles had separate and partly overlapping histories. Final raster capture and native prediction stages shared the training role sequentially. Raw/custody/manual-review costs are excluded from per-frame timers; no renderer speedup ratio is claimed.',
        timing_receipt=ref(timing_receipt),renderer_records=records)
    cost_path=HERE/'context014/COST-LEDGER-SNAPSHOT-014.json';cost_proof=HERE/'context014/COST-SNAPSHOT-PROVENANCE-014.json'
    if not cost_path.exists():
        original=NODE/'COST-LEDGER.json';shutil.copyfile(original,cost_path)
        save_once(cost_proof,dict(observed_utc=datetime.now(timezone.utc).isoformat(),original_path=str(original.resolve()),original_sha256=sha(cost_path),immutable_copy=ref(cost_path),settled_bill_not_known=True))
    ledger=read(cost_path);assert ledger['total_additional_committed_USD']<=ledger['correction_ceiling_USD']
    cost=dict(status='reconciliation_pending',commitment_bound_USD=ledger['total_additional_committed_USD'],settled_spend_USD=None,
        storage_transfer_pending=True,definition='Conservative additional correction commitment bound observed in the immutable ledger snapshot; not settled provider expenditure. Prior obligations, storage, transfer and billing lag remain distinct; no canonical-custodian deposition claim.',receipt=ref(cost_path))
    scope_meta=dict(FINAL_geometric_shift='FINAL44.05-59.91m geometry-center aim versus TRAIN/DEV18.54-18.85m component aim. Both rendering arms share that shift; this is renderer-training transfer under a common geometric shift, not an isolated population renderer effect.',
        historical_direction_overlap='15of20 FINAL groups are within5degrees of historical Group2 axes among19,973 available records; all pass3m recorded-camera separation. Coordinate/body-pose and missing-record limits persist. Globally unseen directions and independence from all historical project evidence are not claimed.',
        fresh_fit_holdout_definition=scope['test_scope'],material_and_label_limitations='Shared Preview materials/source Sun and revised RGB/model-input stability only; native MDL radiometry, raw convergence and real-camera transfer are unestablished. Native PT labels are authored geometry references, not visibility/readability certificates. All dark views, native raster/PT label differences, tiny supports, nulls and poorly recognized classes remain retained.',
        result_interpretation='This controlled study compares fresh recognition models with equal30-epoch candidate budgets and own-domain DEV checkpoint selection. Two complete paired seeds provide descriptive per-seed variation, not a confidence interval or physical-camera validation. The separate fixed-state replay shows sensitivity of unflown action proposals to render input; it does not establish better navigation.',
        physical_camera_generalization_claim=False,navigation_superiority_claim=False,smaller_gap_is_acceptance_gate=False)
    extra=[OWN/'I4-NATIVE63-INPUT-ACCEPTANCE-014.json',OWN/'NATIVE63-REPLAY-RECOUNT-014.json',NODE/'NATIVE63-RECOGNITION-215.json']
    provenance=[ref(p) for p in [train_path,attempt_path,OWN/'TRAINING-AUDITOR-INITIAL-STREAM-CORRECTION-014.json',OWN/'training132-independent014/RECOVERED-BY-EXACT-INITIAL-STREAM.json',a.final_technical_audit,OWN/'FINAL20-PAIRED-IMAGE-REVIEW-014.json',OWN/'ROOT-FINAL20-VISUAL-REVIEW-014.json',a.fixed_example_supplement,OWN/'FIXED85-IMAGE-REVIEW-014.json',OWN/'LEARNING-CURVES-DATA-AUDIT-014.json',OWN/'LEARNING-CURVES-REVIEW-014.json',NODE/'REPRODUCTION-GUIDE-212.md',cost_proof,HERE/'prepare_actual_inputs014.py']]
    curves=NODE/'training-curves193-retained/retained'
    provenance.extend(ref(curves/f'seed{s}-learning-curves.{ext}') for s in freeze['selected_seed_prefix'] for ext in ['png','pdf'])
    provenance.extend([ref(curves/'all-epoch-metrics.csv'),ref(NODE/'MODEL-TRAINING-BUDGET-AND-SELECTION-209.json')])
    meta=dict(protocol=normalized_protocol,qualification_completion=read(HERE/'context014/ALL85-QUALIFICATION-COMPLETION014.json')['qualification_completion'],
        model_supplements=model_supplements,cell_supplements=cell_supplements,examples=examples,timing=timing,cost=cost,scope=scope_meta,
        provenance=provenance,reproduction_entry_point='models/TESTED-RUNTIME.md for tested frozen-model inference; exact source/dataset/audit bindings are in the technical appendix and separately published source capsule.',
        replay_description='All4 frozen recognition models and both render streams use the same63 original flight cameras, saved physical states, image/depth quality, unchanged actor and thresholds. All127 decisions are retained. Same-model/two-render comparisons isolate render-input sensitivity; versus-recorded comparisons may change model and images. Alternative proposals are unflown. Owner-computed native recognition215 is descriptive extra evidence, not root-recounted primary FINAL results.',
        replay_extra_evidence=[ref(p) for p in extra],replay_not_used_for_selection=True,replay_nonselection_source=ref(protocol_path))
    result=dict(schema='root-report-normalizer014-supplement-v1',contracts_sha256=sha(HERE/'full-study012/contracts.py'),sources=sources,metadata=meta)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(supplement=ref(a.output),candidate_or_acceptance_created=False)))
if __name__=='__main__':main()
