"""Seal full-data acceptance only from complete actual audits and explicit root review.

This tool does not perform visual judgment, choose labels, repair data, train or
open FINAL. A partial/panel/interface document cannot satisfy its review gate.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json

HERE=Path(__file__).resolve().parent
NODE=HERE.parents[1]/'perception/methodology-correction-001'
PRODUCER_SHA='96b5a77eda4bfe4280f54cc93df635978e2b635442b3c83872a2b06d567d13a3'
RASTER_MANIFEST_SHA='d8b717b310e072455a0e980f342c6847f9d8d2619edbd68901606343aadd700d'
SPLIT_SHA='8bdc13d05c6899167b1db81a0144a20652613955fcd87427453c5be0f187c707'

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['semantic-review','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--qa119',type=Path);p.add_argument('--qa119-sha256')
    p.add_argument('--semantic-review-sha256',required=True)
    a=p.parse_args();assert a.output.resolve().is_relative_to(HERE.resolve()) and not a.output.exists()
    assert a.semantic_review.resolve().is_relative_to(HERE.resolve())
    assert sha(a.semantic_review)==a.semantic_review_sha256
    assert (a.qa119 is None)==(a.qa119_sha256 is None)
    if a.qa119 is not None:assert sha(a.qa119)==a.qa119_sha256
    q=read(a.qa119) if a.qa119 is not None else None
    review=read(a.semantic_review)
    assert review['schema']=='root-all85-independent-semantic-disposition-v1'
    assert review['decision']=='ACCEPT_UNMODIFIED_NATIVE_PT_SHARED_REFERENCE_ALL85'
    assert review['capture_indices']==list(range(85))
    for field in ['all85_plain_paired_images_and_labels_reviewed','fixed_reference_views_closer_reviewed',
                  'all_GT_disagreements_retained','all_dark_views_retained','no_label_repair_or_exclusion',
                  'all250_fixed_CAD_labels_and_depths_reviewed','source_and_shared_reference_review_complete']:
        assert review[field] is True,field
    assert review['fixed_reference_view_ids']==[0,16,32,48,64,65,69,74,79,84]
    assert review['PT_producer_sha256']==PRODUCER_SHA
    panels=review['review_panels'];assert len(panels)>=9
    for r in panels:
        path=Path(r['path']);assert path.is_file() and sha(path)==r['sha256'] and path.stat().st_size==r['bytes']
    producer=NODE/'PT-DATA-PRODUCER-117.json';split=NODE/'SPLIT.json'
    pb=NODE/'data125-aggregate/pt-data117/TRAIN-DEV'
    rb=NODE/'raster071-compact-recovery079/retained/raster-data071/TRAIN-DEV'
    assert sha(producer)==PRODUCER_SHA and sha(split)==SPLIT_SHA and sha(rb/'MANIFEST.json')==RASTER_MANIFEST_SHA
    m=read(pb/'MANIFEST.json');assert m['completed'] and m['mode']=='TRAIN-DEV'
    assert m['producer_contract_sha256']==PRODUCER_SHA and m['split_sha256']==SPLIT_SHA
    contract=read(producer)
    assert m['source_sha256']==contract['rendering']['PT_source_sha256']
    assert m['scene_sha256']==contract['rendering']['scene_sha256']=='a44706f0ae58f3e7805562fa604cde6b3665d92e7a84e597fda8d84d7a7072a2'
    assert m['meters_per_unit']==1 and m['up_axis']=='Z' and m['physics_inactive']
    assert m['expected_effective_profile']==m['initial_effective_profile']==contract['effective_profile']
    assert [f['capture_index'] for f in m['frames']]==list(range(85))
    assert review['PT_manifest_sha256']==sha(pb/'MANIFEST.json')
    if q is not None:
        assert q['all85pairs_technical_checks_pass'] and q['corrected_scene_and_camera_units_verified']
        assert q['unrepaired_or_unmatched_exclusions']==0 and q['no_FINAL_or_model_reads']
        assert q['producer_sha256']==PRODUCER_SHA and q['split_sha256']==SPLIT_SHA
        assert q['PT_manifest_sha256']==sha(pb/'MANIFEST.json') and q['raster_manifest_sha256']==RASTER_MANIFEST_SHA
        assert [r['capture_index'] for r in q['rows']]==list(range(85))
    audit=HERE/'data125-independent014';done=read(audit/'ALL85-NUMERIC-COMPLETE.json')
    assert all(done[f] is True for f in ['all85_compact_complete','all170_raw_arrays_complete',
        'all85_full_fixed_RGB_encoding_checks_pass','all85_foreground_depth_finite_positive'])
    assert done['producer_sha256']==PRODUCER_SHA and not (audit/'FAILED.json').exists()
    compact=[];raw=[];rays=[];depths=[];counts={s:[0]*10 for s in ['TRAIN','DEV']}
    for f in m['frames']:
        i=f['capture_index'];cp=audit/f'compact/capture-{i:06d}.json';c=read(cp)
        assert c['frame_record_sha256']==hashlib.sha256(json.dumps(f,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert c['producer_sha256']==PRODUCER_SHA and c['camera']['original_tolerances_pass']
        assert c['all_effective_profiles_match'] and not c['technical_exclusion_applied']
        if q is not None:
            row=q['rows'][i]
            assert c['class_counts']==row['class_counts'] and c['ignore_pixels']==row['ignore_pixels']
            assert c['native_PT_raster_GT_mismatch_pixels']==row['native_GT_mismatch_pixels']
            for key,target in [('rgb.png','PT_RGB'),('GT/component_ids.png','shared_GT')]:
                r=f['files'][key];assert r['sha256']==row[target]['sha256']
        for key,r in f['files'].items():
            if key.endswith('.npy'):continue
            path=pb/r['path'];assert sha(path)==r['sha256'] and path.stat().st_size==r['bytes']
        for key in ['HdrColor.npy','distance_to_camera.npy']:
            rp=audit/f'raw/capture-{i:06d}-{key}.json';r=read(rp)
            assert r['capture_index']==i and r['producer_sha256']==PRODUCER_SHA
            assert r['raw_sha256']==f['files'][key]['sha256'] and r['raw_bytes']==f['files'][key]['bytes']
            if key=='HdrColor.npy':assert r['all_HDR_finite'] and r['fixed_full_RGB_encoding_mismatch_channels']==0
            else:
                assert r['all_foreground_depth_finite_positive'];depths.extend(r['CAD_ray_depth_checks'])
            raw.append(ref(rp))
        for k,v in enumerate(c['class_counts']):counts[c['split']][k]+=v
        rays.extend(c['CAD_rays']);compact.append(ref(cp))
    assert len(rays)==len(depths)==250 and all(r['match'] for r in rays)
    assert all(r['native_GT_ID']==r['expected_ID'] for r in depths)
    if q is not None:assert counts==q['GT_counts']
    for s in counts:assert all(counts[s][k]>0 for k in [1,3,4])
    mismatches=sum(read(Path(r['path']))['native_PT_raster_GT_mismatch_pixels'] for r in compact)
    assert mismatches==review['native_GT_mismatch_pixels_total']
    measured=[r['absolute_error_m'] for r in depths if r['absolute_error_m'] is not None]
    assert measured and max(measured)==review['max_fixed_CAD_depth_error_m']
    raster_compact=HERE/'RASTER85-COMPACT-CHECK-009.json';raster_raw=HERE/'RASTER85-RAW-AND-RAYS-CHECK-009.json'
    assert read(raster_compact)['all85_compact_hashes_wrapper_units_camera_membership_counts_pass']
    assert read(raster_raw)['raw_member_count']==255 and read(raster_raw)['CAD_ray_semantic_match_count']==250
    result=dict(schema='i4-matched85-independent-data-acceptance-v1',
        decision='ACCEPT_ALL85_MATCHED_TRAINDEV_DATA_FOR_FRESH_FIXED_PROTOCOL',
        accepted_utc=datetime.now(timezone.utc).isoformat(),all85_data_accepted=True,main_training_qualified=True,
        PT_producer_sha256=PRODUCER_SHA,PT_manifest_sha256=sha(pb/'MANIFEST.json'),
        raster_manifest_sha256=RASTER_MANIFEST_SHA,split_sha256=SPLIT_SHA,
        actual_QA119=ref(a.qa119) if q is not None else None,
        owner_QA119_exact_reconciliation_required_by_prepare_fit124=True,
        independent_semantic_disposition=ref(a.semantic_review),
        complete_numeric_receipt=ref(audit/'ALL85-NUMERIC-COMPLETE.json'),
        original_raster_receipts=[ref(raster_compact),ref(raster_raw)],
        original_ray_reference=ref(HERE/'TRAINDEV-RAY-REFERENCE-008.json'),
        shared_reference_predeclaration=ref(NODE/'ANALYSIS-PREDECLARATION-131.json'),
        compact_receipts=compact,raw_receipts=raw,GT_counts=counts,
        native_GT_mismatch_pixels_total=mismatches,all_mismatches_and_dark_views_retained=True,
        fixed_CAD_ray_matches=250,max_fixed_CAD_depth_error_m=max(measured),
        shared_reference='Unmodified native PT component labels; ignore255 only; raster GT retained and every discrepancy reported',
        scope='TRAIN/DEV data only. Fresh source/protocol freeze still required. No models or FINAL consumed; no physical realism/radiometric convergence claim.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),sha256=sha(a.output),all85_data_accepted=True)))
if __name__=='__main__':main()
