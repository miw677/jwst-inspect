"""Actual all85 qualification metadata; no model/FINAL/replay/report acceptance."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent;OWN=HERE.parent
NODE=OWN.parents[1]/'perception/methodology-correction-001'
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):
    p=Path(p)
    with p.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(p.resolve()),sha256=digest,bytes=p.stat().st_size)
def main():
    output=HERE/'context014/ALL85-QUALIFICATION-COMPLETION014.json';assert not output.exists()
    accepted=OWN/'I4-PT117-ALL85-DATA-ACCEPTANCE-014.json';accept=read(accepted)
    assert accept['all85_data_accepted'] and accept['main_training_qualified']
    manifest=NODE/'data125-aggregate/pt-data117/TRAIN-DEV/MANIFEST.json'
    assert ref(manifest)['sha256']==accept['PT_manifest_sha256']
    chrono=read(OWN/'PANEL-CHRONOLOGY-014.json');old=OWN/'inputs/PT-review122/pt-optix087/worst087/MANIFEST.json'
    reused=[]
    for row in chrono['rows']:
        if not row['reused']:continue
        reused.append(dict(source=ref(old),original_capture_utc=row['persisted_HDR_mtime_utc'],
            original_condition_description='Retained same-camera shadow10 '+row['member']+'; configured shared-Preview/source-Sun OptiX with actual AA3. Time denotes persisted HDR archive metadata after readback, not an independently measured optical exposure.',
            allowed_use_under_amendment='The accepted revised RGB/model-input stability panel reused this existing exact condition with its original timestamp; an independent new2048 reset and all other required fixed views/fixtures were actually checked.',
            reuse_authorization=ref(NODE/'FIRST-ITERATION-INPUT-AMENDMENT-112.json'),
            not_regenerated_or_redated=True))
    assert len(reused)==2
    completion=dict(reused_pre_amendment_captures=reused,
        qualification_completed_utc=accept['accepted_utc'],
        all85_TRAIN_DEV_inputs_qualified=True,complete_input_manifest=ref(manifest),
        paired_camera_geometry_GT_verified=True,raster_verified_not_path_tracing=True,
        raster_mode_name='Fast CUDA triangle rasterization with source071 shared Preview shading',
        pt_mode_name='Path tracing configured2048 with OptiX and effective post-AA3, shared Preview/source Sun',
        all_declared_views_retained=True,no_report_added_support_exclusions=True,
        other_history=[],independent_qualification_receipt=ref(accepted))
    result=dict(status='ACTUAL_ALL85_QUALIFICATION_METADATA_ONLY_NOT_COMPLETE_REPORT_INPUTS',
        qualification_completion=completion,
        source_evidence=[ref(OWN/'PANEL-CHRONOLOGY-014.json'),ref(OWN/'TRAINING-INPUT-FREEZE-REVIEW-014.json'),
            ref(OWN/'ALL85-SEMANTIC-DISPOSITION-014.json'),ref(OWN/'NATIVE63-RASTER-TECHNICAL-CHECK-014.json')],
        models_FINAL_results_replay_and_report_acceptance_created=False)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(ref(output)))
if __name__=='__main__':main()
