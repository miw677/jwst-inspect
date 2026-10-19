"""Independently recount actual fixed-trace replay rows; no actor/inference."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(p):
    p=Path(p);return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['replay','contract','original-flight-context','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    r=read(a.replay);c=read(a.contract);flight=read(a.original_flight_context)['original_flight']
    assert r['mode']=='qualified_paired_predictions' and r['unflown_alternative_proposals']
    assert r['semantic_GT_consumed'] is False and r['original_RGB_depth_quality_fixed'] is True
    assert r['contract_sha256']==sha(a.contract) and r['policy_checkpoint_sha256']==flight['actor_checkpoint_sha256']
    assert r['captures']==63 and r['decisions']==127 and len(r['capture_rows'])==63 and len(r['decision_rows'])==127
    assert [x['capture_index'] for x in r['capture_rows']]==list(range(63))
    sources={Path(k):v for k,v in r['source_files'].items()}
    for path,digest in sources.items():assert sha(path)==digest
    path=next(p for p in sources if p.name=='decisions.json');original=read(path)
    assert len(original)==127
    streams={s['id']:s for s in c['streams']};models={m['id']:m for m in c['models']}
    assert len(streams)==8 and len(models)==4 and set(streams)==set(r['summary'])
    assert {(models[s['model_id']]['seed'],models[s['model_id']]['training_domain'],s['render_domain']) for s in streams.values()}=={(seed,train,target) for seed in [50,51] for train in ['raster','pt'] for target in ['raster','pt']}
    recounted=[]
    for name,stream in streams.items():
        obs=[];prob=[];actions=0
        for i,(row,o) in enumerate(zip(r['decision_rows'],original)):
            assert row['decision']==i and row['recorded_action_index']==o['executed_action_index'] and set(row['streams'])==set(streams)
            actual=row['streams'][name]
            obs.append(float(np.max(np.abs(np.asarray(actual['observation'])-np.asarray(o['raw_observation'])))))
            prob.append(float(np.max(np.abs(np.asarray(actual['probabilities'])-np.asarray(o['probabilities'])))))
            actions+=actual['proposed_action_index']!=row['recorded_action_index']
        got=dict(proposals_different_from_recorded_action=actions,numeric_inputs_different_from_recorded_at_original_1e_7_tolerance=sum(x>1e-7 for x in obs),max_absolute_observation_difference_from_recorded=max(obs),max_absolute_probability_difference_from_recorded=max(prob))
        for key,value in got.items():assert value==r['summary'][name][key]
        recounted.append(dict(stream=name,**got))
    for pair in r['pairwise_fixed_trace_comparisons']:
        delta=[float(np.max(np.abs(np.asarray(row['streams'][pair['left_stream']]['observation'])-np.asarray(row['streams'][pair['right_stream']]['observation'])))) for row in r['decision_rows']]
        assert pair['decisions']==127 and pair['changed_numeric_inputs_at_original_1e_7_tolerance']==sum(x>1e-7 for x in delta)
        assert pair['max_absolute_observation_difference']==max(delta)
        assert pair['changed_proposed_argmax_actions']==sum(row['streams'][pair['left_stream']]['proposed_action_index']!=row['streams'][pair['right_stream']]['proposed_action_index'] for row in r['decision_rows'])
    assert len(r['pairwise_fixed_trace_comparisons'])==8
    result=dict(utc=datetime.now(timezone.utc).isoformat(),replay=ref(a.replay),contract=ref(a.contract),
        executed_auditor_source=ref(Path(__file__)),all8_streams_127_decisions_63_captures_verified=True,
        all_stream_and_pairwise_counts_recomputed=True,original_actions_checkpoint_and_quality_fixed=True,
        stream_results=recounted,unflown_proposals=True,new_flight_or_causal_navigation_gain=False,
        no_actor_or_model_inference_by_auditor=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(ref(a.output)))
if __name__=='__main__':main()
