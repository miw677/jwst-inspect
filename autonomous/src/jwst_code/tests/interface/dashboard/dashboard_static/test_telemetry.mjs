import assert from 'node:assert/strict';
import {Series,envelope,chartSeries,simTime,scoreRange,nearestPoint,flightSteps,coverageStatus,
  regionVisits,selectedRegionVisit,regionHistorySeries,regionNames} from '../../../../interface/dashboard/dashboard_static/telemetry.js';

const sample=(step,episode=1)=>({episode_id:episode,step,dt_s:.1,reward:step===2345?900:step===3400?-500:-1,
  episode_return:step*.5,standoff_error_m:Math.sin(step/5),speed_mps:.4,coverage_fraction:(step%100)/100,
  camera_pointing_error_deg:Math.cos(step/25)+2,cycle_id:1+Math.floor(step/100)});
const segment={...sample(1),inspection_mode:'segment_total_nbv',selected_sample_coverage:.96,whole_sample_coverage:.4};
assert.equal(coverageStatus(segment).value,.96);
assert.equal(coverageStatus(segment).cycle,null);
assert.equal(chartSeries([segment],'coverage')[0].y,96);
assert.equal(chartSeries([segment],'coverage','whole',{view:'total'})[0].y,1,
  'The total view always uses original direction coverage, including during a regional task');
const visit=(step,id,region,coverage,status='inspecting')=>({...sample(step),
  inspection_mode:'segment_total_nbv',inspection_task_semantics:'fresh_region_visit_v1',
  active_region:region,region_visit_id:id,region_visit_start_step:id==='one'?10:40,
  region_visit_coverage:coverage,region_visit_status:status,mirror_sample_coverage:1,selected_sample_coverage:1});
const visitRows=[visit(12,'one','mirror',.2),visit(30,'one','mirror',.96,'completed'),
  {...sample(35),inspection_mode:'total_nbv'},visit(40,'two','mirror',0,'travelling'),visit(45,'two','mirror',.1)];
assert.deepEqual(regionVisits(visitRows).map(item=>item.id),['one','two']);
assert.equal(selectedRegionVisit(visitRows).id,'two');
assert.equal(selectedRegionVisit(visitRows,'one').last.region_visit_status,'completed');
const stoppedRows=[{...visitRows.at(-1),inspection_task_id:2}];
const stoppedHistory={tasks:[{episode_id:1,inspection_task_id:2,visits:[{region_visit_id:'two',status:'stopped'}]}]};
assert.equal(selectedRegionVisit(stoppedRows,'latest',stoppedHistory).last.region_visit_status,'stopped');
assert.equal(stoppedRows[0].region_visit_status,'inspecting','Final display status never rewrites telemetry');
assert.equal(selectedRegionVisit([{...stoppedRows[0],episode_id:2}],'latest',stoppedHistory).last.region_visit_status,'inspecting',
  'Visit IDs from another episode must not alter this chart');
assert.equal(coverageStatus(visitRows[0]).value,.2,'A historically complete component uses this visit progress');
assert.deepEqual(chartSeries(visitRows,'coverage','whole',{view:'region'}).map(point=>point.y),[0,10]);
const oldVisit=chartSeries(visitRows,'coverage','whole',{view:'region',visitId:'one'});
assert.deepEqual(oldVisit.map(point=>point.y),[0,20,96]);
assert.equal(oldVisit[0].step,10,'A recorded start step supplies the initial zero without importing past observations');
assert.equal(oldVisit[0].visitStart,true);
assert.ok(oldVisit.every(point=>point.cycle==='one'));
assert.equal(chartSeries(visitRows,'coverage','whole',{view:'total'}).length,5);
assert.equal(chartSeries([sample(1)],'coverage','whole',{view:'region'}).length,0);
assert.equal(chartSeries([segment],'coverage','whole',{view:'region'})[0].y,96,
  'Archived Segment results remain historical coverage, not a fresh visit');
const historyRows=[{...sample(1),inspection_mode:'total_nbv',mirror_sample_coverage:0,bus_sample_coverage:null},
  {...sample(2),inspection_mode:'segment_total_nbv',mirror_sample_coverage:.8,bus_sample_coverage:.2},
  {...sample(3),inspection_mode:'total_nbv',mirror_sample_coverage:null,bus_sample_coverage:.3},
  {...sample(4),inspection_mode:'total_nbv',mirror_sample_coverage:1,bus_sample_coverage:.3}];
const historical=regionHistorySeries(historyRows);
assert.equal(historical.length,8);
assert.deepEqual(historical.map(set=>set.id),regionNames);
assert.deepEqual(historical[0].data.map(point=>point.y),[0,80,100]);
assert.deepEqual(historical[0].data.map(point=>point.breakBefore),[false,false,true]);
assert.equal(historical[0].value,1);
assert.equal(historical[3].data[0].y,20,'Unavailable measurements are not converted to zero');
assert.equal(historical[1].data.length,0,'Missing old-schema family stays unavailable');
assert.equal(historical[1].value,undefined);
assert.ok(historical[0].data.every(point=>point.cycle===1),'Cycle or inspection mode changes do not reset family history');
assert.equal(regionHistorySeries([{...sample(1),mirror_sample_coverage:'0.8'}])[0].data.length,0);
const optionalHistory=regionHistorySeries([
  {...sample(1),region_history_enabled:false,mirror_sample_coverage:.8},
  {...sample(2),region_history_enabled:true,mirror_sample_coverage:.1},
  {...sample(3),region_history_enabled:false,mirror_sample_coverage:.1},
  {...sample(4),region_history_enabled:true,mirror_sample_coverage:.3}])[0];
assert.deepEqual(optionalHistory.data.map(point=>point.y),[10,30],
  'Disabled periods never import measurements, even if a source keeps the last coverage value');
assert.ok(optionalHistory.data.every(point=>point.breakBefore));
assert.equal(regionHistorySeries([{...sample(5),region_history_enabled:false,mirror_sample_coverage:.3}])[0].value,null);
const longVisits=Array.from({length:10000},(_,i)=>visit(i+1,i<5000?'one':'two','mirror',.5));
longVisits[4320]={...longVisits[4320],region_visit_completed_event:true};
const retained=envelope(longVisits,'region_visit_coverage',100);
assert.ok(retained.some(row=>row.step===4321));
assert.ok(retained.some(row=>row.step===5000));
assert.ok(retained.some(row=>row.step===5001));
const visitSeries=new Series();visitSeries.ingest({rows:longVisits,cursor:10000,more:false});
assert.ok(visitSeries.rows.some(row=>row.region_visit_completed_event));
assert.ok(visitSeries.rows.some(row=>row.step===5001));
const manyHistory=Array.from({length:10000},(_,index)=>({...sample(index+1),sensor_sample_coverage:index<5843?.2:.9}));
manyHistory[3000].sensor_sample_coverage=null;
const historySeries=new Series();historySeries.ingest({rows:manyHistory,cursor:10000,more:false});
assert.ok(historySeries.rows.some(row=>row.step===3001&&row.sensor_sample_coverage===null));
assert.ok(historySeries.rows.some(row=>row.step===3002));
assert.equal(regionHistorySeries(historySeries.rows).find(set=>set.id==='sensor').value,.9);
const series=new Series();
for(let i=0;i<50;i++)series.ingest({rows:Array.from({length:2000},(_,j)=>sample(i*2000+j+1)),cursor:(i+1)*2000,more:false},'1');
assert.ok(series.rows.length<=8000,'Display memory stays bounded');
assert.equal(series.rows.at(-1).step,100000);
assert.equal(series.rows.at(-1).episode_return,50000,'Use stored return, never sum decimated rewards');
assert.ok(series.rows.some(r=>r.reward===900));assert.ok(series.rows.some(r=>r.reward===-500));
const rewards=chartSeries(series.rows,'reward');
assert.equal(rewards.find(point=>point.step===2345).y,900,'Plot values remain exact, including clipped peaks');
assert.equal(simTime(sample(500)),50);
const coverage=chartSeries(series.rows,'coverage');assert.ok(coverage.every(p=>p.y>=0&&p.y<=100));
assert.ok(coverage.some((p,i)=>i&&p.cycle!==coverage[i-1].cycle));
const small=[sample(1),sample(2)];assert.equal(envelope(small,'reward'),small);
// Each row keeps its episode's running translation effort, summed before thinning (finite steps only).
const effort=new Series();
effort.ingest({rows:[1,2,NaN,3].map((value,i)=>({step:i+1,dt_s:.1,episode_id:1,translation_effort_ns:value})),cursor:4,more:false});
assert.deepEqual(effort.rows.map(row=>row.cumulative_translation_effort_ns),[1,3,3,6]);
effort.ingest({rows:[{step:1,dt_s:.1,episode_id:2,translation_effort_ns:5}],cursor:5,more:false});
assert.deepEqual(effort.rows.map(row=>row.cumulative_translation_effort_ns),[5],'a new episode starts from zero');
const thinned=new Series();
thinned.ingest({rows:Array.from({length:9000},(_,i)=>({step:i+1,dt_s:.1,episode_id:1,translation_effort_ns:1})),cursor:9000,more:false});
assert.ok(thinned.rows.length<9000&&thinned.rows.at(-1).cumulative_translation_effort_ns===9000,
  'thinning keeps exact running totals');
for(const target of ['mirror','sunshield']) {
  const rows=[sample(99),sample(100)].map((r,i)=>({...r,inspection_target:target,
    mirror_coverage_fraction:.2+i*.1,sunshield_coverage_fraction:.5+i*.1}));
  const points=chartSeries(rows,'coverage');
  assert.equal(points.length,2);
  assert.equal(points[0].y,target==='mirror'?20:50);
  assert.equal(points[0].cycle,points[1].cycle,'Regional coverage does not reset at a whole-direction cycle');
  assert.equal(chartSeries([{...rows[0],[target+'_coverage_fraction']:null}],'coverage').length,0);
  const old={...rows[0]};delete old.inspection_target;
  assert.equal(chartSeries([old],'coverage',target)[0].y,target==='mirror'?20:50);
  assert.equal(chartSeries([{step:10,dt_s:.1,coverage_fraction:.9}],'coverage',target).length,0,
    'A regional history without regional measurements must not show whole coverage');
  assert.equal(coverageStatus(rows[0]).value,rows[0][target+'_coverage_fraction']);
  assert.equal(coverageStatus(rows[0]).cycle,null);
  assert.equal(coverageStatus({coverage_fraction:.9},target).value,undefined);
}
assert.deepEqual(flightSteps({step:1500,manual_steps:800,automatic_steps:700},1000),
  {total:1500,manual:800,automatic:700,progress:70});
assert.deepEqual(flightSteps({step:1500,manual_steps:800},1000),
  {total:1500,manual:800,automatic:700,progress:70});
assert.deepEqual(flightSteps({step:1500},1000),{total:1500,manual:null,automatic:null,progress:null});
assert.equal(coverageStatus({...sample(100),completed_cycles:2}).cycle,2);
series.ingest({rows:[sample(1,2)],cursor:100001,more:false},'1');assert.equal(series.episode,1);
series.ingest({rows:[sample(1,2)],cursor:100001,more:false},'live');assert.equal(series.episode,2);assert.equal(series.rows.length,1);

const values=Object.freeze([900,-500,-10,0,10]);
const detail=scoreRange(values),full=scoreRange(values,'full');
assert.deepEqual(detail,{low:-20,high:20,detail:true});
assert.deepEqual(full,{low:-500,high:900,detail:false});
for(const samples of [[],[NaN,Infinity],[-10],[0],[10],[1000,1000,0]]) {
  assert.deepEqual(scoreRange(samples),detail,'Detail bounds stay fixed from the first step and across episodes');
}
assert.deepEqual(scoreRange([],'full'),{low:0,high:1,detail:false});
assert.deepEqual(scoreRange([NaN,Infinity],'full'),{low:0,high:1,detail:false});
assert.deepEqual(values,[900,-500,-10,0,10],'Display bounds do not rewrite recorded scores');
const points=[{x:1,step:10,y:-1},{x:2,step:20,y:900},{x:3,step:30,y:0}];
assert.equal(nearestPoint(points,-10).step,10);
assert.equal(nearestPoint(points,2.1).y,900);
assert.equal(nearestPoint(points,100).step,30);
assert.equal(nearestPoint([],1),null);
console.log('Web telemetry checks passed: bounded history, true peaks/returns, fixed detail and full ranges and point lookup.');
