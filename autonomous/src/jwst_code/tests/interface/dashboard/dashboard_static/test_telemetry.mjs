import assert from 'node:assert/strict';
import {Series,envelope,chartSeries,simTime,scoreRange,nearestPoint,flightSteps,coverageStatus,cameraCoverageText} from '../../../../interface/dashboard/dashboard_static/telemetry.js';

const sample=(step,episode=1)=>({episode_id:episode,step,dt_s:.1,reward:step===2345?900:step===3400?-500:-1,
  episode_return:step*.5,standoff_error_m:Math.sin(step/5),speed_mps:.4,coverage_fraction:(step%100)/100,
  camera_pointing_error_deg:Math.cos(step/25)+2,cycle_id:1+Math.floor(step/100)});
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

// Camera-aware coverage in the coverage card: all three shares, unknown where no reach file matched, nothing without a survey.
assert.equal(cameraCoverageText({camera_coverage_fraction:.281,camera_reachable_coverage_fraction:.822,camera_coverage_ceiling_fraction:.342}),
  ' · Camera (labelled surface): 28.1% · of reachable: 82.2% · ceiling: 34.2%');
assert.equal(cameraCoverageText({camera_coverage_fraction:.281,camera_reachable_coverage_fraction:null,camera_coverage_ceiling_fraction:null}),
  ' · Camera (labelled surface): 28.1% · of reachable: unknown · ceiling: unknown');
assert.equal(cameraCoverageText({coverage_fraction:.9}),'');
assert.equal(cameraCoverageText(undefined),'');
