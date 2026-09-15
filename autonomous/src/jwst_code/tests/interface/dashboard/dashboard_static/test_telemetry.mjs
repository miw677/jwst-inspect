import assert from 'node:assert/strict';
import {Series,envelope,chartSeries,simTime} from '../../../../interface/dashboard/dashboard_static/telemetry.js';

const sample=(step,episode=1)=>({episode_id:episode,step,dt_s:.1,reward:step===2345?900:step===3400?-500:-1,
  episode_return:step*.5,standoff_error_m:Math.sin(step/5),speed_mps:.4,coverage_fraction:(step%100)/100,
  camera_pointing_error_deg:Math.cos(step/25)+2,cycle_id:1+Math.floor(step/100)});
const series=new Series();
for(let i=0;i<50;i++)series.ingest({rows:Array.from({length:2000},(_,j)=>sample(i*2000+j+1)),cursor:(i+1)*2000,more:false},'1');
assert.ok(series.rows.length<=8000,'Display memory stays bounded');
assert.equal(series.rows.at(-1).step,100000);
assert.equal(series.rows.at(-1).episode_return,50000,'Use stored return, never sum decimated rewards');
assert.ok(series.rows.some(r=>r.reward===900));assert.ok(series.rows.some(r=>r.reward===-500));
assert.equal(simTime(sample(500)),50);
const coverage=chartSeries(series.rows,'coverage');assert.ok(coverage.every(p=>p.y>=0&&p.y<=100));
assert.ok(coverage.some((p,i)=>i&&p.cycle!==coverage[i-1].cycle));
const small=[sample(1),sample(2)];assert.equal(envelope(small,'reward'),small);
series.ingest({rows:[sample(1,2)],cursor:100001,more:false},'1');assert.equal(series.episode,1);
series.ingest({rows:[sample(1,2)],cursor:100001,more:false},'live');assert.equal(series.episode,2);assert.equal(series.rows.length,1);
console.log('Web telemetry checks passed: bounded history, extrema, exact return, cycle IDs and episode isolation.');
