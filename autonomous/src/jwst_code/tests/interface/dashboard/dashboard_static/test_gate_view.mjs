import assert from 'node:assert/strict';
import {regionalGateRows,renderGate,inspectionStatus} from '../../../../interface/dashboard/dashboard_static/gate_view.js';

assert.equal(inspectionStatus('finishing'),'Moving to final component view');

function element(tag) {
  return {tag,children:[],dataset:{},style:{},textContent:'',append(...items){this.children.push(...items);},
    replaceChildren(...items){this.children=items;},querySelectorAll(){return [];}};
}
globalThis.document={createElement:element};
const content=item=>[item.textContent,...item.children.map(content)].join(' ');
const view=element('div');
renderGate(view,null);
assert.match(content(view),/not available yet/);
renderGate(view,{applicable:true,gate_green:true});
assert.match(content(view),/Run gate · Passed/);
assert.match(content(view),/Archived gate/);
assert.doesNotMatch(content(view),/Common checks/,'Old gates do not receive invented section verdicts');
const gate={applicable:false,gate_green:false,sections:{
  common:{applicable:true,status:'failed',passed:false,reason:'Safety violation',checks:{no_safety_events:false}},
  total:{applicable:false,status:'not_applicable',passed:null,checks:{}},
  regional:{applicable:true,status:'incomplete',passed:null,checks:{all_visits_completed:false},tasks:[
    {episode_id:1,inspection_task_id:1,status:'completed',coverage_target:.95,visits:[
      {region_visit_id:1,region:'mirror',status:'completed',coverage:.96,observed_count:492,sample_count:512,
        coverage_passed:true,passed:true}]},
    {episode_id:1,inspection_task_id:2,status:'interrupted',coverage_target:.95,visits:[
      {region_visit_id:2,region:'mirror',status:'interrupted',coverage:.2,observed_count:102,sample_count:512,
        coverage_passed:false,passed:false}]},
    {episode_id:2,inspection_task_id:1,status:'pending',coverage_target:1,visits:[]}
  ]}
}};
const rows=regionalGateRows(gate);
assert.equal(rows.length,3);
assert.equal(rows[1].coverage,'20.0%');
assert.equal(rows[1].target,'95.0%');
assert.equal(rows[1].status,'Interrupted');
assert.equal(rows[2].coverage,'—','Unmeasured pending visits never show zero or success');
assert.equal(rows[2].target,'100.0%');
renderGate(view,gate);
assert.match(content(view),/Run gate · Not applicable/,'Formal eligibility differs from component completion');
assert.match(content(view),/Common checks Failed/);
assert.match(content(view),/Total inspection Not applicable/);
assert.match(content(view),/Regional inspection Incomplete/);
assert.match(content(view),/Completed · Coverage passed/);
assert.match(content(view),/Interrupted · Coverage not met/);
assert.match(content(view),/all recorded episodes/);
const contradictory=structuredClone(gate);
contradictory.sections.regional.tasks[0].visits[0].coverage=.1;
assert.equal(regionalGateRows(contradictory)[0].coverageResult,'Coverage passed',
  'UI presents recorded verdicts; it does not re-evaluate coverage rules');
const history={schema:'jwst-inspection-tasks-v2',tasks:[{
  episode_id:1,inspection_task_id:2,segment_coverage_target:.95,status:'stopped',visits:[{
    region_visit_id:2,region:'mirror',status:'stopped',coverage:.21,observed_count:108,sample_count:512}]
}]};
renderGate(view,null,history);
assert.match(content(view),/not available yet/);
assert.match(content(view),/21.0% 95.0% 108 \/ 512 Stopped/,
  'Live or final task ledger remains visible without a formal gate');
assert.doesNotMatch(content(view),/Coverage passed|Coverage not met/);
assert.equal(regionalGateRows(gate,history)[0].status,'Stopped',
  'Task history retains later stop/interrupt status even when no additional telemetry row was written');
console.log('Gate UI: recorded common/Total/regional verdicts, legacy/missing output and task histories passed.');
