import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {TelemetryChart} from '../../../../interface/dashboard/dashboard_static/charts.js';
import {regionVisits,selectedRegionVisit,freshRegionVisit,regionNames,regionHistorySeries} from '../../../../interface/dashboard/dashboard_static/telemetry.js';
import {inspectionStatus} from '../../../../interface/dashboard/dashboard_static/gate_view.js';

const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js',import.meta.url),'utf8');
const listeners=new Map(),elements=new Map(),requests=[],messages=[];
const node=selector=>{
  if(!elements.has(selector))elements.set(selector,{
    value:'',textContent:'',attributes:{},dataset:{},
    addEventListener:(event,callback)=>listeners.set(selector+':'+event,callback),
    setAttribute(name,value){this.attributes[name]=value;},
    replaceChildren(...children){this.children=children;},
    closest:()=>({querySelector:node})
  });
  return elements.get(selector);
};
const views=['total','history','region'].map(value=>{const item=node(value);item.dataset.coverageView=value;return item;});
const context=vm.createContext({$:node,$$:selector=>selector==='[data-coverage-view]'?views:
  selector==='[data-segment-region]:checked'?[{value:'mirror'},{value:'bus'}]:[],
  busy:false,run:{id:'flight',config:{inspection_mode:'segment_total_nbv'}},coverageView:null,coverageVisit:'latest',
  regionVisits,selectedRegionVisit,freshRegionVisit,regionNames,regionHistorySeries,inspectionStatus,
  document:{createElement:tag=>({tag,style:{},append(...children){this.children=children;}})},
  active:()=>true,refreshControls:()=>{},render:()=>{},poll:()=>{},message:value=>messages.push(value),formChanged:()=>{},
  text:(selector,value)=>{node(selector).textContent=value;},
  display:(value,digits)=>value==null?'—':Number(value).toFixed(digits),
  Option:function(text,value){this.text=text;this.value=value;},
  request:async(path,body)=>{requests.push({path,body});return {id:'flight',config:{inspection_mode:'total_nbv'}};}
});
node('#ja-segment-threshold').value='95';
const commandCode=source.slice(source.indexOf('async function inspectionTask('),source.indexOf('\nasync function init('));
const coverageCode=source.slice(source.indexOf('function renderCoverage('),source.indexOf('\n// Adapt the selected run'));
vm.runInContext(commandCode+'\n'+coverageCode,context);
await listeners.get('#ja-apply-segment-task:click')();
await listeners.get('#ja-resume-total:click')();
await listeners.get('#ja-apply-segment-task:click')();
assert.deepEqual(JSON.parse(JSON.stringify(requests.map(item=>item.body))),[
  {command:'inspection_task',mode:'segment_total_nbv',regions:['mirror','bus'],coverage_target:.95},
  {command:'inspection_task',mode:'total_nbv'},
  {command:'inspection_task',mode:'segment_total_nbv',regions:['mirror','bus'],coverage_target:.95}
]);
assert.equal(context.run.id,'flight','Mode changes stay in the same run');
listeners.get('region:click')();
assert.equal(context.coverageView,'region');
node('#ja-region-visit').value='old';listeners.get('#ja-region-visit:change')();
assert.equal(context.coverageVisit,'old');
listeners.get('total:click')();
assert.equal(requests.length,3,'Viewing total/region/history does not send control requests');
const availabilityCode=source.slice(source.indexOf('  const canApply='),source.indexOf("  $('#ja-segment-settings').hidden=active()"));
const canSwitch=new Function('latest','phase','commands','busy','child','run',availabilityCode+'return canApply;');
for(const mode of ['total_nbv','segment_total_nbv']) {
  const latest={inspection_mode:mode,region_inspection_available:true,control_mode:'automatic'};
  assert.equal(canSwitch(latest,'inspect',['inspection_task'],false,{status:{state:'running'}},
    {config:{controller:'scripted'}}),true);
  for(const [phase,commands,control,state] of [['abort',[],'automatic','running'],
    ['hover',['inspection_task'],'manual','running'],['inspect',['inspection_task'],'automatic','paused'],
    ['inspect',[],'automatic','running']])
    assert.equal(canSwitch({...latest,control_mode:control},phase,commands,false,{status:{state}},
      {config:{controller:'scripted'}}),false);
}
const hoverCode=source.slice(source.indexOf("  $('#ja-hover').disabled="),source.indexOf("  $('#ja-hover').dataset.command="));
const hoverContext=vm.createContext({$:node,busy:false,commands:['continue_inspection'],hoverCommand:'continue_inspection',
  phase:'hover',latest:{inspection_mode:'total_nbv',inspection_task_status:'completed'}});
vm.runInContext(hoverCode,hoverContext);
assert.equal(node('#ja-hover').disabled,false,'Old completed regional tasks do not lock a subsequent Total Hover');
hoverContext.latest.inspection_mode='segment_total_nbv';vm.runInContext(hoverCode,hoverContext);
assert.equal(node('#ja-hover').disabled,true);

const row=(id,step,value)=>({episode_id:1,step,dt_s:.1,inspection_mode:'segment_total_nbv',
  inspection_task_semantics:'fresh_region_visit_v1',active_region:'mirror',region_visit_id:id,
  region_visit_status:'inspecting',region_visit_start_step:step,region_visit_coverage:value,
  region_visit_observed_count:Math.round(value*512),region_visit_sample_count:512,
  segment_coverage_target:.95,coverage_fraction:.8,unique_coverage_fraction:.9,mirror_sample_coverage:1});
const rows=[{...row('old',10,.95),region_visit_status:'completed'},row('new',30,0),row('new',35,.2)];
context.coverageVisit='latest';context.coverageView=null;context.run.config.inspection_mode='segment_total_nbv';
context.renderCoverage(rows,rows.at(-1));
assert.equal(node('#ja-metric-coverage').textContent,'20.0');
assert.equal(node('.ja-chart-title').textContent,'mirror · Visit 2');
assert.match(node('#ja-region-history').textContent,/mirror 100.0%/);
assert.match(node('#ja-unique-coverage').textContent,/90.0%/);
listeners.get('total:click')();context.renderCoverage(rows,rows.at(-1));
assert.equal(node('#ja-metric-coverage').textContent,'80.0');
context.renderCoverage([...rows,row('third',50,0)],rows.at(-1));
assert.equal(context.coverageView,'total','Worker updates do not override a manually chosen chart');
listeners.get('history:click')();context.renderCoverage(rows,rows.at(-1));
assert.equal(context.coverageView,'history');
assert.equal(node('.ja-chart-title').textContent,'Regional history');
assert.equal(node('.ja-chart-value').hidden,true,'Eight components do not become a misleading aggregate number');
assert.equal(node('#ja-region-legend').children.length,8);
assert.equal(node('#ja-region-legend').children[0].children[1].textContent,'Mirror · 100.0%');
assert.equal(node('#ja-region-legend').children[1].children[1].textContent,'Structure · Unavailable');
context.renderCoverage([...rows,{...row('new',40,.3),inspection_mode:'total_nbv'}],rows.at(-1));
assert.equal(context.coverageView,'history','Switching flight modes does not override chart choice');
assert.equal(requests.length,3,'Three chart modes are display-only');
listeners.get('region:click')();context.coverageVisit='old';context.renderCoverage(rows,rows.at(-1));
assert.equal(node('.ja-chart-value').hidden,false);
assert.equal(node('#ja-metric-coverage').textContent,'95.0');
assert.match(node('#ja-coverage-status').textContent,/Completed/);
context.coverageVisit='latest';context.renderCoverage([{step:1,coverage_fraction:.9}],{});
assert.equal(node('#ja-metric-coverage').textContent,'—');
assert.equal(node('#ja-coverage-status').textContent,'No regional inspection has started');
context.renderCoverage([{inspection_mode:'segment_total_nbv',selected_sample_coverage:.7}],{});
assert.equal(node('#ja-metric-coverage').textContent,'70.0');
assert.match(node('#ja-coverage-status').textContent,/Archived task semantics/);
node('#ja-region-history-enabled').checked=true;
await listeners.get('#ja-region-history-enabled:change')();
node('#ja-region-history-enabled').checked=false;
await listeners.get('#ja-region-history-enabled:change')();
assert.deepEqual(JSON.parse(JSON.stringify(requests.slice(-2).map(item=>item.body))),[
  {command:'region_history',enabled:true},{command:'region_history',enabled:false}]);
assert.deepEqual(messages.slice(-2),['Regional history enable request sent','Regional history disable request sent'],
  'Persistent request feedback records dispatch without contradicting later authoritative worker acknowledgement');
context.active=()=>false;node('#ja-region-history-enabled').checked=true;
await listeners.get('#ja-region-history-enabled:change')();
assert.equal(requests.length,5,'An idle checkbox edits the next-flight draft without issuing a runtime command');
const html=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/index.html',import.meta.url),'utf8');
assert.match(html,/id="ja-region-history-enabled"[^>]*data-live-control="region-history"/,
  'The runtime checkbox skips the generic form refresh that would otherwise erase the clicked state');

// Real SVG renderer keeps the full episode axis and marks the measured visit's target/start.
function svgNode(tag) {
  return {tag,attributes:{},children:[],setAttribute(name,value){this.attributes[name]=String(value);},
    append(...nodes){this.children.push(...nodes);},replaceChildren(){this.children=[];}};
}
globalThis.document={createElementNS:(_namespace,tag)=>svgNode(tag)};
const svg=svgNode('svg');svg.id='coverage';
const chart=new TelemetryChart(svg,'coverage');
chart.render([{id:'visit',color:'#fff',data:[{x:3,y:0,step:30,cycle:'new'},{x:3.5,y:20,step:35,cycle:'new'}]}],
  {xmax:8,threshold:95,startTime:3});
assert.equal(chart.xmax,8);
assert.ok(svg.children.some(item=>item.attributes['data-coverage-target']==='95'));
assert.ok(svg.children.some(item=>item.attributes['data-visit-start']==='3'));
chart.render([{id:'mirror',color:'#fff',data:regionHistorySeries([
  {step:1,dt_s:.1,mirror_sample_coverage:.2},{step:2,dt_s:.1,mirror_sample_coverage:null},
  {step:3,dt_s:.1,mirror_sample_coverage:.3}])[0].data}]);
const path=svg.children.find(item=>item.tag==='path');
assert.equal(path.attributes.d.split('M').length-1,2,'Missing historical measurements break the curve');
assert.equal(path.attributes.d.includes('L'),false);
console.log('Regional UI: fresh/total commands, display-only history selection, retained preferences and SVG boundaries passed.');
