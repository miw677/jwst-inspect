import assert from 'node:assert/strict';
import {BCWorkbench,liveDefaults,validationView,scheduledManeuvers,modelAssessment,capabilityTags,regionCheckTable,daggerEffect,
  daggerEffectRows}
  from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';
import {TelemetryChart} from '../../../../interface/dashboard/dashboard_static/charts.js';

// A minimal DOM: enough for the workbench's own element() helper, selects, tables and SVG charts.
class Node {
  constructor(tag){this.tag=tag;this.children=[];this.dataset={};this.attributes={};this.className='';this.textContent='';
    this.hidden=false;this.value='';this.placeholder='';this.style={};}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(name,value){this.attributes[name]=String(value);}
  querySelectorAll(selector){return selector==='button'?this.children:[];}
  querySelector(selector){return $(`${this.tag} ${selector}`);}
  closest(selector){return $(`${this.tag} ${selector}`);}
  get options(){return this.children;}
}
globalThis.document={createElement:tag=>new Node(tag),createElementNS:(_namespace,tag)=>new Node(tag),activeElement:null};
globalThis.Option=function(text,value){this.text=text;this.value=value;};
const dom=new Map();
const $=selector=>{if(!dom.has(selector))dom.set(selector,new Node(selector));return dom.get(selector);};
// Each stat tile has a label span, a value and a per-family note.
const statNodes=(stage,part)=>{const key=`${stage} ${part}`;if(!dom.has(key))dom.set(key,[0,1,2].map(()=>new Node(part)));return dom.get(key);};
const strongs=stage=>statNodes(stage,'strong'),smalls=stage=>statNodes(stage,'small'),spans=stage=>statNodes(stage,'span');
const statParts={'.bc-stat strong':strongs,'.bc-stat small':smalls,'.bc-stat>span':spans};
const panel=stage=>({querySelectorAll:selector=>statParts[selector]?statParts[selector](stage):[],
  querySelector:selector=>$(`${stage} ${selector}`)});

// ---- Stage 5 aggregates: only the recorded comparison, teacher and BC ----
const episode=(seed,seconds,impulse,feasible=true)=>({scenario:`nominal_${seed}`,seed,feasible,
  timings:{coverage_seconds:seconds},task_completion:{translation_impulse_ns:impulse}});
const comparison={qualified:true,flight_backend:'gpu_batch',model:{path:'/models/m'},episode_budget:{steps:12000},
  limits:{minimum_coverage:.95},
  scenarios:[{name:'nominal_1',seed:1,commands:[]},{name:'nominal_2',seed:2,commands:[]}],
  reports:{teacher:{episodes:[episode(1,589.2,1268),episode(2,656.0,1300)]},
    bc:{episodes:[episode(1,589.3,1269),episode(2,655.9,1300,false)]},
    original_bc:{episodes:[episode(1,600,1100),episode(2,700,1100)]}},
  curves:{teacher:[{step:1,speed_mps:.1,standoff_error_m:1,camera_pointing_error_deg:2}],
    bc:[{step:1,speed_mps:.1,standoff_error_m:1,camera_pointing_error_deg:2}],original_bc:[{step:1,speed_mps:9}]},
  flight_comparison:{time_comparison:[
    {metric:'coverage_seconds',ratio:589.3/589.2,candidate_seconds:589.3,baseline_seconds:589.2},
    {metric:'coverage_seconds',ratio:655.9/656.0,candidate_seconds:655.9,baseline_seconds:656.0}]}};
const view=validationView(comparison);
assert.equal(view.verdict,'Qualified');
assert.equal(view.scope,'2 paired seeds · Inspection · no Hover or Abort scheduled · GPU batch · teacher qualified 2 / 2 · largest time gap 0.1 s');
assert.deepEqual(view.tiles,['1 / 2','0.9998–1.0002','0.00…+0.08 %']);
assert.equal(validationView({...comparison,qualified:false}).verdict,'Rejected');
assert.ok(!validationView({...comparison,flight_backend:undefined}).scope.includes('GPU'),'an unrecorded backend is not named');
assert.deepEqual(validationView(null).tiles,['—','—','—']);
assert.deepEqual(view.notes,['','',''],'one family needs no per-family notes');
assert.equal(scheduledManeuvers(comparison),false);
assert.equal(scheduledManeuvers({scenarios:[{name:'hover_1',seed:3,commands:[{command:'hover'}]}]}),true);
const viewpointCase={scenarios:[{name:'viewpoint_1',seed:3,commands:[{command:'viewpoint',parameters:{kind:'table',target:4,final:true}}]}]};
assert.equal(scheduledManeuvers(viewpointCase),false,'a viewpoint goal is not a Hover or Abort');
assert.equal(scheduledManeuvers(viewpointCase,['viewpoint']),true);
assert.equal(scheduledManeuvers({scenarios:[{name:'hover_1',seed:3,commands:[{command:'close_up'}]}]}),false,
  'BC never schedules a close-up');

// ---- Flight checks: two policy columns; maneuver rows and details only when scheduled ----
// The overview's read-only rule values, as LearningTasks.overview publishes them.
const capabilityLabels={nominal:'Total inspection',hover:'Hover',abort_return:'Abort / Return',
  viewpoint:'Viewpoint goals',region_static:'Region check',region_dynamic:'Region command check'};
const familyLabels={hover:'Hover',abort_return:'Abort / Return',region_launch:'Component inspection',
  region_switch:'Component inspection in flight'};
const acceptanceLimits={minimum_coverage:.95,maximum_standoff_mae_m:1,maximum_pointing_p95_deg:2.5,
  hover_position_tolerance_m:.2,hover_speed_tolerance_mps:.1,hover_hold_seconds:5,maximum_hover_settle_seconds:120,
  maximum_abort_seconds:180,coverage_reference_half_angle_deg:null};
const wb=Object.create(BCWorkbench.prototype);
const liveBoxes=[];
Object.assign(wb,{$,panel,node:{scrollIntoView:()=>{},querySelectorAll:selector=>selector==='[data-live-region]'?liveBoxes:
  selector==='[data-live-region]:checked'?liveBoxes.filter(box=>box.checked):[]},settings:{validation_episodes:8},stage:'validate',
  data:{artifacts:[{kind:'model',path:'/models/latest'}],tasks:[{purpose:'training',validate_progress:comparison}],
    capability_labels:capabilityLabels,command_family_labels:familyLabels,acceptance_limits:acceptanceLimits},
  getHandoff:()=>false,isFlightActive:()=>false,live:{policy:'bc',model:'',seed:'',custom:'',steps:''},
  traces:new Map(),traceSeed:0,traceKey:null,traceSignature:'',validation:{}});
// Criteria use the comparison's recorded limits, else the server's defaults; a limit neither knows shows —.
const criteria=()=>Object.fromEntries($('#bc-flight-metrics tbody').children.map(row=>[row.dataset.metric,
  row.children.at(-1).textContent]));
wb.renderMatrix(null);
assert.deepEqual([criteria().unique_coverage_fraction,criteria().standoff_mae_m,criteria().p95_pointing_error_deg],
  ['> 95%','≤ 1.00 m','≤ 2.50°'],'an empty table shows the server defaults');
wb.renderMatrix({...comparison,limits:{maximum_pointing_p95_deg:3}});
assert.equal(criteria().p95_pointing_error_deg,'≤ 3.00°','a recorded limit wins');
delete wb.data.acceptance_limits;wb.renderMatrix(null);
assert.equal(criteria().p95_pointing_error_deg,'—','no stale copy before the overview arrives');
wb.data.acceptance_limits=acceptanceLimits;
// Help text shows the same published defaults, or — until they arrive.
const helpNumbers=['minimum_coverage','maximum_standoff_mae_m','maximum_pointing_p95_deg','hover_hold_seconds']
  .map(key=>({dataset:{acceptanceLimit:key},textContent:''}));
const helpOwner={node:{querySelectorAll:()=>helpNumbers},data:{acceptance_limits:acceptanceLimits}};
wb.renderHelpLimits.call(helpOwner);
assert.deepEqual(helpNumbers.map(n=>n.textContent),['95%','1 m','2.5°','5 seconds']);
helpOwner.data={};wb.renderHelpLimits.call(helpOwner);
assert.ok(helpNumbers.every(n=>n.textContent==='—'));
wb.renderMatrix(comparison);
assert.deepEqual($('#bc-flight-metrics thead tr').children.map(n=>n.textContent),['Flight metric','Teacher','BC','Criterion']);
const metrics=$('#bc-flight-metrics tbody').children.map(row=>row.dataset.metric);
assert.ok(!metrics.includes('hover_continue')&&!metrics.includes('abort_return'));
assert.equal($('#bc-flight-metrics tbody').children.find(row=>row.dataset.metric==='unique_coverage_fraction').children[0].textContent,'Coverage (qualification)');
assert.equal($('#bc-maneuver-details').hidden,true);
const hover={...comparison,scenarios:[{name:'hover_1',seed:1,commands:[{command:'hover'}]},comparison.scenarios[1]]};
wb.renderMatrix(hover);
assert.ok($('#bc-flight-metrics tbody').children.some(row=>row.dataset.metric==='hover_continue'));
assert.equal($('#bc-maneuver-details').hidden,false);

// ---- Per-seed traces: fetched once per comparison, drawn from the server's arrays, retried after a failure ----
const calls={};
const chart=key=>({xUnit:'s',render(sets,options={}){(calls[key]??=[]).push({sets,options});},
  svg:{closest:()=>({querySelector:()=>$(`${key} caption`)})}});
wb.charts=Object.fromEntries(['validation_coverage','validation_effort','standoff_error_m','speed_mps','camera_pointing_error_deg',
  'validation_viewpoint_arc','validation_viewpoint_attitude'].map(key=>[key,chart(key)]));
const series=(offset)=>({step:[1,31,61],unique_coverage_fraction:[0,.5,1],standoff_error_m:[.1,.1+offset,.1],speed_mps:[0,.5,.5],
  camera_pointing_error_deg:[1,2,1],cumulative_translation_effort_ns:[0,1,2]});
const traces={available:true,stride_steps:30,seeds:[1,2],policies:{
  teacher:{dt_s:.1,episodes:[{seed:1,scenario:'nominal_1',...series(0)},{seed:2,scenario:'nominal_2',...series(0)}]},
  bc:{dt_s:.1,episodes:[{seed:1,scenario:'nominal_1',...series(.001)},{seed:2,scenario:'nominal_2',...series(.002)}]}},
  bc_minus_teacher:[{seed:1,step:[1,31,61],standoff_error_m:[0,.001,0],speed_mps:[0,0,0],camera_pointing_error_deg:[0,0,0]},
    {seed:2,step:[1,31,61],standoff_error_m:[0,.002,null],speed_mps:[0,0,0],camera_pointing_error_deg:[0,0,0]}]};
const requests=[];let fail=true;
wb.request=async path=>{requests.push(path);if(fail)throw Error('Failed to fetch');return traces;};
const task={history_id:'k:20261019_1056_bc_validate_7794'};
wb.renderValidation(task,comparison,'final',false,'Final assessment');
await new Promise(resolve=>setTimeout(resolve,0));
assert.equal(requests.length,1);assert.equal(wb.traces.get(wb.traceKey).state,'failed');
assert.match($('#bc-trace-status').textContent,/unavailable: Failed to fetch/);
wb.renderValidation(task,comparison,'final',false,'Final assessment');
assert.equal(requests.length,1,'a failed request waits before retrying');
wb.traces.get(wb.traceKey).at-=20000;fail=false;
wb.renderValidation(task,comparison,'final',false,'Final assessment');
await new Promise(resolve=>setTimeout(resolve,0));
assert.equal(requests.length,2);assert.equal(requests[1],'/api/learning/k:20261019_1056_bc_validate_7794/validation-traces?batch=final');
wb.renderValidation(task,comparison,'final',false,'Final assessment');
assert.equal(requests.length,2,'a loaded comparison is never fetched again by the poll');
assert.equal($('#bc-validation-verdict').textContent,'Qualified');
assert.deepEqual(strongs('validate').map(n=>n.textContent),view.tiles);
const coverage=calls.validation_coverage.at(-1);
assert.equal(coverage.sets.length,4,'one thin line per other seed and policy, then teacher and BC bold');
assert.deepEqual(coverage.sets.slice(-2).map(set=>set.id),['teacher','bc']);
assert.equal(coverage.sets[0].opacity,.18);assert.deepEqual(coverage.sets.at(-1).data.map(p=>p.y),[0,50,100]);
assert.equal(coverage.options.threshold,95);
assert.deepEqual(coverage.options.markers.map(marker=>[marker.x,marker.row]),[[589.2,0],[589.3,1]]);
assert.equal($('#bc-validation-viewpoint').hidden,true,'v1 traces carry no viewpoint curves');
// An old comparison without capability records still shows the tags, all unchecked; no region check is recorded.
assert.equal($('#bc-capabilities').hidden,false);
assert.ok($('#bc-capabilities').children.slice(1).every(tag=>tag.dataset.state==='not_checked'));
assert.equal($('#bc-region-results').hidden,true);
const difference=calls.standoff_error_m.at(-1);
assert.deepEqual(difference.sets[0].data.map(point=>[Number(point.x.toFixed(6)),point.y]),[[.1,0],[3.1,.001],[6.1,0]]);
assert.equal(difference.options.baseline,0);
const before=calls.validation_coverage.length;
wb.renderValidationTraces();assert.equal(calls.validation_coverage.length,before,'an unchanged seed is not redrawn');
await wb.click({target:{closest:()=>({dataset:{action:'seed',seed:'1'},disabled:false})}});
assert.equal(calls.validation_coverage.length,before+1);
assert.equal(calls.standoff_error_m.at(-1).sets[0].data.length,2,'missing differences are skipped, not drawn as zero');
assert.equal(requests.length,2,'choosing a seed reads no data');

// ---- Watch seed live hands the assessed model, seed and case budget to Step 6 ----
let stage=null;wb.selectStage=value=>{stage=value;};
await wb.click({target:{closest:()=>({dataset:{action:'watch-seed'},disabled:false})}});
assert.equal(stage,'live');
assert.deepEqual(wb.live,{policy:'bc',model:'/models/m',seed:'2',custom:'',steps:'12000'});

// ---- Live view: paired seeds, references, verification status and the request body ----
wb.data.model_summaries={'/models/m':{maneuver_support:{source:'capability_record',
  capabilities:{nominal:'passed',hover:'failed',abort_return:'passed',viewpoint:'not_checked',region_static:'not_checked',
    region_dynamic:'not_checked'},
  families:{hover:'failed',abort_return:'passed',region_launch:'not_checked',region_switch:'not_checked'},
  reason:null}}};
wb.renderLive();
assert.deepEqual($('[data-live="seed"]').children.map(option=>option.value),['','1','2','custom']);
assert.equal($('[data-live="seed"]').value,'2');assert.equal($('[data-live="steps"]').placeholder,'12000');
assert.deepEqual(strongs('live').map(n=>n.textContent),['656.0 s','655.9 s','#2 · 2']);
// Step 6 shows no verification status; no family disables a control.
assert.equal($('#bc-live-maneuvers').textContent,'');
assert.equal($('.bc-live-regions').hidden,false,'the region choices stay on screen');
// Missing or unreadable records: every family is not checked and the server's reason names the cause.
const recordedSupport=wb.data.model_summaries['/models/m'].maneuver_support;
wb.data.model_summaries['/models/m'].maneuver_support={source:'missing',capabilities:{},
  families:{hover:'not_checked',abort_return:'not_checked',region_launch:'not_checked',region_switch:'not_checked'},
  reason:'The model records no capability checks'};
wb.renderLive();
assert.equal($('#bc-live-maneuvers').textContent,'','unreadable records add no text either');
wb.data.model_summaries['/models/m'].maneuver_support=recordedSupport;wb.renderLive();
// Without segment_available (a scene with no component regions) BC starts in Total, as the teacher does.
assert.equal($('#bc-live-region-status').textContent,'This model’s scene has no component regions.');
assert.equal($('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled,true);
assert.equal($('live .bc-result-heading h3').textContent,'Stage 5 reference');
assert.match($('#bc-live-note').textContent,/teacher 1300 N·s, BC 1300 N·s/);
assert.equal($('#bc-live-state').textContent,'Ready');
assert.deepEqual(wb.liveRequest(),{path:'/models/m',policy:'bc',u2_handoff:false,region_history:false,seed:2,steps:12000});
assert.equal($('[data-live="region_history"]').checked,false,'no 8-region recording without component regions');
assert.equal($('[data-live="region_history"]').disabled,true);
wb.live={policy:'teacher',model:'/models/m',seed:'custom',custom:'20760964',steps:'',region_history:true};
assert.deepEqual(wb.liveRequest(),{path:'/models/m',policy:'teacher',u2_handoff:false,region_history:false,
  seed:20760964},'the box decides: without component regions it is off whatever the choice');
wb.live.policy='bc';
assert.deepEqual(wb.liveRequest(),{path:'/models/m',policy:'bc',u2_handoff:false,region_history:false,seed:20760964});
wb.live.policy='teacher';
wb.renderLive();assert.equal($('[data-live="custom"] label').hidden,false);
wb.live={...wb.live,seed:'2.5'};assert.throws(()=>wb.liveRequest(),/whole number/);
wb.live={policy:'bc',model:'',seed:'',custom:'',steps:''};
assert.deepEqual(wb.liveRequest(),{path:'/models/latest',policy:'bc',u2_handoff:false,region_history:false});
assert.equal(modelAssessment(wb.data.tasks,'/models/m'),comparison);
for(const purpose of ['cpu_compatibility','region_static','region_dynamic'])
  assert.equal(modelAssessment([{purpose,validate_progress:comparison}],'/models/m'),null,`${purpose} is a model check`);
assert.equal(wb.isLiveFlight({id:'x'}),false);wb.adoptLiveFlight({id:'x'});assert.equal(wb.isLiveFlight({id:'x'}),true);

// ---- Step 6 charts: always present; they draw only BC or Step 6 teacher flights ----
const liveCalls={};
for(const key of ['live_coverage','live_inspection','live_standoff','live_pointing','live_effort','live_speed'])
  wb.charts[key]={emptyLabel:'',minimumHigh:1,render(sets,options={}){(liveCalls[key]??=[]).push({sets,options,empty:this.emptyLabel});}};
// The speed chart's caption names the flight's speed limit; the total-coverage card has a Total / 8 regions switch.
wb.charts.live_speed.svg={closest:()=>({querySelector:selector=>$(`live_speed card ${selector}`)})};
wb.charts.live_coverage.svg={closest:()=>({querySelector:selector=>$(`live_coverage card ${selector}`)})};
const viewButtons=['total','regions'].map(view=>({dataset:{action:'live-coverage-view',liveView:view},attributes:{},
  disabled:false,setAttribute(name,value){this.attributes[name]=value;}}));
const baseAll=wb.$$.bind(wb);wb.$$=selector=>selector==='[data-action="live-coverage-view"]'?viewButtons:baseAll(selector);
const pressed=()=>viewButtons.filter(button=>button.attributes['aria-pressed']==='true').map(button=>button.dataset.liveView);
const rows=[1,2,3].map(step=>({step,dt_s:.1,episode_id:1,unique_coverage_fraction:step/3,coverage_target:.95,
  standoff_error_m:.1*step,camera_pointing_error_deg:step,speed_mps:.2*step,
  cumulative_translation_effort_ns:[1,3,6][step-1],
  ...Object.fromEntries(['mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli']
    .map((name,i)=>[name+'_sample_coverage',step===1?null:.1*i]))}));
wb.enabled=true;wb.liveSignature='';
wb.renderLiveTelemetry(rows,{id:'scripted-run',config:{controller:'scripted'}});
assert.deepEqual(liveCalls.live_coverage.at(-1).sets,[],'a Scripted run outside Step 6 is not drawn');
assert.deepEqual(liveCalls.live_inspection.at(-1).sets,[]);
assert.equal(liveCalls.live_inspection.at(-1).empty,'Waiting for flight telemetry');
wb.renderLiveTelemetry(rows,{id:'bc-run',config:{controller:'bc'}});
// The left card opens on total coverage; recorded region values unlock its 8 regions view.
const liveCoverage=liveCalls.live_coverage.at(-1);
assert.deepEqual(liveCoverage.sets[0].data.map(point=>Math.round(point.y)),[33,67,100]);
assert.equal(liveCoverage.options.threshold,95);assert.equal(liveCoverage.options.startTime,undefined);
assert.equal($('live_coverage card h4').textContent,'Total coverage');
assert.deepEqual(pressed(),['total']);assert.equal(viewButtons[1].disabled,false);
assert.equal($('#bc-live-history-legend').hidden,true);assert.equal($('#bc-live-history-note').textContent,'');
// A Total flight without a regional inspection leaves the right card empty.
assert.deepEqual(liveCalls.live_inspection.at(-1).sets,[]);
assert.equal(liveCalls.live_inspection.at(-1).empty,'Start a regional inspection to chart its regions');
assert.equal($('#bc-live-inspection-legend').hidden,true);
const showRegions=()=>wb.click({target:{closest:()=>({dataset:{action:'live-coverage-view',liveView:'regions'},disabled:false})}});
await showRegions();
assert.equal(liveCalls.live_coverage.at(-1).sets.length,8,'the 8 regions view draws the recorded coverage');
assert.equal($('live_coverage card h4').textContent,'Eight-region coverage');assert.deepEqual(pressed(),['regions']);
assert.equal(liveCalls.live_coverage.at(-1).options.threshold,undefined,'cumulative coverage has no target line');
assert.equal($('#bc-live-history-legend').hidden,false);assert.equal($('#bc-live-history-legend').children.length,8);
assert.equal($('#bc-live-history-note').textContent,'Eight components · cumulative surface coverage of this flight');
assert.equal(liveCalls.live_standoff.at(-1).sets[0].data.length,3);assert.equal(liveCalls.live_pointing.at(-1).sets[0].data.length,3);
assert.deepEqual(liveCalls.live_effort.at(-1).sets[0].data.map(point=>point.y),[1,3,6],'the store keeps the running effort');
assert.deepEqual(liveCalls.live_speed.at(-1).sets[0].data.map(point=>Number(point.y.toFixed(1))),[.2,.4,.6]);
assert.equal(liveCalls.live_speed.at(-1).options.baseline,null,'no speed-limit line without the flight configuration');
wb.liveSignature='';wb.renderLiveTelemetry(rows,{id:'bc-run',config:{controller:'bc',mission:{velocity_limit_mps:.8}}});
assert.equal(liveCalls.live_speed.at(-1).options.baseline,.8);assert.ok(Math.abs(wb.charts.live_speed.minimumHigh-.88)<1e-12);
assert.equal($('live_speed card p').textContent,'m/s · dashed line: speed limit 0.80 m/s');
const drawn=liveCalls.live_coverage.length;wb.renderLiveTelemetry(rows,{id:'bc-run',config:{controller:'bc'}});
assert.equal(liveCalls.live_coverage.length,drawn,'unchanged rows are not redrawn by the 1 s poll');
// Each flight opens on Total. Recorded rows carry no recording flag: a newest row without region values means
// recording is off now.
wb.renderLiveTelemetry(rows.map(row=>row.step<3?row:Object.fromEntries(Object.entries(row)
  .filter(([key])=>!key.endsWith('_sample_coverage')))),{id:'bc-run-3',config:{controller:'bc'}});
assert.deepEqual(pressed(),['total'],'a new flight opens on total coverage');
await showRegions();assert.equal(liveCalls.live_coverage.at(-1).sets.length,8);
assert.match($('#bc-live-history-note').textContent,/cumulative surface coverage of this flight · recording off$/);
// A flight that records no region coverage keeps the 8 regions view locked and shows total coverage.
const noHistory=rows.map(row=>Object.fromEntries(Object.entries(row).filter(([key])=>!key.endsWith('_sample_coverage'))));
wb.renderLiveTelemetry(noHistory,{id:'bc-run-2',config:{controller:'bc',region_history_enabled:false}});
assert.deepEqual(pressed(),['total']);assert.equal(viewButtons[1].disabled,true);
assert.deepEqual(liveCalls.live_coverage.at(-1).sets[0].data.map(point=>Math.round(point.y)),[33,67,100]);
assert.equal($('#bc-live-history-note').textContent,
  '8 regions: Record 8-region coverage is off for this flight (JWST or Solar scene).');
// A flight started with recording on opens the view before its first measurement.
wb.renderLiveTelemetry(noHistory,{id:'bc-run-4',config:{controller:'bc',region_history_enabled:true}});
assert.equal(viewButtons[1].disabled,false);await showRegions();assert.deepEqual(liveCalls.live_coverage.at(-1).sets,[]);
assert.equal(liveCalls.live_coverage.at(-1).empty,'Waiting for the first component measurement');
// A flight this workspace does not draw never opens the 8 regions view, whatever its configuration.
wb.liveCoverageView='regions';wb.liveRowsFlight={id:'scripted-x'};
wb.renderLiveTelemetry(rows,{id:'scripted-x',config:{controller:'scripted',region_history_enabled:true}});
assert.deepEqual(pressed(),['total']);assert.equal(viewButtons[1].disabled,true);
assert.equal($('#bc-live-history-legend').hidden,true);assert.equal($('live_coverage card h4').textContent,'Total coverage');
wb.liveCoverageView='total';

// ---- The right card charts the latest regional inspection: each selected region from 0 % on the task clock ----
const taskRow=(step,region,visit,coverage,extra={})=>({step,dt_s:.1,episode_id:1,unique_coverage_fraction:.4,coverage_target:.95,
  inspection_mode:'segment_total_nbv',inspection_task_semantics:'fresh_region_visit_v1',inspection_task_id:1,
  selected_regions:'mirror|sunshield|bus',active_region:region,region_visit_id:visit,region_visit_start_step:10,
  region_visit_coverage:coverage,region_visit_status:'inspecting',inspection_task_status:'inspecting',
  segment_coverage_target:.95,...extra});
const totalRow=step=>({step,dt_s:.1,episode_id:1,unique_coverage_fraction:.3,coverage_target:.95,inspection_mode:'total_nbv',
  inspection_task_semantics:'fresh_region_visit_v1',inspection_task_id:0,region_visit_id:0});
const switchedRow=step=>({...taskRow(step,'sunshield',3,.5,{region_visit_status:'interrupted',
  inspection_task_status:'interrupted'}),inspection_mode:'total_nbv',unique_coverage_fraction:.3});
const regional=[totalRow(5),totalRow(10),taskRow(11,'mirror',1,0),taskRow(20,'mirror',1,.6),
  taskRow(30,'mirror',1,.97,{region_visit_completed_event:true,region_visit_status:'completed'}),
  taskRow(31,'sunshield',3,0,{region_visit_status:'travelling'}),taskRow(40,'sunshield',3,.5)];
wb.renderLiveTelemetry(regional,{id:'bc-region-run',config:{controller:'bc'}});
const inspection=liveCalls.live_inspection.at(-1);
assert.deepEqual(inspection.sets.map(set=>set.id),['mirror','sunshield'],'a waiting region has no line yet');
assert.deepEqual(inspection.sets[0].data.map(point=>[Number(point.x.toFixed(1)),Math.round(point.y)]),[[.1,0],[1,60],[2,97]],
  'the clock starts with the task');
assert.deepEqual(inspection.sets[1].data.map(point=>Math.round(point.y)),[0,50]);
assert.equal(inspection.sets[0].color,'#65a9ff');assert.equal(inspection.sets[1].color,'#e8b960');
assert.equal(inspection.options.threshold,95);assert.ok(Math.abs(inspection.options.xmax-3)<1e-9);
assert.deepEqual(inspection.options.markers.map(marker=>[Number(marker.x.toFixed(1)),marker.label]),[[2,'Mirror done']]);
assert.deepEqual($('#bc-live-inspection-legend').children.map(entry=>entry.children[1].textContent),
  ['Mirror · 97.0% · Completed','Sunshield · 50.0% · Inspecting','Bus · — · Waiting']);
assert.equal($('#bc-live-inspection-note').textContent,'Each region from 0 % when its turn comes · dashed line: 95 % target');
// The left card stays on total coverage during the inspection.
assert.deepEqual(liveCalls.live_coverage.at(-1).sets[0].data.map(point=>Math.round(point.y)),[30,30,40,40,40,40,40]);
assert.equal($('live_coverage card h4').textContent,'Total coverage');
const legendTexts=()=>$('#bc-live-inspection-legend').children.map(entry=>entry.children[1].textContent);
// Switching back to Total NBV keeps the last inspection on screen; every unfinished region reads Interrupted.
wb.renderLiveTelemetry([...regional,switchedRow(41),switchedRow(50)],{id:'bc-region-run',config:{controller:'bc'}});
assert.deepEqual(liveCalls.live_inspection.at(-1).sets.map(set=>set.id),['mirror','sunshield']);
assert.ok(Math.abs(liveCalls.live_inspection.at(-1).options.xmax-3)<1e-9,'the frozen inspection ends at its last row');
assert.deepEqual(legendTexts(),['Mirror · 97.0% · Completed','Sunshield · 50.0% · Interrupted','Bus · — · Interrupted']);
assert.match($('#bc-live-inspection-note').textContent,/^Last regional inspection · /);
// A timeout row ends the task in place: the region in progress and the waiting one read Timed out.
wb.renderLiveTelemetry([...regional,taskRow(50,'sunshield',3,.55,{region_visit_status:'timeout',inspection_task_status:'timeout'})],
  {id:'bc-region-run',config:{controller:'bc'}});
assert.deepEqual(legendTexts(),['Mirror · 97.0% · Completed','Sunshield · 55.0% · Timed out','Bus · — · Timed out']);
assert.match($('#bc-live-inspection-note').textContent,/^Last regional inspection · /);
// A Stop writes no final row: the flight's stopped state ends the legend.
const stoppedRun={id:'bc-region-run',config:{controller:'bc'},children:[{scene:'group1',status:{state:'stopped'}}]};
wb.renderLiveTelemetry(regional,stoppedRun);
assert.deepEqual(legendTexts(),['Mirror · 97.0% · Completed','Sunshield · 50.0% · Stopped','Bus · — · Stopped']);
wb.renderLiveTelemetry(regional,{...stoppedRun,children:[{scene:'group1',status:{state:'failed'}}]});
assert.deepEqual(legendTexts().slice(1),['Sunshield · 50.0% · Failed','Bus · — · Failed'],'a failed flight is not a Stop');
// A safety termination ends the task in place with its recorded label.
wb.renderLiveTelemetry([...regional,taskRow(50,'sunshield',3,.55,{region_visit_status:'terminated',
  inspection_task_status:'terminated'})],{id:'bc-region-run',config:{controller:'bc'}});
assert.deepEqual(legendTexts().slice(1),['Sunshield · 55.0% · Terminated','Bus · — · Terminated']);
// While running, the region in progress shows its recorded state, and the recorded target draws the line.
wb.renderLiveTelemetry([...regional,taskRow(45,'sunshield',3,.91,{region_visit_status:'finishing',segment_coverage_target:.9})],
  {id:'bc-region-run',config:{controller:'bc'}});
assert.equal(legendTexts()[1],'Sunshield · 91.0% · Moving to final component view');
assert.equal(liveCalls.live_inspection.at(-1).options.threshold,90);
assert.match($('#bc-live-inspection-note').textContent,/^Each region from 0 % when its turn comes · dashed line: 90 % target$/);
// A new Start is a new inspection: only its regions, from 0 % on its own clock.
const second=[...regional,switchedRow(41),taskRow(60,'bus',1,0,{inspection_task_id:2,selected_regions:'bus',region_visit_start_step:60}),
  taskRow(70,'bus',1,.3,{inspection_task_id:2,selected_regions:'bus',region_visit_start_step:60,inspection_task_status:'timeout',
    region_visit_status:'timeout'})];
wb.renderLiveTelemetry(second,{id:'bc-region-run',config:{controller:'bc'}});
assert.deepEqual(liveCalls.live_inspection.at(-1).sets.map(set=>set.id),['bus']);
assert.deepEqual(liveCalls.live_inspection.at(-1).sets[0].data.map(point=>Number(point.x.toFixed(1))),[0,1]);
assert.deepEqual(legendTexts(),['Bus · 30.0% · Timed out']);
// A regional start from takeoff lists every selected region as Waiting until the first goal is chosen.
wb.renderLiveTelemetry([1,2].map(step=>taskRow(step,'',0,null,{episode_id:2,region_visit_start_step:0,
  region_visit_status:'',inspection_task_status:'pending'})),{id:'bc-takeoff-run',config:{controller:'bc'}});
assert.deepEqual(liveCalls.live_inspection.at(-1).sets,[]);
assert.equal(liveCalls.live_inspection.at(-1).empty,'Waiting for the first region measurement');
assert.deepEqual(legendTexts(),['Mirror · — · Waiting','Sunshield · — · Waiting','Bus · — · Waiting']);

// ---- Three families: per-family notes, viewpoint and user-interrupted rows, interrupted Hover segments ----
const none={status:'not_applicable',interrupted:0};
const outcomes=(hover,abort,viewpoint)=>({hover_continue:hover,abort_return:abort,viewpoint});
const familyEpisode=(scenario,seed,seconds,impulse,maneuvers,extra={})=>({scenario,seed,feasible:true,
  timings:{coverage_seconds:seconds},task_completion:{translation_impulse_ns:impulse},maneuver_outcomes:maneuvers,...extra});
const interruptedHover={settle_s:null,stable_s:0,interrupted:true};
const threeFamily={qualified:true,flight_backend:'gpu_batch',model:{path:'/models/v3'},episode_budget:{steps:12000},
  limits:{minimum_coverage:.95},capabilities:{nominal:true,hover:true,abort_return:false,viewpoint:true},
  scenarios:[{name:'nominal_1',seed:1,commands:[]},
    {name:'maneuvers_1',seed:2,commands:[{command:'hover'},{command:'continue_inspection',phase:'hover',interrupt:true},
      {command:'abort'},{command:'return_to_inspect'}]},
    {name:'viewpoint_1',seed:3,coverage_required:false,commands:[{command:'viewpoint',
      parameters:{kind:'band',min_arc_m:1,max_arc_m:4,draw:.2,final:true}},{command:'hover'},{command:'resume_total'}]}],
  reports:{teacher:{episodes:[familyEpisode('nominal_1',1,600,1000,outcomes(none,none,none)),
      familyEpisode('maneuvers_1',2,700,1200,outcomes({status:'pass_interrupted',interrupted:1},{status:'pass',interrupted:0},none),
        {hover_segments:[interruptedHover]}),
      familyEpisode('viewpoint_1',3,null,800,outcomes({status:'pass',interrupted:0},none,{status:'pass',interrupted:0}),
        {hover_segments:[{settle_s:12,stable_s:6}]})]},
    bc:{episodes:[familyEpisode('nominal_1',1,606,1010,outcomes(none,none,none)),
      familyEpisode('maneuvers_1',2,721,1260,outcomes({status:'pass_interrupted',interrupted:1},{status:'fail',interrupted:0},none),
        {feasible:false,hover_segments:[interruptedHover]}),
      familyEpisode('viewpoint_1',3,null,840,outcomes({status:'pass',interrupted:0},none,{status:'pass_interrupted',interrupted:2}),
        {hover_segments:[{settle_s:14,stable_s:5.5}]})]}},
  flight_comparison:{time_comparison:[
    {family:'nominal',scenario:'nominal_1',metric:'coverage_seconds',ratio:1.01,candidate_seconds:606,baseline_seconds:600},
    {family:'maneuvers',scenario:'maneuvers_1',metric:'coverage_seconds',ratio:1.03,candidate_seconds:721,baseline_seconds:700},
    {family:'maneuvers',scenario:'maneuvers_1',metric:'hover_seconds',ratio:null,skipped:'interrupted'},
    {family:'viewpoint',scenario:'viewpoint_1',metric:'viewpoint_seconds',ratio:.98,candidate_seconds:98,baseline_seconds:100}]}};
const familyView=validationView(threeFamily);
assert.deepEqual(familyView.tiles,['2 / 3','0.9800–1.0300','+1.00…+5.00 %'],'tiles span every family; skipped rows add nothing');
assert.deepEqual(familyView.notes,['Inspection 1 / 1 · Hover / Abort 0 / 1 · Viewpoints 1 / 1',
  'Inspection 1.0100 · Hover / Abort 1.0300 · Viewpoints 0.9800','Inspection +1.00 % · Hover / Abort +5.00 % · Viewpoints +5.00 %']);
assert.equal(familyView.scope,'3 paired seeds · Inspection, Hover / Abort, Viewpoints · Hover / Abort scheduled · '+
  'viewpoint goals scheduled · GPU batch · teacher qualified 3 / 3 · largest time gap 21.0 s');
wb.renderMatrix(threeFamily);
const tableValues=selector=>Object.fromEntries($(selector).children.map(row=>[row.dataset.metric,
  row.children.slice(1,3).map(cell=>cell.textContent)]));
const familyMatrix=tableValues('#bc-flight-metrics tbody');
assert.deepEqual(Object.keys(familyMatrix),['safety','unique_coverage_fraction','standoff_mae_m','p95_pointing_error_deg',
  'hover_continue','abort_return','viewpoint','interrupted','translation_effort_ns']);
assert.deepEqual(familyMatrix.hover_continue,['Pass','Pass'],'an interrupted Hover request passes');
assert.deepEqual(familyMatrix.abort_return,['Pass','Fail']);
assert.deepEqual(familyMatrix.viewpoint,['Pass','Pass']);
assert.deepEqual(familyMatrix.interrupted,['1 request','3 requests']);
const familyDetails=tableValues('#bc-maneuver-details tbody');
assert.deepEqual(familyDetails.hover_settle,['12.00 s','14.00 s'],'interrupted Hover segments carry no settle limit');
assert.deepEqual(familyDetails.hover_hold,['6.00 s','5.50 s']);
assert.equal($('#bc-maneuver-details').hidden,false);
wb.renderMatrix(hover);
assert.ok(!$('#bc-flight-metrics tbody').children.some(row=>['viewpoint','interrupted'].includes(row.dataset.metric)),
  'old records without viewpoint goals or interrupted requests keep their rows');

// ---- Region-check receipts (p5_region_checks rows): regions or flows by policy and seed. One row per case holds
// both judgements; bc is null where the teacher failed and BC was not flown ----
const regions=['mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli'];
const caseRow=(label,seed,caseRegions,flow,teacher,bc)=>({name:`${label}_${seed}`,seed,regions:caseRegions,flow,
  status:!teacher.passed?'teacher_failed':bc.passed?'passed':'failed',teacher,bc:teacher.passed?bc:null});
const staticChecks=['flight_completed','no_safety_event','common_passed','regional_passed','one_task_for_region'];
const staticResult=(failed=[],coverage=.97)=>({passed:!failed.length,failed_checks:failed,
  checks:Object.fromEntries(staticChecks.map(name=>[name,!failed.includes(name)])),coverage,
  completion_view_step:4200,completion_hover_settled:true,directory:'/checks/region_static/attempt_001'});
const staticCases=regions.flatMap(region=>[50,51].map(seed=>caseRow(region,seed,[region],null,
  staticResult(region==='antenna'&&seed===50?['no_safety_event']:[]),
  region==='mli'&&seed===51?staticResult(['regional_passed'],.93):staticResult())));
const staticReceipt={schema:'jwst-bc-region-check-v1',purpose:'region_static',flight_backend:'process',seeds:[50,51],
  steps:8000,coverage_target:.95,cases:staticCases,
  regions_passed:Object.fromEntries(regions.map(region=>[region,!['antenna','mli'].includes(region)])),
  teacher_passed:15,bc_passed:14,qualified:false,
  reason:'Teacher failed 1 of 16 cases, which the model did not fly; Model failed 1 of 15 flown cases'};
const staticTable=regionCheckTable('region_static',staticReceipt);
assert.deepEqual(staticTable.columns,['Region','Teacher · 50','Teacher · 51','BC · 50','BC · 51']);
assert.deepEqual(staticTable.rows.map(row=>row[0]),['Mirror','Structure','Sunshield','Bus','Solar array','Antenna','Sensor','MLI']);
assert.deepEqual(staticTable.rows[5],['Antenna','Fail · no_safety_event','Pass · 97.0%','Not flown · teacher failed','Pass · 97.0%']);
assert.deepEqual(staticTable.rows[7].slice(3),['Pass · 97.0%','Fail · regional_passed']);
assert.equal(staticTable.scope,'8 regions × 2 seeds');assert.equal(staticTable.verdict,'Not passed');
const flows=['total_then_region','region_hover_continue','region_abort_return','completion_to_neighbour'];
const dynamicResult=(flow,failed=[])=>({passed:!failed.length,failed_checks:failed,checks:{},flow,failure:null,
  task_coverage:[[.96]],completion_hover_settled:[!failed.length],directory:'/checks/region_dynamic/attempt_001'});
const dynamicCases=flows.flatMap(flow=>[50,51].map(seed=>caseRow(flow,seed,flow==='total_then_region'?null:['mirror'],flow,
  dynamicResult(flow),dynamicResult(flow,flow==='completion_to_neighbour'&&seed===51?['tasks_passed']:[]))));
const dynamicReceipt={schema:'jwst-bc-region-check-v1',purpose:'region_dynamic',flight_backend:'process',seeds:[50,51],
  steps:8000,coverage_target:.95,cases:dynamicCases,
  flows_passed:Object.fromEntries(flows.map(flow=>[flow,flow!=='completion_to_neighbour'])),
  teacher_passed:8,bc_passed:7,qualified:false,reason:'Model failed 1 of 8 flown cases'};
const dynamicTable=regionCheckTable('region_dynamic',dynamicReceipt);
assert.deepEqual(dynamicTable.rows.map(row=>row[0]),['Total → region','Region · Hover → Continue','Region · Abort → Return',
  'Completion Hover → next region']);
assert.deepEqual(dynamicTable.rows[3].slice(1),['Pass','Pass','Pass','Fail · tasks_passed'],'flows carry no single coverage');
assert.equal(dynamicTable.scope,'4 flows × 2 seeds');
assert.deepEqual(regionCheckTable('region_static',null).rows,[]);
assert.deepEqual(capabilityTags({nominal:'passed',hover:'failed',abort_return:false,viewpoint:true},capabilityLabels)
  .map(tag=>tag.state),['passed','failed','failed','passed','not_checked','not_checked'],
  'model records and comparison booleans read alike');
assert.deepEqual(capabilityTags({nominal:'passed'},undefined),[],'tags follow the server labels only');

// ---- Stage 5 final batch: capability tags, both region checks, viewpoint curves and event letters (traces v2) ----
const v2Series=viewpoint=>({step:[1,31,61],unique_coverage_fraction:[0,.5,.9],cumulative_translation_effort_ns:[0,1,2],
  ...(viewpoint?{viewpoint_arc_m:[3,1.2,null],viewpoint_attitude_error_deg:[20,4,null]}:{})});
const tracesV2={schema:'jwst-bc-validation-traces-v2',available:true,stride_steps:30,seeds:[1,2,3],policies:{
  teacher:{dt_s:.1,episodes:[{seed:1,scenario:'nominal_1',...v2Series(false)},
    {seed:2,scenario:'maneuvers_1',...v2Series(false),events:[{step:31,name:'hover_superseded_event'},{step:61,name:'abort_completed_event'}]},
    {seed:3,scenario:'viewpoint_1',...v2Series(true),events:[{step:20,name:'viewpoint_reached_event'},
      {step:31,name:'viewpoint_completed_event'},{step:61,name:'hover_completed_event'}]}]},
  bc:{dt_s:.1,episodes:[{seed:1,scenario:'nominal_1',...v2Series(false)},{seed:2,scenario:'maneuvers_1',...v2Series(false),events:[]},
    {seed:3,scenario:'viewpoint_1',...v2Series(true),events:[{step:31,name:'viewpoint_superseded_event'},
      {step:50,name:'abort_failed_event'}]}]}},
  bc_minus_teacher:[1,2,3].map(seed=>({seed,step:[1,31,61],standoff_error_m:[0,0,0],speed_mps:[0,0,0],camera_pointing_error_deg:[0,0,0]}))};
const regionTask=(purpose,receipt,created,model={path:'/models/v3'})=>({id:`${purpose}-${created}`,purpose,state:'completed',
  stages:['validate'],created_at:created,inputs:{model},region_check:receipt});
wb.data.tasks.push(regionTask('region_static',staticReceipt,1760000100),regionTask('region_dynamic',dynamicReceipt,1760000200));
wb.data.model_summaries['/models/v3']={maneuver_support:{source:'capability_record',capabilities:{nominal:'passed',hover:'passed',
  abort_return:'failed',viewpoint:'passed',region_static:'failed',region_dynamic:'failed'}}};
const familyTask={history_id:'k:20261020_0900_bc_validate_0001'};
wb.traces.set(`${familyTask.history_id}|final`,{state:'ready',value:tracesV2});
wb.renderValidation(familyTask,threeFamily,'final',false,'Final assessment');
assert.deepEqual(strongs('validate').map(n=>n.textContent),familyView.tiles);
assert.deepEqual(smalls('validate').map(n=>n.textContent),familyView.notes);
assert.equal($('#bc-capabilities').hidden,false);
assert.deepEqual($('#bc-capabilities').children.slice(1).map(tag=>[tag.textContent,tag.dataset.state]),[
  ['Total inspection · Passed','passed'],['Hover · Passed','passed'],['Abort / Return · Not passed','failed'],
  ['Viewpoint goals · Passed','passed'],['Region check · Not passed','failed'],
  ['Region command check · Not passed','failed']]);
assert.equal($('#bc-validation-scope').textContent,
  `${familyView.scope} · region check 8 regions × 2 seeds · region command check 4 flows × 2 seeds`);
const regionResults=$('#bc-region-results');
assert.equal(regionResults.hidden,false);assert.equal(regionResults.children.length,5,'heading, then a line and a table per check');
assert.equal(regionResults.children[1].textContent,'Region check · 8 regions × 2 seeds · Not passed · '+
  'Teacher failed 1 of 16 cases, which the model did not fly; Model failed 1 of 15 flown cases');
assert.equal(regionResults.children[1].className,'bc-error');
const antennaRow=regionResults.children[2].children[0].children[1].children[5];
assert.deepEqual(antennaRow.children.map(cell=>cell.className),['','bc-error','bc-pass','','bc-pass']);
assert.equal($('#bc-flight-checks').hidden,false);assert.equal($('#bc-comparisons').hidden,false);
let familyCoverage=calls.validation_coverage.at(-1);
assert.equal(familyCoverage.options.threshold,95);assert.equal(familyCoverage.options.markers.length,2,'nominal cases carry no events');
assert.equal($('#bc-validation-viewpoint').hidden,true);
wb.traceSeed=1;wb.renderValidationTraces();
familyCoverage=calls.validation_coverage.at(-1);
assert.deepEqual(familyCoverage.options.markers.slice(2).map(marker=>[Number(marker.x.toFixed(6)),marker.label,marker.row]),
  [[3.1,'H→',2],[6.1,'A',2]],'teacher letters sit on row 2, BC letters on row 3');
assert.equal($('#bc-validation-viewpoint').hidden,true,'a maneuvers case has no viewpoint curves');
wb.traceSeed=2;wb.renderValidationTraces();
familyCoverage=calls.validation_coverage.at(-1);
assert.equal(familyCoverage.options.threshold,null,'a pure viewpoint case has no coverage target');
assert.deepEqual(familyCoverage.options.markers.slice(2).map(marker=>[Number(marker.x.toFixed(6)),marker.label,marker.row]),
  [[3.1,'V',2],[6.1,'H',2],[3.1,'V→',3],[5,'×',3]]);
assert.match($('validation_coverage caption').textContent,/H hold, C continue, A abort, R return, V goal done/);
assert.equal($('#bc-validation-viewpoint').hidden,false);
const arc=calls.validation_viewpoint_arc.at(-1);
assert.deepEqual(arc.sets.map(set=>set.id),['teacher','bc']);
assert.deepEqual(arc.sets[0].data.map(point=>[Number(point.x.toFixed(6)),point.y]),[[.1,3],[3.1,1.2]],'inactive goals are gaps');
assert.deepEqual(arc.options.markers.map(marker=>[marker.label,marker.row]),[['V',0],['V→',1]]);
assert.deepEqual(calls.validation_viewpoint_attitude.at(-1).sets[1].data.map(point=>point.y),[20,4]);
// The receipt named by the model record (model_info validations) takes precedence over task history.
const recordedDynamic={...dynamicReceipt,qualified:true,reason:'',bc_passed:8,
  cases:dynamicReceipt.cases.map(row=>({...row,status:'passed',bc:dynamicResult(row.flow)}))};
wb.data.model_summaries['/models/v3'].model_checks={region_dynamic:{status:'qualified',backend:'process',receipt:recordedDynamic}};
wb.renderValidation(familyTask,threeFamily,'final',false,'Final assessment');
assert.equal($('#bc-region-results').children[3].textContent,'Region command check · 4 flows × 2 seeds · Passed');
assert.ok(regionCheckTable('region_dynamic',recordedDynamic).rows.every(row=>row.slice(1).every(cell=>cell==='Pass')));
delete wb.data.model_summaries['/models/v3'].model_checks;
// A development batch is not the published model: no capability tags or region checks.
wb.traces.set(`${familyTask.history_id}|0`,{state:'unavailable',reason:'not recorded'});
wb.renderValidation(familyTask,threeFamily,'0',false,'Development · candidate 1');
assert.equal($('#bc-capabilities').hidden,true);assert.equal($('#bc-region-results').hidden,true);
// A selected region-check task shows its own receipt instead of flight comparisons.
wb.renderValidation(wb.data.tasks.find(task=>task.purpose==='region_static'),undefined,undefined,'Region check',undefined);
assert.equal($('validate .bc-result-heading h3').textContent,'Region check');
assert.equal($('#bc-validation-verdict').textContent,'Rejected');
assert.equal($('#bc-validation-scope').textContent,'region check 8 regions × 2 seeds');
assert.equal($('#bc-flight-checks').hidden,true);assert.equal($('#bc-comparisons').hidden,true);
assert.equal($('#bc-capabilities').hidden,true);
assert.equal($('#bc-region-results').children.length,3,'only the task\'s own receipt');
assert.deepEqual(strongs('validate').map(n=>n.textContent),['—','—','—']);
assert.equal($('validate .bc-progress-label').textContent,'31 / 31 region check flights',
  '16 teacher flights and 15 BC flights: BC is not flown where the teacher failed');

// ---- Step 6 regional start: any BC model whose scene has regions; its region check is then the reference ----
wb.lock=()=>{};
wb.data.model_summaries['/models/m']={segment_available:true,maneuver_support:{source:'capability_record',
  capabilities:{nominal:'passed',hover:'passed',abort_return:'passed',viewpoint:'failed',region_static:'passed',
    region_dynamic:'not_checked'},families:{hover:'passed',abort_return:'passed',region_launch:'failed',
    region_switch:'failed'},reason:null}};
wb.data.tasks.push(regionTask('region_static',staticReceipt,1760000300,'/models/m'));
liveBoxes.push(...regions.map(name=>({dataset:{liveRegion:name},checked:false,disabled:false})));
wb.live={policy:'bc',model:'/models/m',seed:'',custom:'',steps:'',region_history:false,
  inspection_mode:'segment_total_nbv',segment_regions:['mirror','bus']};
wb.renderLive();
assert.equal($('[data-live="inspection_mode"]').value,'segment_total_nbv');
assert.equal($('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled,false);
assert.equal($('.bc-live-regions').hidden,false);
assert.deepEqual(liveBoxes.filter(box=>box.checked).map(box=>box.dataset.liveRegion),['mirror','bus']);
assert.equal($('[data-live="region_history"]').checked,true,'a regional start records 8-region history');
assert.equal($('live .bc-result-heading h3').textContent,'Region check reference');
assert.deepEqual(spans('live').map(n=>n.textContent),['Region check · teacher','Region check · BC','Seed']);
assert.deepEqual(strongs('live').map(n=>n.textContent),['4 / 4','4 / 4','Default']);
assert.match($('#bc-live-note').textContent,/seeds 50 \/ 51/);
assert.deepEqual(wb.liveRequest(),{path:'/models/m',policy:'bc',u2_handoff:false,inspection_mode:'segment_total_nbv',
  segment_regions:['mirror','bus'],region_history:true});
liveBoxes.forEach(box=>box.checked=['antenna','mli'].includes(box.dataset.liveRegion));
wb.input({target:liveBoxes[5]});
assert.deepEqual(wb.live.segment_regions,['antenna','mli']);
assert.deepEqual(strongs('live').map(n=>n.textContent),['3 / 4','2 / 3','Default'],'BC counts only its flown cases');
wb.live.segment_regions=[];assert.throws(()=>wb.liveRequest(),/Choose at least one region/);
wb.live.segment_regions=['mirror'];
// A scene without component regions starts BC in Total, as it does the teacher.
wb.data.model_summaries['/models/m'].segment_available=false;wb.renderLive();
assert.equal(wb.live.inspection_mode,'total_nbv','BC without segment_available (Roman, Simple) starts in Total');
assert.equal($('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled,true);
assert.equal($('.bc-live-regions').hidden,false);
assert.ok(liveBoxes.every(box=>box.disabled),'region choices are shown but disabled in a scene without regions');
assert.equal($('[data-live="region_history"]').disabled,true);assert.equal($('[data-live="region_history"]').checked,false);
assert.deepEqual(spans('live').map(n=>n.textContent),['Stage 5 · teacher','Stage 5 · BC','Seed']);
// Failed component checks are shown and open every control; the box (on by default) decides a Total start's 8-region
// history, as the CLI's --region-history / --no-region-history does.
wb.data.model_summaries['/models/m'].segment_available=true;wb.renderLive();
assert.equal($('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled,false);
assert.ok(liveBoxes.every(box=>!box.disabled),'a failed region check leaves the region choices open');
assert.equal($('#bc-live-maneuvers').textContent,'');
assert.equal($('[data-live="region_history"]').checked,false);assert.equal($('[data-live="region_history"]').disabled,false);
assert.equal(wb.liveRequest().region_history,false,'an unchecked box turns 8-region recording off in Total');
const chosen=wb.live;wb.live={...liveDefaults(),model:'/models/m'};wb.renderLive();
assert.equal($('[data-live="region_history"]').checked,true,'Step 6 starts with 8-region recording on');
assert.equal(wb.liveRequest().region_history,true);assert.equal(wb.liveRequest().inspection_mode,undefined);
wb.live=chosen;wb.renderLive();
wb.live.region_history=true;wb.renderLive();assert.equal($('[data-live="region_history"]').checked,true);
assert.equal(wb.liveRequest().region_history,true);wb.live.region_history=false;
assert.equal('inspection_mode' in wb.liveRequest(),false,'a Total start sends no region keys');
// The teacher is the Scripted controller: it starts in a region only where the model's scene allows Segment NBV.
wb.data.model_summaries['/models/m'].segment_available=false;
Object.assign(wb.live,{policy:'teacher',inspection_mode:'segment_total_nbv'});wb.renderLive();
assert.equal(wb.live.inspection_mode,'total_nbv','a model without segment_available (Roman, Simple) starts in Total');
assert.equal($('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled,true);
assert.equal($('.bc-live-regions').hidden,false);assert.ok(liveBoxes.every(box=>box.disabled));
assert.equal($('#bc-live-region-status').textContent,'This model’s scene has no component regions.');
assert.match($('#bc-live-maneuvers').textContent,/^The teacher is the Scripted controller: Hover and Abort work .* no regional/);
wb.data.model_summaries['/models/m'].segment_available=true;
Object.assign(wb.live,{inspection_mode:'segment_total_nbv'});wb.renderLive();
assert.equal(wb.live.inspection_mode,'segment_total_nbv');assert.equal($('.bc-live-regions').hidden,false);
assert.equal($('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled,false);
assert.match($('#bc-live-maneuvers').textContent,/^The teacher is the Scripted controller: Hover, Abort and regional inspection/);

// ---- Step 6 region commands follow the server's command list (available_flight_commands) alone ----
let flying=true;wb.isFlightActive=()=>flying;
const liveRun=(latest,{commands=['hover','abort','inspection_task','region_history'],state='running',ack,support}={})=>({
  id:'bc-live',config:{controller:'bc'},children:[{scene:'group1',status:{state,available_flight_commands:commands,latest,
    maneuver_support:support,operator:{last_flight_command:ack}}}]});
const totalState={phase:'inspect',inspection_mode:'total_nbv',region_inspection_available:true,control_mode:'automatic'};
Object.assign(wb.live,{policy:'bc',inspection_mode:'total_nbv',segment_regions:['mirror','bus']});
wb.liveFlight=liveRun(totalState);wb.renderLiveCommands(wb.liveFlight);
assert.equal(wb.liveCanApply,true);
assert.equal($('[data-action="live-region"]').disabled,false);
assert.equal($('[data-action="live-total"]').disabled,true,'Total NBV is already active');
assert.ok(liveBoxes.every(box=>!box.disabled));
assert.equal($('#bc-live-region-status').textContent,'Total NBV active');
const controls=[],messages=[];
wb.message=(text,error=false)=>messages.push({text,error});
wb.request=async(path,body)=>{controls.push({path,body});return {};};
await wb.click({target:{closest:()=>({dataset:{action:'live-region'},disabled:false})}});
await new Promise(resolve=>setTimeout(resolve,0));
assert.deepEqual(controls.at(-1),{path:'/api/runs/bc-live/control',
  body:{command:'inspection_task',mode:'segment_total_nbv',regions:['mirror','bus']}});
assert.equal(wb.liveCommandBusy,false);assert.match(messages.at(-1).text,/New regional inspection requested/);
const regionalState={...totalState,inspection_mode:'segment_total_nbv',active_region:'solar_array',region_visit_status:'finishing'};
wb.liveFlight=liveRun(regionalState,{ack:{command:'inspection_task',accepted:true}});wb.renderLiveCommands(wb.liveFlight);
assert.equal($('#bc-live-region-status').textContent,'Regional · Solar array · Moving to final component view · Request applied');
assert.equal($('[data-action="live-total"]').disabled,false);
await wb.sendInspectionTask('total_nbv');
assert.deepEqual(controls.at(-1).body,{command:'inspection_task',mode:'total_nbv'},'the core SegmentTask default sets 95 %');
wb.request=async()=>{throw Error('inspection_task is not available for this flight.');};
await wb.sendInspectionTask('segment_total_nbv');
assert.match($('#bc-live-region-status').textContent,/Request applied · inspection_task is not available for this flight\.$/);
assert.equal(messages.at(-1).error,true);
// The 8-region box shows the flight's recording and toggles it with the Scripted page's region_history body.
const historyBox=$('[data-live="region_history"]');
wb.request=async(path,body)=>{controls.push({path,body});return {};};
wb.liveFlight=liveRun({...totalState,region_history_enabled:true});wb.renderLiveCommands(wb.liveFlight);
assert.equal(historyBox.checked,true);assert.equal(historyBox.disabled,false);
wb.live.region_history=true;
const click={target:{dataset:{live:'region_history'},type:'checkbox',checked:false}};
wb.input(click);wb.change(click);
await new Promise(resolve=>setTimeout(resolve,0));
assert.deepEqual(controls.at(-1).body,{command:'region_history',enabled:false});
assert.match(messages.at(-1).text,/^8-region recording off requested/);
assert.equal(wb.live.region_history,true,'a command in flight is not the choice for the next flight');
assert.equal(historyBox.checked,true,'the box follows the flight until the worker applies the request');
wb.liveFlight=liveRun({...totalState,region_history_enabled:false},{ack:{command:'region_history',accepted:true}});
wb.renderLiveCommands(wb.liveFlight);
assert.equal(historyBox.checked,false);
assert.equal($('#bc-live-region-status').textContent,'Total NBV active · 8-region recording · Request applied');
wb.liveFlight=liveRun(totalState,{commands:['hover','abort','inspection_task']});wb.renderLiveCommands(wb.liveFlight);
assert.equal(historyBox.disabled,true,'the box locks while the server lists no region_history');
const sent=controls.length;await wb.sendRegionHistory(true);assert.equal(controls.length,sent,'nothing is sent then');
wb.live.region_history=true;
// Under manual control the server lists no inspection_task (it does the same outside INSPECT / HOVER).
wb.liveFlight=liveRun({...totalState,control_mode:'manual'},{commands:['hover','abort']});
wb.renderLiveCommands(wb.liveFlight);
assert.equal(wb.liveCanApply,false);assert.equal($('[data-action="live-region"]').disabled,true);
assert.ok(liveBoxes.every(box=>box.disabled),'region choices lock while commands are unavailable in flight');
// A failed command check is shown in the card, never applied here: the server's command list alone opens commands.
wb.liveFlight=liveRun(totalState,{support:{families:{region_launch:'failed',region_switch:'failed'},reason:null}});
wb.renderLiveCommands(wb.liveFlight);
assert.equal(wb.liveCanApply,true);assert.equal($('[data-action="live-region"]').disabled,false);
assert.ok(liveBoxes.every(box=>!box.disabled));
assert.match($('#bc-live-region-status').textContent,/^Total NBV active/);
wb.renderLiveCommands({...liveRun({...totalState,region_history_enabled:false}),id:'scripted-run',
  config:{controller:'scripted',region_history_enabled:false}});
assert.equal(wb.liveCanApply,false,'only flights of the BC workspace take its commands');
assert.equal(historyBox.checked,true,'another workspace flight leaves the next-flight choice shown');
assert.equal(historyBox.disabled,true);
// A finished flight has no command list.
flying=false;wb.liveFlight=liveRun(totalState,{state:'completed',commands:[]});wb.renderLiveCommands(wb.liveFlight);
assert.equal(wb.liveCanApply,false);assert.ok(liveBoxes.every(box=>!box.disabled));
assert.equal(historyBox.checked,true,'after the flight the box is the choice for the next flight again');
assert.equal(historyBox.disabled,false);
assert.equal($('#bc-live-region-status').textContent,'Choose regions, then start a regional inspection during the flight.');

// ---- Chart options are additive; a chart without them renders exactly as before ----
const plain=new Node('svg');plain.id='plain';
const data=[{x:0,y:-.002,step:1},{x:10,y:.003,step:101}];
new TelemetryChart(plain,'bc',{minimumHigh:1e-9}).render([{id:'d',color:'#fff',data}]);
const plainPath=plain.children.find(item=>item.tag==='path');
assert.equal(plainPath.attributes['stroke-width'],'2');assert.equal(plainPath.attributes.opacity,undefined);
assert.ok(!plain.children.some(item=>'data-marker' in item.attributes||'data-baseline' in item.attributes));
const styled=new Node('svg');styled.id='styled';
new TelemetryChart(styled,'coverage').render([{id:'t',color:'#0f0',width:3.2,opacity:.6,
  data:[{x:0,y:0,step:1},{x:600,y:96,step:6000}]}],{threshold:95,markers:[{x:589.2,label:'Teacher 589.2 s',color:'#0f0'},
  {x:589.3,label:'BC 589.3 s',color:'#00f',row:1}],baseline:0});
const styledPath=styled.children.find(item=>item.tag==='path');
assert.deepEqual([styledPath.attributes['stroke-width'],styledPath.attributes.opacity],['3.2','0.6']);
assert.equal(styled.children.filter(item=>'data-marker' in item.attributes).length,2);
assert.ok(styled.children.some(item=>item.attributes['data-coverage-target']==='95'));
assert.ok(styled.children.some(item=>'data-baseline' in item.attributes));
const labels=styled.children.filter(item=>item.tag==='text'&&/589/.test(item.textContent||''));
assert.notEqual(labels[0].attributes.y,labels[1].attributes.y,'coinciding marker labels stack in rows');
// ---- DAgger effect: before (the starting model) and after on Stage 5's paired cases ----
assert.equal(daggerEffect(comparison),null,'a comparison without dagger_comparison shows no effect');
const flown=(seed,seconds,impulse,feasible=true,pointing=-.4)=>({scenario:`nominal_${seed}`,seed,feasible,
  timings:{coverage_seconds:seconds},task_completion:{translation_impulse_ns:impulse},constraints:{pointing,standoff:-.9},
  peak_limit_fractions:{speed:.78,angular_rate:.79}});
const timed=(pairs)=>({time_comparison:pairs.map(([seed,ratio])=>({scenario:`nominal_${seed}`,seed,family:'nominal',
  metric:'coverage_seconds',ratio}))});
const refinedComparison={scenarios:[{name:'nominal_1',seed:1},{name:'nominal_2',seed:2}],
  reports:{teacher:{episodes:[flown(1,600,1000),flown(2,620,1000)]},bc:{episodes:[flown(1,600.6,1001),flown(2,620,1000)]},
    original_bc:{episodes:[flown(1,612,1100,true,-.3),flown(2,610,920,false,-.2)]}},
  dagger_comparison:{before:timed([[1,1.02],[2,610/620]]),after:timed([[1,1.001],[2,1]])}};
const effect=daggerEffect(refinedComparison);
assert.equal(effect.cases,2);
assert.deepEqual(effect.before.time.map(point=>Number(point.y.toFixed(2))),[2,-1.61]);
assert.deepEqual(effect.after.impulse.map(point=>Number(point.y.toFixed(2))),[.1,0]);
assert.deepEqual(effect.before.impulse.map(point=>point.x),[1,2],'points sit at their paired case number');
const effectRows=Object.fromEntries(daggerEffectRows(effect).map(([label,...cells])=>[label,cells]));
assert.deepEqual(effectRows['Qualified seeds'],['1 / 2','2 / 2','+1',true]);
assert.deepEqual(effectRows['Largest impulse gap'],['+10.00 %','+0.10 %','-9.90 %',true],'gaps compare by magnitude');
assert.deepEqual(effectRows['Worst pointing margin'],['-0.200','-0.400','-0.200',true]);
const tiny=daggerEffect({...refinedComparison,reports:{...refinedComparison.reports,
  bc:{episodes:refinedComparison.reports.bc.episodes.map(e=>({...e,constraints:{...e.constraints,standoff:-.9000001}}))}}});
assert.deepEqual(Object.fromEntries(daggerEffectRows(tiny).map(([label,...cells])=>[label,cells]))['Worst standoff margin'],
  ['-0.900','-0.900','no change',null],'a difference below the shown precision is no change');
assert.equal(effectRows['Peak speed (of limit)'][2],'no change');assert.equal(effectRows['Peak speed (of limit)'][3],null);
assert.ok(!Object.keys(effectRows).some(label=>label.startsWith('Qualified ·')),'one family needs no per-family rows');
assert.deepEqual(effect.groups,[{family:'nominal',cases:[1,2]}]);

// ---- The new defaults: 48 paired seeds (16 per family, interleaved by repetition as the suite builds them) ----
const bigFamilies=['nominal','maneuvers','viewpoint'];
const bigCases=Array.from({length:48},(_,i)=>({name:`${bigFamilies[i%3]}_${Math.floor(i/3)+1}`,seed:1000+i,commands:[]}));
const bigEpisode=(c,feasible=true,seconds=600)=>({scenario:c.name,seed:c.seed,feasible,timings:{coverage_seconds:seconds},
  task_completion:{translation_impulse_ns:1000},constraints:{pointing:-.4,standoff:-.9},
  peak_limit_fractions:{speed:.7,angular_rate:.7}});
const bigRows=ratio=>({time_comparison:bigCases.map(c=>({family:c.name.split('_')[0],scenario:c.name,seed:c.seed,
  metric:'coverage_seconds',ratio,candidate_seconds:600*ratio,baseline_seconds:600}))});
const big={qualified:false,flight_backend:'gpu_batch',model:{path:'/models/big'},episode_budget:{steps:12000},
  limits:{minimum_coverage:.95},scenarios:bigCases,
  reports:{teacher:{episodes:bigCases.map(c=>bigEpisode(c))},bc:{episodes:bigCases.map((c,i)=>bigEpisode(c,i!==4,610))},
    original_bc:{episodes:bigCases.map(c=>bigEpisode(c,true,640))}},
  flight_comparison:bigRows(610/600),dagger_comparison:{before:bigRows(640/600),after:bigRows(610/600)}};
const bigView=validationView(big);
assert.equal(bigView.tiles[0],'47 / 48');
assert.equal(bigView.notes[0],'Inspection 16 / 16 · Hover / Abort 15 / 16 · Viewpoints 16 / 16');
assert.match(bigView.scope,/^48 paired seeds · Inspection, Hover \/ Abort, Viewpoints/);
// Above 24 seeds the picker is one select grouped by family; a BC failure is named in its option.
const bigTrace=c=>({seed:c.seed,scenario:c.name,...series(0)});
const bigTask={history_id:'k:20261021_0900_bc_validate_0048'};
wb.traces.set(`${bigTask.history_id}|final`,{state:'ready',value:{available:true,stride_steps:30,seeds:bigCases.map(c=>c.seed),
  policies:{teacher:{dt_s:.1,episodes:bigCases.map(bigTrace)},bc:{dt_s:.1,episodes:bigCases.map(bigTrace)}},
  bc_minus_teacher:bigCases.map(c=>({seed:c.seed,step:[1,31,61],standoff_error_m:[0,0,0],speed_mps:[0,0,0],
    camera_pointing_error_deg:[0,0,0]}))}});
wb.renderValidation(bigTask,big,'final',false,'Final assessment');
const seedList=$('#bc-seed-picker').children;
assert.equal(seedList.length,1);assert.equal(seedList[0].id,'bc-seed-select');assert.equal(seedList[0].value,'0');
assert.deepEqual(seedList[0].children.map(group=>[group.label,group.children.length]),
  [['Inspection',16],['Hover / Abort',16],['Viewpoints',16]]);
assert.deepEqual(seedList[0].children[1].children.slice(0,2).map(option=>[option.text,option.value]),
  [['#2 · seed 1001','1'],['#5 · seed 1004 · BC not qualified','4']]);
assert.equal(calls.validation_coverage.at(-1).sets.length,15*2+2,'thin lines: the other 15 seeds of the same family');
wb.change({target:{id:'bc-seed-select',value:'4',dataset:{}}});
assert.equal(wb.traceSeed,4);assert.equal(seedList[0].value,'4');
assert.match($('#bc-trace-status').textContent,/Seed 1004 · maneuvers_2 .* Thin lines: 15 other Hover \/ Abort seeds;/);
assert.ok(calls.validation_coverage.at(-1).sets.slice(0,-2).every(set=>Number(set.id.split('-')[1])%3===1),
  'only maneuvers cases draw thin lines');
assert.equal($('#bc-watch-seed').textContent,'Watch seed #5 live →');
// Step 6 lists every paired seed of the model's assessment in its seed select.
wb.data.tasks.push({purpose:'training',validate_progress:big});
wb.live={policy:'bc',model:'/models/big',seed:'',custom:'',steps:'',inspection_mode:'total_nbv',segment_regions:['mirror']};
wb.renderLive();
assert.equal($('[data-live="seed"]').children.length,50,'default seed, 48 paired seeds and a custom seed');
assert.equal($('[data-live="seed"]').children[5].text,'#5 · Hover / Abort · 1004');

// ---- DAgger gap charts band 48 interleaved cases by family and keep every dot inside its band ----
const bigEffect=daggerEffect(big);
assert.deepEqual(bigEffect.groups.map(group=>[group.family,group.cases.length,group.cases.slice(0,2)]),
  [['nominal',16,[1,4]],['maneuvers',16,[2,5]],['viewpoint',16,[3,6]]]);
wb.renderDaggerEffect({history_id:'k:dagger-big',validate_progress:big},big.model);
const gapChart=$('#bc-chart-dagger_time').children;
assert.deepEqual(gapChart.filter(item=>item.tag==='text'&&/cases$/.test(item.textContent)).map(item=>item.textContent),
  ['Inspection · 16 cases','Hover / Abort · 16 cases','Viewpoints · 16 cases']);
const bandEdges=gapChart.filter(item=>'data-band' in item.attributes).map(item=>Number(item.attributes.x1));
assert.equal(bandEdges.length,2);
const dots=gapChart.filter(item=>item.tag==='circle');
assert.equal(dots.length,96,'a before and an after dot per case');
const band=x=>bandEdges.filter(edge=>x>edge).length;
dots.forEach(dot=>{const x=Number(dot.attributes.cx),family=dot.children[0].textContent.split(' · ')[1];
  assert.ok(x>46&&x<531);assert.equal(band(x),['Inspection','Hover / Abort','Viewpoints'].indexOf(family),
    'a dot sits in its family band');});
wb.daggerEffectSignature='';wb.renderDaggerEffect({history_id:'k:dagger-one',validate_progress:refinedComparison},{path:'/m'});
assert.deepEqual($('#bc-chart-dagger_time').children.filter(item=>item.tag==='text'&&/^case/.test(item.textContent))
  .map(item=>item.textContent),['case 1','case 2'],'one family keeps first and last case labels');
// The overview sends each round's BC rollout as counts (overview_view); a full rollout without them shows —.
wb.renderDaggerEffect({history_id:'k:dagger-rounds',dagger_progress:{round_results:[
  {round:1,new_samples:1200,training_samples:3400,validation_mse:.0071,rollout:{episode_count:96,qualified:89}},
  {round:2,new_samples:1300,training_samples:4700,validation_mse:.0065,rollout:{episode_count:96,episodes:[]}}]}},null);
assert.deepEqual($('#bc-dagger-rounds tbody').children.map(row=>row.children.map(cell=>cell.textContent)),
  [['1','89 / 96','1,200','3,400','0.007100'],['2','—','1,300','4,700','0.006500']]);
assert.equal($('#bc-dagger-rounds').hidden,false);

// ---- Long tables fold: 200 search sets show the latest 12 until Show all, which survives the redraw ----
const tableRows=table=>table.children[0].children[1].children;
const sets=Array.from({length:200},(_,i)=>({index:i,status:i%7?'Qualified':'Rejected',score:1-i/1000}));
wb.renderRanking('optimize',sets,{},true);
let [rankingHeading,rankingTable,rankingToggle]=$('#bc-ranking-optimize').children;
assert.equal(rankingHeading.textContent,'Candidate results');
assert.equal(tableRows(rankingTable).length,200);
assert.deepEqual(tableRows(rankingTable).filter(row=>!row.hidden).map(row=>row.children[0].textContent),
  Array.from({length:12},(_,i)=>String(189+i)),'the latest twelve sets stay in view');
assert.equal(rankingToggle.textContent,'Show all 200 rows');assert.equal(rankingToggle.dataset.rows,'ranking-optimize');
let redraws=0;wb.render=()=>{redraws++;};
await wb.click({target:{closest:()=>({dataset:{action:'rows',rows:'ranking-optimize'},disabled:false})}});
assert.equal(redraws,1);assert.ok(wb.expandedTables.has('ranking-optimize'));
wb.renderRanking('optimize',sets,{},true);
[,rankingTable,rankingToggle]=$('#bc-ranking-optimize').children;
assert.ok(tableRows(rankingTable).every(row=>!row.hidden));assert.equal(rankingToggle.textContent,'Show fewer rows');
await wb.click({target:{closest:()=>({dataset:{action:'rows',rows:'ranking-optimize'},disabled:false})}});
assert.equal(wb.expandedTables.has('ranking-optimize'),false);
wb.renderRanking('train',sets.slice(0,12),{},false);
assert.equal($('#bc-ranking-train').children.length,2,'twelve rows need no toggle');
// The held-out time comparison of a 48-seed teacher validation names each row's seed and folds after 12 rows.
const timeNode=new Node('held-out');
wb.renderTimeComparison(timeNode,{feasible:true,time_comparison:big.flight_comparison.time_comparison},'held-out');
const [timeTable,timeToggle]=timeNode.children;
assert.equal(tableRows(timeTable)[0].children[0].textContent,'Inspection · seed 1000 · Coverage target');
assert.equal(tableRows(timeTable).filter(row=>!row.hidden).length,12);
assert.equal(timeToggle.textContent,'Show all 48 rows');assert.equal(timeToggle.dataset.rows,'time-held-out');
console.log('BC stage 5 view: verdict, flight checks, per-seed traces, live hand-off, additive chart options and large-count views passed.');
