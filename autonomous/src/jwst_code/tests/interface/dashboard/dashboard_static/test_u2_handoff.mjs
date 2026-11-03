import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {BCWorkbench} from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';

const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js',import.meta.url),'utf8');
const html=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/index.html',import.meta.url),'utf8');
const formSource=source.slice(source.indexOf('function configToForm('),source.indexOf('\nfunction selectedChildren('));
const actionSource=source.slice(source.indexOf('async function action('),source.indexOf("\n$('#ja-play').addEventListener"));
assert.match(html,/id="ja-u2-handoff" type="checkbox"\s*\/>Export U2 handoff package/);
assert.match(html,/id="ja-group2-option"/);
assert.doesNotMatch(html,/id="ja-semantic-gt"/);

const nodes=new Map();
const $=selector=>{
  if(!nodes.has(selector))nodes.set(selector,{value:'',checked:false,disabled:false,min:0,max:360,dataset:{},
    selectedOptions:[{textContent:'JWST'}],querySelectorAll:()=>[],replaceChildren(){}});
  return nodes.get(selector);
};
const cadences=[1,10,50,100].map(value=>({value:String(value),checked:value===100}));
const retained=cadences.map(node=>({dataset:{keep:node.value},value:1}));
const $$=selector=>selector==='[name="ja-v2-cadence"]'?cadences:selector==='[data-keep]'?retained:[];
const select=selector=>selector==='[name="ja-v2-cadence"]:checked'?cadences.find(node=>node.checked):$(selector);
const defaults={controller:'scripted',scene:'group1',group1_scene_mode:'jwst',checkpoint:'',
  inspection_mode:'total_nbv',segment_regions:['mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli'],
  continuous:true,episode_length_steps:8000,episodes:1,wall_time_minutes:60,stream:true,u2_handoff:false,
  mission:{max_thrust_n:1,velocity_limit_mps:.5,angular_velocity_limit_radps:.1,max_torque_nm:1},
  capture:{enabled:true,archive:true,factory_root:'/factory',cadence_steps:100,
    keep_by_cadence:{1:1,10:3,50:3,100:5}}};
let learningActive=null;
const context=vm.createContext({$:select,$$,defaults,structuredClone,bindings:{},specs:[],motionProfiles:{},
  document:{createElement:()=>({dataset:{},append(){}}),createTextNode:text=>({textContent:text})},
  policy:'scripted',policies:['scripted','bc','ppo'].map(name=>({name})),inheritedFlightSettings:{},
  capabilities:{can_launch:true,controllers:{scripted:true,bc:true,ppo:true},live_capture:true},
  root:{},run:null,busy:false,previousScene:null,rotationDirty:false,rotationExact:.1,view:'group1',
  active:()=>context.run?.children?.some(child=>child.status.state==='running')||false,
  sessionOpen:()=>context.run?.session?.state==='idle',configuredSteps:c=>c.episode_length_steps,
  applyMotionRanges:()=>{},motionParameters:()=>({braking_distance_m:1,braking_angle_rad:.1}),
  text:(selector,value)=>{$(selector).textContent=value;},simulationDuration:()=> '800 s',
  refreshPolicyControls:()=>{},operatorControls:{update:()=>{}},chosen:()=>undefined,render:()=>{},
  workbench:{setPolicy:()=>{},activeTask:()=>learningActive,refreshHandoffControl:()=>{}}});
vm.runInContext(formSource,context);

// One selector controls both image deliveries and derives GT; legacy GT-only settings migrate to both.
for(const [option,gt] of [['optionA',false],['optionB',true],['both',true]]){
  const saved=structuredClone(defaults);saved.capture.option=option;saved.capture.semantic_gt=!gt;
  context.configToForm(saved);
  assert.equal($('#ja-group2-option').value,option);
  assert.equal(context.readForm().config.capture.option,option);
  assert.equal(context.readForm().config.capture.semantic_gt,gt);
  $('#ja-u2-handoff').checked=true;context.formChanged();
  assert.equal(context.readForm().config.u2_handoff,true,'Explicit B + U2 remains visible for shared validation');
}
for(const gt of [false,true]){
  const legacy=structuredClone(defaults);legacy.capture.semantic_gt=gt;
  context.configToForm(legacy);
  assert.equal(context.readForm().config.capture.option,gt?'both':'optionA');
}
for(const scene of ['simple','roman']){
  $('#ja-scene-select').value=scene;$('#ja-group2-option').value='both';context.formChanged();
  assert.equal($('#ja-group2-option').value,'optionA');
  assert.equal($('#ja-group2-option option[value="optionB"]').disabled,true);
  assert.equal($('#ja-group2-option option[value="both"]').disabled,true);
}
context.configToForm(defaults);context.formChanged();
assert.equal($('#ja-group2-option option[value="optionB"]').disabled,false);

// Old configurations with no field remain off; an explicit saved value is restored verbatim.
for(const value of [undefined,false,true]){
  const saved=structuredClone(defaults);
  if(value===undefined)delete saved.u2_handoff;else saved.u2_handoff=value;
  context.configToForm(saved);
  assert.equal($('#ja-u2-handoff').checked,value===true);
  assert.equal(context.readForm().config.u2_handoff,value===true);
}
$('#ja-u2-handoff').checked=false;
assert.equal(context.readForm().config.u2_handoff,false,'Unchecking overrides a restored true setting');
assert.equal(Object.hasOwn(context.inheritedFlightSettings,'u2_handoff'),false);

// U2 export is independent of photos, streaming and local capture capability.
for(const policy of ['scripted','bc']){
  context.policy=policy;
  for(const stream of [true,false])for(const capture of [true,false]){
    $('#ja-u2-handoff').checked=true;$('#ja-stream').checked=stream;$('#ja-capture').checked=capture;
    context.capabilities.live_capture=false;context.formChanged();
    const config=context.readForm().config;
    assert.equal(config.u2_handoff,true);
    assert.equal($('#ja-u2-handoff').disabled,false);
    if(!stream)assert.equal(config.capture.enabled,false);
  }
}
context.policy='ppo';context.formChanged();
assert.equal($('#ja-u2-handoff').checked,false);assert.equal($('#ja-u2-handoff').disabled,true);
assert.equal(context.readForm().config.u2_handoff,false);
context.policy='scripted';context.formChanged();
assert.equal($('#ja-u2-handoff').checked,false,'Changing controllers cannot opt in implicitly');
context.configToForm(defaults);
context.busy=true;context.refreshControls();assert.equal($('#ja-u2-handoff').disabled,true);
assert.equal($('#ja-group2-option').disabled,true);
context.busy=false;
for(const state of ['starting','closing']){
  context.run={session:{state},children:[]};context.refreshControls();
  assert.equal($('#ja-u2-handoff').disabled,true);
  assert.equal($('#ja-group2-option').disabled,true);
}
context.run={config:defaults,children:[{status:{state:'running'}}]};context.refreshControls();
assert.equal($('#ja-u2-handoff').disabled,true);
assert.equal($('#ja-group2-option').disabled,true);
context.run=null;learningActive={state:'running'};context.refreshControls();
assert.equal($('#ja-u2-handoff').disabled,true);
learningActive=null;context.refreshControls();assert.equal($('#ja-u2-handoff').disabled,false);
assert.equal($('#ja-group2-option').disabled,false);

// Ordinary BC live flights mirror the shared U2 choice. GPU learning has its own fixed request.
const wb=Object.create(BCWorkbench.prototype);
const requests=[];
Object.assign(wb,{$,root:{querySelector:$},busy:false,isFlightActive:context.active,
  getHandoff:()=>$('#ja-u2-handoff').checked,
  setHandoff:enabled=>{$('#ja-u2-handoff').checked=enabled;context.formChanged();},
  settings:{u2_handoff:true},data:{tasks:[]},selections:{},cancelRequested:new Set(),
  live:{policy:'bc',model:'/saved/model',seed:'',custom:'',steps:''},
  inputs:()=>({model:'/saved/model'}),pipelinePlan:()=>({settings:{u2_handoff:true}}),
  persistHistory:()=>{},lock:()=>{},renderMonitors:()=>{},refresh:async()=>{},
  message:(_message,error)=>{assert.ok(!error,_message);},
  onFlight:()=>{},mission:{scrollIntoView:()=>{}},
  request:async(path,body)=>{requests.push({path,body});return {id:'submitted',state:'completed',stages:['validate']};}});
$('#bc-start-at').value='optimize';
const click=action=>wb.click({target:{closest:()=>({dataset:{action},disabled:false})}});
for(const enabled of [true,false]){
  wb.input({target:{id:'bc-u2-handoff',checked:enabled}});wb.refreshHandoffControl();
  assert.equal($('#ja-u2-handoff').checked,enabled);assert.equal($('#bc-u2-handoff').checked,enabled);
  for(const stage of ['optimize','collect','train','dagger','validate','all']){
    await click(stage);
    const request=requests.at(-1);assert.equal(request.path,'/api/learning');
    assert.equal(request.body.settings.u2_handoff,false,'GPU learning does not inherit ordinary-flight U2');
    assert.equal(request.body.settings.flight_backend,'gpu_batch');
    assert.equal(request.body.run_all,stage==='all');
  }
  await click('live');
  assert.deepEqual(requests.at(-1),{path:'/api/learning/playback',body:{path:'/saved/model',policy:'bc',u2_handoff:enabled,
    region_history:false}});   // a model without component regions records no 8-region coverage
}
wb.data.tasks=[{state:'running'}];wb.refreshHandoffControl();assert.equal($('#bc-u2-handoff').disabled,true);
wb.data.tasks=[];wb.busy=true;wb.refreshHandoffControl();assert.equal($('#bc-u2-handoff').disabled,true);
wb.busy=false;$('#ja-u2-handoff').disabled=true;wb.refreshHandoffControl();
assert.equal($('#bc-u2-handoff').disabled,true);
$('#ja-u2-handoff').disabled=false;wb.refreshHandoffControl();assert.equal($('#bc-u2-handoff').disabled,false);

// Restarting a BC session preserves model parameters while honoring the new explicit export choice.
context.run={id:'bc-session',config:{...structuredClone(defaults),controller:'bc',checkpoint:'/saved/model',u2_handoff:true},
  session:{state:'idle'},children:[]};
context.policy='bc';$('#ja-u2-handoff').checked=false;
let posted;
Object.assign(context,{request:async(_path,body)=>{posted=body;return context.run;},
  refreshControls:()=>{},lifecycleRequest:()=>{},message:()=>{},poll:()=>{}});
vm.runInContext(actionSource,context);await context.action();
assert.equal(posted.command,'start');assert.equal(posted.config.u2_handoff,false);
assert.equal(posted.config.checkpoint,'/saved/model');assert.equal(context.run.config.u2_handoff,true);
console.log('A/B/both selector, legacy GT, scene eligibility, U2 independence, locks, BC and restart checks passed.');
