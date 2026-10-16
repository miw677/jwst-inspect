import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {motionParameters,maneuverRewardFields,controlSliderState} from '../../../../interface/dashboard/dashboard_static/parameters.js';

const inspection={minimum:.4,maximum:.8,step:.1,group:'speeds'};
for(const [limit,max] of [[.4,.4],[.45,.4],[.55,.5],[.65,.6],[.8,.8]]) {
  assert.deepEqual(controlSliderState(inspection,.8,limit),{min:.4,max,step:.1,value:max});
  assert.equal(controlSliderState(inspection,.1,limit).value,.4);
}
assert.deepEqual(controlSliderState({...inspection,minimum:.1},.05,.55),{min:.1,max:.5,step:.1,value:.1});
assert.equal(controlSliderState({minimum:.05,maximum:.8,step:.01,group:'speeds'},.55,.55).value,.55);

// Range inputs sanitize each assignment immediately. Expanding max later cannot recover a clipped value.
function rangeField(min,max,step,value) {
  const state={min,max,step,value};
  const field={parentElement:{querySelectorAll:()=>[]}};
  for(const key of ['min','max','step','value'])Object.defineProperty(field,key,{
    get:()=>String(state[key]),set:value=>{
      state[key]=Number(value);
      const upper=Math.max(state.min,state.max);
      const index=Math.round((Math.max(state.min,Math.min(upper,state.value))-state.min)/state.step);
      const last=Math.floor((upper-state.min+1e-10)/state.step);
      state.value=Number((state.min+Math.min(index,last)*state.step).toPrecision(12));
    }
  });
  return field;
}
const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js',import.meta.url),'utf8');
const formHelpers=source.slice(source.indexOf('function applyMotionRanges('),source.indexOf('\nfunction readForm('));
const formChanged=source.slice(source.indexOf('function formChanged('),source.indexOf('\nfunction refreshControls('));
function formFixture(scene='group1') {
  const commandIds=['ja-command-approach','ja-command-orbit','ja-command-abort'];
  const commandNames=['approach_speed_mps','orbit_speed_mps','abort_speed_mps'];
  const bindings={'mission.velocity_limit_mps':'ja-speed','mission.max_thrust_n':'ja-thrust',
    'mission.max_torque_nm':'ja-torque',...Object.fromEntries(commandNames.map((name,i)=>['scripted.'+name,commandIds[i]]))};
  const profiles=Object.fromEntries(['simple','group1'].map(scene=>{
    const inspector=scene==='group1',speeds=[.6,inspector?.5:.65,.8];
    return [scene,{speed_default_mps:.8,angular_default_radps:Math.PI/18,thrust_default_n:8,torque_default_nm:6,
      approach_default_mps:speeds[0],inspection_default_mps:speeds[1],abort_default_mps:speeds[2],controls:{
        velocity_limit_mps:{minimum:.4,maximum:.8,step:.01,value:.8,group:'limits'},
        max_thrust_n:{minimum:3,maximum:12,step:.05,value:8,group:'actuators'},
        max_torque_nm:{minimum:1.5,maximum:8,step:.05,value:6,group:'actuators'},
        angular_velocity_limit_radps:{minimum:Math.PI/36,maximum:Math.PI/18,step:Math.PI/18000,
          value:Math.PI/18,group:'limits'},
        ...Object.fromEntries(commandNames.map((name,i)=>[name,{minimum:inspector?(i===1?.4:.1):.05,
          maximum:.8,step:inspector?.1:.01,value:speeds[i],group:'speeds'}]))}}];
  }));
  const elements=new Map();
  const $=selector=>{
    if(!elements.has(selector))elements.set(selector,{value:'',checked:false,selectedOptions:[{textContent:'Test scene'}],
      replaceChildren:(...children)=>{elements.get(selector).children=children;}});
    return elements.get(selector);
  };
  for(const [path,id] of Object.entries(bindings)){
    const item=profiles[scene].controls[path.split('.').at(-1)];
    elements.set('#'+id,rangeField(item.minimum,item.maximum,item.step,item.value));
  }
  elements.set('#ja-rotation',rangeField(5,10,.01,10));
  $('#ja-scene-select').value=scene==='simple'?'simple':'jwst';
  const config={scene,controller:'scripted',checkpoint:'',episode_length_steps:8000,group1_scene_mode:'jwst',
    inspection_mode:'total_nbv',segment_regions:['mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli'],
    mission:{velocity_limit_mps:.8,max_thrust_n:8,max_torque_nm:6,angular_velocity_limit_radps:Math.PI/18},
    scripted:{approach_speed_mps:.6,orbit_speed_mps:profiles[scene].inspection_default_mps,abort_speed_mps:.8},
    capture:{enabled:false,archive:false,cadence_steps:100,keep_by_cadence:{100:1},factory_root:''},stream:false};
  const context=vm.createContext({$, $$:()=>[],controlSliderState,bindings,motionProfiles:profiles,previousScene:scene,
    document:{createElement:()=>({dataset:{},append(){}}),createTextNode:text=>({textContent:text})},
    defaults:config,capabilities:{},configuredSteps:c=>c.episode_length_steps,
    getPath:(obj,path)=>path.split('.').reduce((obj,key)=>obj?.[key],obj),
    rotationExact:Math.PI/18,rotationDirty:false,policy:'scripted',view:scene,inheritedFlightSettings:{},
    specs:[],run:{},active:()=>false,text:()=>{},refreshControls:()=>{},simulationDuration:()=>'',
    readForm:()=>({config:{...config,mission:{...config.mission,velocity_limit_mps:Number($('#ja-speed').value)}},
      motion:{braking_distance_m:1,braking_angle_rad:.1}})});
  vm.runInContext(formHelpers+'\n'+formChanged,context);
  return {context,$,config,commandIds,values:()=>commandIds.map(id=>Number($('#'+id).value))};
}
for(const scene of ['group1','simple']){
  const form=formFixture(scene);
  form.$('#ja-speed').value=.4;form.context.formChanged();
  assert.deepEqual(form.values(),[.4,.4,.4]);
  form.context.configToForm(form.config);
  assert.deepEqual(form.values(),[.6,scene==='group1'?.5:.65,.8]);
  assert.equal(Number(form.$('#ja-rotation').max),10);
  assert.equal(Number(form.$('#ja-rotation').value),10);
  assert.equal(form.context.rotationDirty,false);
  form.context.configToForm({...form.config,u2_handoff:false});
  assert.equal(form.$('#ja-u2-handoff').checked,false);
  form.context.configToForm({...form.config,u2_handoff:true});
  assert.equal(form.$('#ja-u2-handoff').checked,true);
  form.context.configToForm({...form.config,region_history_enabled:true});
  assert.equal(form.$('#ja-region-history-enabled').checked,scene==='group1');
  form.context.configToForm({...form.config,segment_regions:null,segment_coverage_target:'retired'});
  assert.equal(form.$('#ja-segment-threshold').value,95,'Invalid inactive drafts do not break Total settings display');
  form.$('#ja-speed').value=.55;form.context.formChanged();
  assert.deepEqual(form.values(),scene==='group1'?[.5,.5,.5]:[.55,.55,.55]);
  form.$('#ja-speed').value=.4;form.context.formChanged();
  const target=scene==='group1'?'simple':'group1';
  form.$('#ja-scene-select').value=target==='simple'?'simple':'roman';
  form.context.formChanged();
  assert.deepEqual(form.values(),[.6,target==='group1'?.5:.65,.8]);
  assert.equal(Number(form.$('#ja-command-orbit').step),target==='group1'?.1:.01);
}
{
  const form=formFixture();
  form.context.configToForm({...form.config,inspection_mode:'segment_total_nbv',
    segment_planning_mode:'global',segment_completion_rule:'aggregate'});
  assert.equal(form.context.inheritedFlightSettings.segment_planning_mode,'global');
  assert.equal(form.context.inheritedFlightSettings.segment_completion_rule,'aggregate',
    'Loading archived settings must reach backend migration validation rather than silently changing task semantics');
}

// An active CLI flight initially selected from history must replace default stream/capture checkboxes.
const selectRun=source.slice(source.indexOf('function selectRun('),source.indexOf('\nfunction clearImages('));
{
  const form=formFixture();
  Object.assign(form.context,{selectionVersion:0,displayedEpisode:null,series:{},lastImageKey:'',
    Series:class {},clearImages:()=>{},render:()=>{},updateLifecycle:()=>{}});
  vm.runInContext("function active(){return !!run?.children.some(c=>c.status.state==='running');}\n"+selectRun,form.context);
  form.$('#ja-stream').checked=true;form.$('#ja-capture').checked=true;
  form.context.selectRun({config:form.config,children:[{scene:'group1',status:{state:'running'}}]});
  assert.equal(form.$('#ja-stream').checked,false);
  assert.equal(form.$('#ja-capture').checked,false);
  const live={...form.config,stream:true,capture:{...form.config.capture,enabled:true}};
  form.context.selectRun({config:live,children:[{scene:'group1',status:{state:'running'}}]});
  assert.equal(form.$('#ja-stream').checked,true);
  assert.equal(form.$('#ja-capture').checked,true);
  // A saved result doesn't silently overwrite settings prepared for the next run.
  form.context.selectRun({config:form.config,children:[{scene:'group1',status:{state:'completed'}}]});
  assert.equal(form.$('#ja-stream').checked,true);
  form.context.policy='bc';
  form.context.selectRun({config:form.config,children:[{scene:'group1',status:{state:'running'}}]});
  assert.equal(form.context.policy,'bc');
}

assert.equal(maneuverRewardFields.length,8);
assert.equal(new Set(maneuverRewardFields.map(field=>field.path)).size,8);
for(const field of maneuverRewardFields) {
  const failure=field.path.endsWith('_failure');
  assert.deepEqual([field.min,field.max,field.base,field.step],failure?[-50,0,-10,1]:[0,50,10,1]);
}

for(const [force,speed,torque,distance] of [
  [.5,1,.05,12.1],[1,1,.1,6.1],[.5,.5,.05,3.1],[1,.5,.1,1.6],[.75,.75,.075,4.6]
]) {
  const value=motionParameters(force,speed,10*Math.PI/180,null,torque);
  assert.equal(value.torque_nm,torque);
  assert.ok(Math.abs(value.braking_distance_m-distance)<1e-12);
}
for(const force of [.5,.75,1])for(const degrees of [5,15,20]) {
  const omega=degrees*Math.PI/180,value=motionParameters(force,1,omega,null,force*.1);
  assert.ok(Math.abs(value.braking_angle_rad-(.8*omega**2/(2*force*.1)+2*Math.PI/180))<1e-12);
  assert.ok(!('angular_max_degps' in value));
}
assert.ok(Math.abs(motionParameters(.5,.8).braking_angle_rad*180/Math.PI-15.962634015954638)<1e-12);
const physical={mass_kg:144.1271844335633,inertia_kgm2:47.65612023311152,
  thrust_default_n:.0125,torque_default_nm:.028167042874533817,braking_reserve:.8,delay_s:.25};
const coldGas=motionParameters(.0125,.026058606790324807,.012847243664419531,physical,physical.torque_default_nm);
assert.ok(Math.abs(coldGas.braking_distance_m-5)<1e-12);
assert.ok(Math.abs(coldGas.braking_angle_rad-(12*Math.PI/180+.012847243664419531*.25))<1e-12);
assert.ok(Math.abs(motionParameters(.00625,.026058606790324807,.012847243664419531,physical).torque_nm-
  physical.torque_default_nm)<1e-12);
// Emit every slider combination for comparison with backend-derived run settings.
const ideal={mass_kg:144.1271844335633,inertia_kgm2:47.65612023311152,
  thrust_default_n:6.00529935139847,torque_default_nm:2.9785075145694697,braking_reserve:1,delay_s:.2};
assert.ok(Math.abs(motionParameters(ideal.thrust_default_n,.8,10*Math.PI/180,ideal).braking_distance_m-7.94)<1e-12);
assert.ok(Math.abs(motionParameters(ideal.thrust_default_n/2,.8,10*Math.PI/180,ideal).braking_distance_m-15.62)<1e-12);
const grid=[];
for(let f=50;f<=100;f+=5)for(let v=50;v<=100;v+=5)for(const omega of [.25,5*Math.PI/180,10*Math.PI/180,20*Math.PI/180])
  grid.push({force:f/100,speed:v/100,omega,...motionParameters(f/100,v/100,omega,null,f/1000)});
process.stdout.write(JSON.stringify(grid)+'\n');

// Independent torque changes angular braking without changing translation braking.
const first=motionParameters(6,.8,10*Math.PI/180,ideal,3),second=motionParameters(6,.8,10*Math.PI/180,ideal,1.5);
assert.equal(first.braking_distance_m,second.braking_distance_m);assert.ok(second.braking_angle_rad>first.braking_angle_rad);
