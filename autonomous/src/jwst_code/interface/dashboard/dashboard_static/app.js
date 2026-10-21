import {setupParameters,motionParameters,setupPolicyControls,refreshPolicyControls,maneuverRewardFields,controlSliderState} from './parameters.js';
import {Series,fields,simTime,chartSeries,coverageStatus,flightSteps,freshRegionVisit,regionNames,
  regionVisits,selectedRegionVisit,regionHistorySeries} from './telemetry.js';
import {TelemetryChart} from './charts.js';
import {overviewState} from './stream_state.js';
import {BCWorkbench} from './bc_workbench.js';
import {setupFlightControls} from './flight_controls.js';
import {deliveryDetails,captureDetails} from './handoff_view.js';
import {renderGate,inspectionStatus} from './gate_view.js';

const root=document.getElementById('jwst-autonomous-preview-v5');
const $=s=>root.querySelector(s), $$=s=>[...root.querySelectorAll(s)];
const operatorControls=setupFlightControls(root,async(command,parameters={})=>{
  if(!run)throw Error('Select a running flight');
  try{await request(`/api/runs/${run.id}/control`,{command,...parameters});}
  catch(error){message(error.message,true);throw error;}
});
const text=(s,v)=>{$(s).textContent=v;};
let specs=[],policies=[];
const terminal=new Set(['completed','stopped','failed','cancelled','interrupted']);
const names={simple:'Simple',group1:'Group 1',both:'Archived comparison'};
function sceneName(scene,config=run?.config||{group1_scene_mode:$('#ja-scene-select').value}){
  return scene==='group1'?({jwst:'JWST',roman:'Roman',solar:'Solar'}[config?.group1_scene_mode]||names.group1):names[scene];
}
const colors={simple:'#91cd21',group1:'#65a9ff'};
let scoreRangeMode='detail';
let coverageView=null,coverageVisit='latest';
const charts=Object.fromEntries(Object.keys(fields).map(key=>[key,new TelemetryChart($('#ja-plot-'+key),key,
  key==='reward'?{tooltip:$('#ja-score-tooltip'),rangeNote:$('#ja-score-range-note')}:{})]));
const bindings={
 'mission.coverage_half_angle_deg':'ja-coverage-angle',
 'mission.nbv_travel_weight':'ja-nbv-travel','mission.nbv_goal_tolerance_deg':'ja-nbv-tolerance',
 'mission.max_thrust_n':'ja-thrust',
 'mission.max_torque_nm':'ja-torque',
 'mission.velocity_limit_mps':'ja-speed',
 'reward.coverage':'ja-reward-coverage','reward.standoff':'ja-reward-standoff','reward.effort':'ja-reward-effort','reward.safety':'ja-reward-safety','reward.speed':'ja-reward-speed',
 'reward.attitude_effort':'ja-reward-attitude-effort',
 ...Object.fromEntries(maneuverRewardFields.map(field=>[field.path,field.id])),
 'episode_length_steps':'ja-steps','episodes':'ja-episodes','seed':'ja-seed','gpu_slices':'ja-gpu-slices'
};
let defaults,capabilities,token,policy='',view='group1',run=null,series={},runs=[],busy=false,polling=false,rotationExact=10*Math.PI/180,rotationDirty=false;
let selectionVersion=0,lastImageKey='',imageBusy=false;
let pendingLifecycle=null;
let displayedEpisode=null;
let motionProfiles={}, previousScene=null;
let workbench=null;
let inheritedFlightSettings={};
const getPath=(obj,path)=>path.split('.').reduce((o,k)=>o?.[k],obj);
function setPath(obj,path,v){const parts=path.split('.'),key=parts.pop();parts.reduce((o,k)=>o[k],obj)[key]=v;}
async function request(path,body,retryToken=true) {
  const response=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-JWST-Token':token},body:JSON.stringify(body)});
  const value=await response.json();
  // This exact denial happens before the API dispatches an action. Never retry ambiguous/network failures.
  if(body!==undefined&&retryToken&&response.status===403&&value.error==='Missing dashboard request token') {
    const boot=await request('/api/config');
    if(typeof boot.token!=='string'||!boot.token)throw Error('Could not refresh dashboard access. Reload the page.');
    token=boot.token;
    return request(path,body,false);
  }
  if(!response.ok){const error=Error(value.error||response.statusText);error.run_id=value.run_id;throw error;}return value;
}
function message(value,error=false){pendingLifecycle=null;text('#ja-action-status',value);$('#ja-action-status').classList.toggle('ja-error',error);}
function active(){return !!run?.children.some(c=>!terminal.has(c.status.state));}
function sessionOpen(){return ['starting','running','paused','idle','closing'].includes(run?.session?.state);}
function lifecycleState(value){
  const session=value?.session?.state,states=(value?.children||[]).map(c=>c.status?.state||c.state);
  if(['closing','closed','failed'].includes(session))return session;
  if(states.includes('failed'))return 'failed';
  if(states.includes('paused'))return 'paused';
  if(states.includes('running'))return 'running';
  if(session==='idle')return 'idle';
  if(session==='starting'||states.includes('starting'))return 'starting';
  if(states.some(state=>!terminal.has(state)))return 'queued';
  return value?'ended':'';
}
function lifecycleRequest(command,label,previousRunId=null){message(label);pendingLifecycle={command,previousRunId};}
function updateLifecycle(previous){
  const state=lifecycleState(run);
  if($('#ja-action-status').classList.contains('ja-error'))return;
  if(pendingLifecycle){
    const applied={start:['running','paused'],pause:['paused','idle','ended'],
      resume:['running','idle','ended'],stop:['idle','ended'],close_session:['closed']};
    const restarting=pendingLifecycle.command==='start'&&pendingLifecycle.previousRunId;
    if(restarting&&run.id===pendingLifecycle.previousRunId&&!['failed','closed'].includes(state))return;
    const newFlightEnded=pendingLifecycle.command==='start'&&['idle','ended'].includes(state)&&run.id!==pendingLifecycle.previousRunId;
    if(!newFlightEnded&&!['failed','closed'].includes(state)&&!applied[pendingLifecycle.command].includes(state))return;
  }else if(state===lifecycleState(previous))return;
  const labels={queued:'Waiting for workstation resources',starting:'Starting the inspection runtime…',
    running:'Running · flight records are being saved.',paused:'Paused · Resume to continue.',
    idle:'Flight ended · results saved. Ready to start again.',ended:'Run ended · recorded results are saved.',
    closing:'Closing session · releasing GPU',closed:'Session closed · GPU released.',
    failed:'Run ended with a worker error; inspect the run log.'};
  if(labels[state])message(labels[state],state==='failed');
}
const configuredSteps=c=>c.episode_length_steps??c.duration_minutes*600;
function simulationDuration(steps) {
  if(!Number.isInteger(steps)||steps<1)return '—';
  const seconds=Number((steps*.1).toFixed(1)),minutes=Math.floor(seconds/60),rest=Number((seconds%60).toFixed(1));
  return minutes?(minutes+' min'+(rest?' '+rest+' s':'')):seconds+' s';
}
function applyMotionRanges(profile,speedLimitValue=Number($('#ja-speed').value)) {
  if(!profile)return;
  const controls=profile.controls||{};
  const speedLimit=controls.velocity_limit_mps
    ?controlSliderState(controls.velocity_limit_mps,speedLimitValue).value:null;
  for(const [path,id] of Object.entries({...bindings,'mission.angular_velocity_limit_radps':'ja-rotation'})){
    const item=controls[path.split('.').at(-1)];if(!item)continue;
    const scale=id==='ja-rotation'?180/Math.PI:1;
    const field=$('#'+id);if(!field)continue;
    const state=controlSliderState(item,Number(field.value)/scale,speedLimit);
    // Converted radian bounds can fall microscopically below the exact degree step (10 becomes 9.99).
    const precision=id==='ja-rotation'?10:12;
    const min=Number((state.min*scale).toPrecision(precision)),max=Number((state.max*scale).toPrecision(precision));
    const base=item.value*scale;
    const step=Number((state.step*scale).toPrecision(12)),unit=id==='ja-rotation'?' °/s':' '+item.unit;
    field.min=min;field.max=max;field.step=step;field.value=Number((state.value*scale).toPrecision(precision));
    const labels=field.parentElement.querySelectorAll('.ja-slider-meta span');
    const digits=id==='ja-nbv-travel'?3:2;
    [min.toFixed(digits)+unit,`Default ${base.toFixed(digits)}`,max.toFixed(digits)+unit].forEach((value,i)=>{if(labels[i])labels[i].textContent=value;});
  }
}
function configToForm(c) {
  c={...c,episode_length_steps:configuredSteps(c)};
  inheritedFlightSettings={continuous:c.continuous??defaults.continuous,survey_mode:c.survey_mode??'directional',
    segment_planning_mode:c.segment_planning_mode??'sequential',segment_completion_rule:c.segment_completion_rule??'per_region'};
  applyMotionRanges(motionProfiles[c.scene==='both'?view:c.scene],c.mission.velocity_limit_mps);
  for(const [path,id] of Object.entries(bindings)) $('#'+id).value=getPath(c,path)??(path==='reward.attitude_effort'?0:getPath(defaults,path));
  rotationExact=c.mission.angular_velocity_limit_radps;rotationDirty=false;
  $('#ja-rotation').value=rotationExact*180/Math.PI;
  policy=c.controller;$('#ja-checkpoint').value=c.checkpoint;
  const scene=c.scene==='both'?view:c.scene;
  previousScene=scene;
  const profile=motionProfiles[scene];
  $('#ja-thrust').value=c.mission.max_thrust_n??profile?.thrust_default_n;
  $('#ja-scene-select').value=scene==='simple'?'simple':(c.group1_scene_mode??defaults.group1_scene_mode);
  $('#ja-inspection-mode').value=c.inspection_mode??'total_nbv';
  $('#ja-region-history-enabled').checked=c.region_history_enabled===true;
  const selected=Array.isArray(c.segment_regions)?c.segment_regions:defaults.segment_regions;
  $('#ja-segment-regions').replaceChildren(...defaults.segment_regions.map(name=>{
    const label=document.createElement('label');label.className='ja-field';
    const input=document.createElement('input');input.type='checkbox';input.value=name;
    input.dataset.segmentRegion=name;input.checked=selected.includes(name);
    label.append(input,document.createTextNode(' '+name.replaceAll('_',' ')));return label;
  }));
  $('#ja-segment-threshold').value=100*(Number.isFinite(c.segment_coverage_target)?c.segment_coverage_target:.95);
  $('#ja-solar-dynamics').checked=c.solar_dynamics??false;
  $('#ja-capture').checked=c.capture.enabled&&capabilities?.live_capture!==false;$('#ja-archive').checked=c.capture.archive;
  $('#ja-u2-handoff').checked=c.u2_handoff===true;
  $('#ja-group2-option').value=c.capture.option||(c.capture.semantic_gt?'both':'optionA');
  $('#ja-factory').value=c.capture.factory_root;$('#ja-stream').checked=c.stream;
  $('#ja-gpu-time-override').checked=c.wall_time_override??(c.wall_time_minutes!==60);
  $('#ja-gpu-time').value=c.wall_time_minutes??60;
  $$('[name="ja-v2-cadence"]').forEach(n=>n.checked=Number(n.value)===c.capture.cadence_steps);
  $$('[data-keep]').forEach(n=>n.value=c.capture.keep_by_cadence[n.dataset.keep]);
  formChanged();
}
function readForm() {
  const c=structuredClone(defaults);
  Object.assign(c,inheritedFlightSettings);
  const scene=$('#ja-scene-select').value;
  c.scene=scene==='simple'?'simple':'group1';
  for(const [path,id] of Object.entries(bindings)) setPath(c,path,Number($('#'+id).value));
  c.mission.angular_velocity_limit_radps=rotationDirty?Number($('#ja-rotation').value)*Math.PI/180:rotationExact;
  const linked=motionParameters(c.mission.max_thrust_n,c.mission.velocity_limit_mps,
    c.mission.angular_velocity_limit_radps,motionProfiles[c.scene],c.mission.max_torque_nm);
  for(const form of policies) {
    for(const [path,key] of Object.entries(form.linked_fields||{}))setPath(c,path,linked[key]);
    for(const [path,value] of Object.entries(form.fixed_linked_fields||{}))setPath(c,path,value);
  }
  c.controller=policy;c.checkpoint=policies.find(item=>item.name===policy)?.checkpoint?$('#ja-checkpoint').value.trim():'';
  c.group1_scene_mode=scene==='simple'?defaults.group1_scene_mode:scene;
  c.inspection_mode=$('#ja-inspection-mode').value;
  c.region_history_enabled=$('#ja-region-history-enabled').checked;
  c.inspection_target='whole';c.survey_mode='directional';
  c.segment_regions=$$('[data-segment-region]:checked').map(n=>n.value);
  c.segment_coverage_target=Number($('#ja-segment-threshold').value)/100;
  c.solar_dynamics=scene==='solar'&&$('#ja-solar-dynamics').checked;
  c.capture.enabled=$('#ja-capture').checked;c.capture.archive=$('#ja-archive').checked;
  c.capture.option=$('#ja-group2-option').value;c.capture.semantic_gt=['optionB','both'].includes(c.capture.option);
  c.u2_handoff=['scripted','bc'].includes(policy)&&$('#ja-u2-handoff').checked;
  c.capture.factory_root=$('#ja-factory').value.trim();c.capture.cadence_steps=Number($('[name="ja-v2-cadence"]:checked').value);
  $$('[data-keep]').forEach(n=>c.capture.keep_by_cadence[n.dataset.keep]=Number(n.value));
  c.stream=$('#ja-stream').checked;
  c.wall_time_override=$('#ja-gpu-time-override').checked;
  c.wall_time_minutes=c.wall_time_override?Number($('#ja-gpu-time').value):60;
  if(!c.stream)c.capture.enabled=false;
  return {config:c,motion:linked};
}
function formChanged() {
  if(!defaults)return;
  $('#ja-solar-dynamics-field').hidden=$('#ja-scene-select').value!=='solar';
  const partition=$('#ja-stream').checked?'interactive':'batch';
  const gpuMax=capabilities?.gpu_limits?.partitions?.[partition]?.max_slices_per_job;
  if(gpuMax){$('#ja-gpu-slices').max=gpuMax;text('#ja-gpu-resources .ja-gpu-maximum',`/ ${gpuMax}`);}
  text('#ja-gpu-resources .ja-gpu-default',partition==='batch'&&capabilities?.automatic_gpu_plan?'Default: automatic':'Default: 60 min');
  const scene=$('#ja-scene-select').value==='simple'?'simple':'group1', profile=motionProfiles[scene];
  if(profile){
    const old=motionProfiles[previousScene];
    const oldActuators={thrust:Number($('#ja-thrust').value),torque:Number($('#ja-torque').value)};
    const sceneChanged=old&&previousScene!==scene;
    applyMotionRanges(profile,sceneChanged?profile.speed_default_mps:undefined);
    if(sceneChanged){
      for(const [id,prefix] of [['ja-thrust','thrust'],['ja-torque','torque']]){
        const field=$('#'+id),item=profile.controls[id==='ja-thrust'?'max_thrust_n':'max_torque_nm'];
        const scaled=oldActuators[prefix]/old[`${prefix}_default_${prefix==='thrust'?'n':'nm'}`]*item.value;
        field.value=Number(Math.max(item.minimum,Math.min(item.maximum,Math.round(scaled/item.step)*item.step)).toPrecision(12));
      }
      $('#ja-speed').value=profile.speed_default_mps;rotationExact=profile.angular_default_radps;rotationDirty=false;
      $('#ja-rotation').value=rotationExact*180/Math.PI;
      for(const id of ['ja-command-approach','ja-command-orbit','ja-command-abort']){
        const key=id==='ja-command-approach'?'approach_default_mps':id==='ja-command-orbit'?'inspection_default_mps':'abort_default_mps';
        $('#'+id).value=profile[key];
      }
      applyMotionRanges(profile);
    }
  }
  previousScene=scene;
  const regionalAvailable=scene==='group1'&&policy==='scripted'&&$('#ja-scene-select').value!=='roman';
  const gtAvailable=scene==='group1'&&$('#ja-scene-select').value!=='roman';
  for(const option of ['optionB','both'])$('#ja-group2-option option[value="'+option+'"]').disabled=!gtAvailable;
  if(!gtAvailable)$('#ja-group2-option').value='optionA';
  $('#ja-inspection-mode option[value="segment_total_nbv"]').disabled=!regionalAvailable;
  if(!regionalAvailable)$('#ja-inspection-mode').value='total_nbv';
  if(!regionalAvailable&&!active())$('#ja-region-history-enabled').checked=false;
  $('#ja-region-history-field').hidden=!regionalAvailable;
  $('#ja-region-history-recording').hidden=!regionalAvailable;
  $('#ja-segment-settings').hidden=!regionalAvailable;
  if(!$('#ja-stream').checked)$('#ja-capture').checked=false;
  if(!['scripted','bc'].includes(policy))$('#ja-u2-handoff').checked=false;
  const angular=$('#ja-rotation'),max=Number(angular.max),min=Number(angular.min);
  const selected=rotationDirty?Number(angular.value):rotationExact*180/Math.PI;
  if(selected>max||selected<min){angular.value=Math.max(min,Math.min(max,selected));rotationDirty=true;}
  const {config:c,motion:linked}=readForm(),steps=c.episode_length_steps,cadence=c.capture.cadence_steps;
  text('#ja-thrust-output',c.mission.max_thrust_n.toFixed(2)+' N');
  text('#ja-torque-output',c.mission.max_torque_nm.toFixed(2)+' N·m');
  text('#ja-braking-output',linked.braking_distance_m.toFixed(2)+' m');
  const angleDeg=linked.braking_angle_rad*180/Math.PI;
  text('#ja-braking-angle-output',angleDeg.toFixed(2)+' °');
  text('#ja-speed-output',c.mission.velocity_limit_mps.toFixed(2)+' m/s');
  text('#ja-rotation-output',(c.mission.angular_velocity_limit_radps*180/Math.PI).toFixed(2)+' °/s');
  for(const spec of specs) {
    const value=Number($('#'+spec.id).value);
    text('#'+spec.id+'-output',value.toFixed(spec.digits)+' '+spec.unit);
    const example=$('[data-example-for="'+spec.id+'"]');
    if(example)example.textContent=spec.example(value);
  }
  text('#ja-derived-time',simulationDuration(steps)+' simulated');
  text('#ja-scene-execution','One '+$('#ja-scene-select').selectedOptions[0].textContent+' task.');
  text('#ja-estimate-heading','Per '+steps.toLocaleString()+' steps');
  $$('[data-estimate]').forEach(n=>n.textContent=Math.ceil(steps/Number(n.dataset.estimate)).toLocaleString()+' pairs');
  $$('[data-cadence-row]').forEach(n=>n.dataset.active=String(Number(n.dataset.cadenceRow)===cadence));
  const count=Math.ceil(steps/cadence),keep=c.capture.keep_by_cadence[cadence];
  text('#ja-estimate-summary',capabilities?.live_capture===false?'RT / PT capture requires the workstation GPU worker':!c.stream?'Capture is off · enable Live WebRTC to capture RT / PT images':!c.capture.enabled?'Automatic capture off · Take photo remains available during live flight':c.capture.archive?`Up to ${count.toLocaleString()} pairs / episode · ${(count*2).toLocaleString()} RGB images`:'Archive disabled · only the latest complete pair is cached');
  text('#ja-retention-limit',`Keep ${keep} episode${keep===1?'':'s'} at this cadence`);
  text('#ja-edited-count',JSON.stringify(c)===JSON.stringify(defaults)?'Default settings':'Custom settings');
  refreshControls();
  if(!run){view=c.scene;render();}
}
function refreshControls() {
  $('#ja-gpu-resources').hidden=policy!=='scripted';
  const locked=busy||active()||['starting','closing'].includes(run?.session?.state);
  $$('.ja-sidebar input,.ja-sidebar select,.ja-imaging-controls input,.ja-imaging-controls select').forEach(n=>n.disabled=locked);
  $('#ja-gpu-resources').querySelectorAll('input').forEach(n=>n.disabled=locked);
  $('#ja-gpu-time').disabled=locked||!$('#ja-gpu-time-override').checked;
  $('#ja-gpu-resources .ja-gpu-default').hidden=$('#ja-gpu-time-override').checked;
  $('#ja-capture').disabled=locked||!$('#ja-stream').checked||capabilities?.live_capture===false;
  $('#ja-u2-handoff').disabled=locked||!['scripted','bc'].includes(policy)||!!workbench?.activeTask();
  $('#ja-archive').disabled=locked||!$('#ja-stream').checked||!$('#ja-capture').checked||capabilities?.live_capture===false;
  $('#ja-group2-option').disabled=locked;
  $('#ja-factory').disabled=locked||capabilities?.live_capture===false;
  $('#ja-reset').disabled=locked;$('#ja-load-config').disabled=!run||locked;
  refreshPolicyControls(root,policies,policy,locked);
  const segmentMode=$('#ja-inspection-mode').value==='segment_total_nbv';
  for(const id of ['ja-coverage-angle','ja-nbv-tolerance'])$('#'+id).disabled=locked||segmentMode;
  text('#ja-completion-behavior',segmentMode?'Every selected region → fresh inspection → Hover':'100% → 0% · Keep inspecting');
  // These buttons navigate workspaces; changing flight parameters stays locked above.
  $$('[data-policy]').forEach(button=>button.disabled=busy||!policies.find(item=>item.name===button.dataset.policy)?.available);
  workbench?.setPolicy(policy,run);
  workbench?.refreshHandoffControl();
  $('#ja-history').disabled=policy==='bc'&&run?.config.controller!=='bc'&&(active()||sessionOpen());
  const paused=active()&&run.children.some(c=>c.status.state==='paused');
  text('#ja-play span',run?.session?.state==='starting'?'Starting…':active()?(paused?'Resume':'Pause'):policy==='bc'&&!sessionOpen()?'Use the model selector':'Start run');
  $('#ja-play').disabled=busy||run?.session?.state==='starting'||run?.session?.state==='closing'||(!active()&&!sessionOpen()&&(policy==='bc'||!capabilities?.can_launch||!capabilities?.controllers[policy]));
  $('#ja-stop').disabled=busy||!active();
  $('#ja-close-session').disabled=busy||(!sessionOpen()&&!active());
  if(sessionOpen()){
    $('#ja-stream').disabled=true;
    $('#ja-gpu-resources').querySelectorAll('input').forEach(n=>n.disabled=true);
    $('#ja-checkpoint').disabled=true;
  }
  const child=chosen(),commands=child?.status.available_flight_commands||[];
  operatorControls.update(child);
  const photo=child?.status.capture||{},photoPending=!!photo.busy;
  $('#ja-take-photo').disabled=busy||!photo.available||photoPending||child?.status.state!=='running';
  text('#ja-take-photo',photoPending?'Capturing…':'Take photo · RT / PT');
  text('#ja-photo-status',photoPending?'Capturing RT / PT…':photo.error||(photo.last_photo?`Saved: ${photo.last_photo.capture_id}`:photo.reason||'Available during live flight'));
  const phase=child?.status.latest?.phase;
  const latest=child?.status.latest;
  const ack=child?.status.operator?.last_flight_command||child?.manifest?.runtime?.last_flight_command;
  const canRecordHistory=!busy&&child?.status.state==='running'&&run?.config.controller==='scripted'
    &&latest?.region_inspection_available===true&&commands.includes('region_history')
    &&['inspect','hover'].includes(phase)&&latest?.control_mode!=='manual';
  const historyCheckbox=$('#ja-region-history-enabled');
  historyCheckbox.disabled=active()?!canRecordHistory:locked||$('#ja-inspection-mode option[value="segment_total_nbv"]').disabled;
  if(active())historyCheckbox.checked=latest?.region_history_enabled===true;
  const historyAck=ack?.command==='region_history'?(ack.accepted?
    (ack.queued?' · Request queued':' · Request applied'):` · ${ack.reason||'Request rejected'}`):'';
  text('#ja-region-history-recording',active()?
    (historyCheckbox.checked?'Regional history recording is on':'Regional history recording is off')+historyAck:
    'Optional cumulative coverage for eight regions. Fresh regional inspections work independently.');
  const canApply=!busy&&child?.status.state==='running'&&run?.config.controller==='scripted'
    &&latest?.region_inspection_available===true&&commands.includes('inspection_task')
    &&['inspect','hover'].includes(phase)&&latest?.control_mode!=='manual';
  $('#ja-segment-settings').hidden=active()?policy!==run?.config.controller||latest?.region_inspection_available!==true:
    $('#ja-inspection-mode option[value="segment_total_nbv"]').disabled;
  if(canApply)$('#ja-segment-settings').querySelectorAll('input,select').forEach(n=>n.disabled=false);
  $('#ja-apply-segment-task').disabled=!canApply;
  $('#ja-resume-total').disabled=!canApply||latest?.inspection_mode!=='segment_total_nbv';
  const commandState=ack?.command==='inspection_task'?(ack.accepted?
    (ack.queued?' · Request queued':' · Request applied'):` · ${ack.reason||'Request rejected'}`):'';
  const taskLabel=latest?.inspection_mode==='segment_total_nbv'?
    `Segment NBV · ${latest.active_region||'Selecting region'} · ${inspectionStatus(latest.region_visit_status||latest.inspection_task_status||'pending')}`:
    latest?.inspection_mode==='total_nbv'?'Total NBV active':'Waiting for flight state';
  const legacySettings=segmentMode&&(inheritedFlightSettings.segment_planning_mode==='global'||
    inheritedFlightSettings.segment_completion_rule==='aggregate');
  text('#ja-segment-status',active()?taskLabel+commandState:legacySettings?
    'These archived settings use a retired task mode. Reset defaults before starting a new run.':
    'Selections apply when starting a regional inspection.');
  const abortCommand=phase==='outer_orbit'||phase==='return'?'return_to_inspect':'abort';
  $('#ja-abort').disabled=busy||!commands.includes(abortCommand);
  $('#ja-abort').dataset.command=abortCommand;
  text('#ja-abort',phase==='abort'?'Retreating…':phase==='return'?'Returning…':phase==='outer_orbit'?'Return to inspect':'Abort now');
  const hoverCommand=phase==='hover'?'continue_inspection':'hover';
  $('#ja-hover').disabled=busy||!commands.includes(hoverCommand)||phase==='hover'&&
    latest?.inspection_mode==='segment_total_nbv'&&latest?.inspection_task_status==='completed';
  $('#ja-hover').dataset.command=hoverCommand;
  text('#ja-hover',phase==='hover'?'Continue inspection':'Hover');
  // A BC model trained without a maneuver never receives it; the server says why.
  const support=child?.status.maneuver_support;
  text('#ja-hover-status',support?.families?.hover===false?support.reason:
    phase==='hover'?'Position hold active · time and capture continue':'Hold position while time and capture continue.');
  const phaseText={approach:'Approaching',hold:'Settling at inspection distance',inspect:'Inspecting',hover:'Holding inspection position',abort:'Retreating',outer_orbit:'Retreat complete · outer orbit',return:'Returning to inspection'};
  text('#ja-abort-status',support?.families?.abort_return===false?support.reason:
    active()?(phaseText[phase]||'Waiting for flight state'):'Available during inspection.');
}
function selectedChildren(){return (run?.children||[]).filter(c=>c.scene===view);}
function chosen(){const cs=selectedChildren();return cs.find(c=>c.scene==='group1')||cs[0];}
function clock(value){if(!Number.isFinite(value))return '—';const ticks=Math.round(Math.max(0,value)*10),v=Math.floor(ticks/10);return [Math.floor(v/3600),Math.floor(v/60)%60,v%60].map(n=>String(n).padStart(2,'0')).join(':')+(ticks%10?'.'+ticks%10:'');}
function display(value,digits=2){return value==null||!Number.isFinite(Number(value))?'—':Number(value).toFixed(digits);}
function renderCoverage(rows,inspection,history=null) {
  const selectedView=coverageView??((run?.config??inspection).inspection_mode==='segment_total_nbv'?'region':'total');
  const regional=selectedView==='region',historical=selectedView==='history',visits=regionVisits(rows,history);
  let visit=selectedRegionVisit(rows,coverageVisit,history);
  const selector=$('#ja-region-visit');
  if(coverageVisit!=='latest'&&!visit){coverageVisit='latest';visit=selectedRegionVisit(rows,'latest',history);}
  selector.replaceChildren(new Option('Follow latest inspection','latest'),...visits.map(item=>
    new Option(`${item.region.replaceAll('_',' ')} · Visit ${item.ordinal} · ${inspectionStatus(item.last.region_visit_status)}`,item.id)));
  selector.value=coverageVisit;
  $('#ja-region-visit-field').hidden=!regional||!visits.length;
  $$('[data-coverage-view]').forEach(button=>button.setAttribute('aria-pressed',button.dataset.coverageView===selectedView));
  const last=rows.at(-1),legacy=regional&&!visits.length&&!rows.some(freshRegionVisit)&&
    last?.inspection_mode==='segment_total_nbv';
  const value=historical?null:regional?
    (visit?.last.region_visit_coverage??(legacy?last.selected_sample_coverage:null)):last?.coverage_fraction;
  text('#ja-metric-coverage',display(value==null?null:value*100,1));
  const card=$('#ja-metric-coverage').closest('.ja-chart');
  card.querySelector('.ja-chart-value').hidden=historical;
  card.querySelector('.ja-chart-title').textContent=historical?'Regional history':!regional?'Total coverage':visit?
    `${visit.region.replaceAll('_',' ')} · Visit ${visit.ordinal}`:legacy?'Archived selected-region coverage':'Regional inspection coverage';
  card.querySelector('.ja-chart-en').textContent=historical?'Eight regions · cumulative surface coverage':
    !regional?'Current cycle · direction coverage':legacy?
    'Historical cumulative surface coverage':'This inspection · starts at 0%';
  text('#ja-coverage-status',historical?(last?.region_history_enabled===false?
    'Recording is off · earlier regional history is retained':'Episode history continues through Total and regional inspections'):
    !regional?`Cycle ${last?.cycle_id??'—'} · ${last?.completed_cycles??'—'} completed`:visit?
    `${inspectionStatus(visit.last.region_visit_status)} · ${visit.last.region_visit_observed_count??'—'} / ${visit.last.region_visit_sample_count??'—'} samples · Target ${display(visit.last.segment_coverage_target*100,1)}%`:
    legacy?'Archived task semantics; no fresh inspection record':'No regional inspection has started');
  const percent=field=>display(last?.[field]==null?null:last[field]*100,1)+'%';
  text('#ja-unique-coverage',`Unique episode direction coverage: ${percent('unique_coverage_fraction')}`);
  const historicalValues=regionNames.filter(name=>last?.region_history_enabled!==false&&last?.[name+'_sample_coverage']!=null)
    .map(name=>`${name.replaceAll('_',' ')} ${percent(name+'_sample_coverage')}`);
  text('#ja-region-history',!historical&&historicalValues.length?'Historical surface coverage · '+historicalValues.join(' · '):'');
  const legend=$('#ja-region-legend');legend.hidden=!historical;
  if(historical)legend.replaceChildren(...regionHistorySeries(rows).map(item=>{
    const entry=document.createElement('span'),swatch=document.createElement('i'),label=document.createElement('span');
    swatch.style.background=item.color;
    label.textContent=`${item.label} · ${Number.isFinite(item.value)?display(item.value*100,1)+'%':'Unavailable'}`;
    entry.append(swatch,label);return entry;
  }));
}
// Adapt the selected run to the shared renderer; display settings never enter the flight configuration.
function draw(key) {
  const selectedView=coverageView??(run?.config.inspection_mode==='segment_total_nbv'?'region':'total');
  const rows=series[chosen()?.scene]?.rows||[],visit=selectedRegionVisit(rows,coverageVisit);
  const historicalChart=key==='coverage'&&selectedView==='history';
  const datasets=historicalChart?regionHistorySeries(rows):selectedChildren().map(child=>({
    id:`${run.id}:${child.scene}:${series[child.scene]?.episode}`,label:sceneName(child.scene),color:colors[child.scene],
    data:chartSeries(series[child.scene]?.rows||[],key,run.config.inspection_target,
      {view:selectedView,visitId:coverageVisit})
  }));
  const region=selectedView==='region';
  const regionalChart=key==='coverage'&&region;
  charts[key].emptyLabel=historicalChart?'Regional surface coverage is unavailable in this recording':
    regionalChart?'No regional inspection has started':'Waiting for recorded telemetry';
  charts[key].render(datasets,{mode:scoreRangeMode,xmax:rows.at(-1)?simTime(rows.at(-1)):undefined,
    threshold:regionalChart&&visit?visit.last.segment_coverage_target*100:null,
    startTime:regionalChart&&visit?visit.first.region_visit_start_step*visit.first.dt_s:null});
}
function render() {
  const child=chosen(),data=series[child?.scene]?.rows||[],last=data.at(-1),label=child?sceneName(child.scene):sceneName(view);
  const maxSteps=run?configuredSteps(run.config):Number($('#ja-steps').value);
  const steps=flightSteps(last,maxSteps),target=last?.inspection_target??run?.config.inspection_target??'whole';
  const inspection=last??run?.config??readForm().config;
  const coverage=coverageStatus(inspection,target);
  text('#ja-view-note',sceneName(view)+' · display filter only');
  $$('[data-group1-label]').forEach(n=>{n.textContent=sceneName('group1');});
  $$('[data-view]').forEach(n=>{n.textContent=sceneName(n.dataset.view);n.setAttribute('aria-pressed',n.dataset.view===view);n.disabled=!!run&&!run.children.some(c=>c.scene===n.dataset.view);});
  const safety=last?.safety_failed===true?' · Safety failed':'';
  text('#ja-state-label',(selectedChildren().map(c=>`${sceneName(c.scene)}: ${c.status.state}`).join(' · ')||'Ready · no run selected')+safety);
  text('#ja-active-policy',run?.config.controller.toUpperCase()||policy.toUpperCase());
  text('#ja-episode-label',last?.episode_id??'—');
  text('#ja-step-label',`Auto ${steps.automatic??'—'} / ${maxSteps} · Manual ${steps.manual??'—'} · Total ${steps.total??'—'}`);
  text('#ja-time-label',`${clock(last?simTime(last):null)} actual · ${clock(maxSteps*.1)} automatic budget`);
  $('#ja-duration-fill').style.width=(steps.progress??0)+'%';
  if(steps.progress===null)$('#ja-duration-progress').removeAttribute('aria-valuenow');
  else $('#ja-duration-progress').setAttribute('aria-valuenow',steps.progress);
  $('#ja-duration-progress').setAttribute('aria-valuetext',steps.progress===null?'Automatic steps not recorded':`${steps.automatic} of ${maxSteps} automatic steps`);
  text('#ja-cycle-label',label+(coverage.regional?` · ${coverage.name} surface coverage`:' · inspection cycle '+(coverage.cycle??'—')));
  text('#ja-cycle-progress',coverage.name+' '+display(coverage.value==null?null:coverage.value*100,1)+'%');
  const segment=inspection.inspection_mode==='segment_total_nbv';
  text('#ja-cycle-count',segment?`Target ${display(inspection.segment_coverage_target*100,1)}% · ${inspection.inspection_task_status??'Waiting for telemetry'}`:
    coverage.regional?'Acceptance threshold not set':(coverage.cycles??'—')+' completed');
  text('#ja-cycle-event',segment?(freshRegionVisit(inspection)?
    'Each requested region starts at 0%. All selected regions must finish before Hover. Total coverage continues.':
    'Archived task: completion used cumulative surface coverage.'):
    coverage.regional?'Surface coverage accumulates across inspection cycles.':
    'At 100%: restart coverage while inspecting, preserving motion and cumulative score. Hover defers the restart until inspection resumes.');
  for(const key of Object.keys(fields)){
    const value=last?.[fields[key]];
    text('#ja-metric-'+key,display(value==null?null:value*(key==='coverage'?100:1),key==='coverage'?1:2));draw(key);
  }
  text('#ja-score-step',`${label} · STEP ${last?.step??'—'} · 0.1 s / control step`);
  text('#ja-score-total-note',`${label} · Σ rₜ · retained across coverage cycles`);
  renderCoverage(data,inspection,child?.inspection_tasks);
  workbench?.renderLiveTelemetry(data,run);
  renderGate($('#ja-gate-results'),child?.gate??child?.status.gate,child?.inspection_tasks);
  $('#ja-metrics .ja-heading .ja-kicker').textContent=`Recorded data · ${label} values in cards · peaks preserved for display`;
  $$('.ja-legend>span').forEach((n,i)=>n.hidden=view!==['simple','group1'][i]);
  for(const scene of ['simple','group1']) {
    const card=$(`[data-scene="${scene}"]`),c=run?.children.find(c=>c.scene===scene);
    card.hidden=view!==scene;
    const footer=card.querySelector('.ja-panel-footer');footer.firstElementChild.textContent=c?(c.backend==='seat'?`Archived seat ${c.seat||'—'} · ${c.status.state}`:`Slurm ${c.job_id||'—'} · ${c.status.state}`):'No task';footer.lastElementChild.textContent=c?.status.latest?.phase||'Overview camera';
    const container=$('#ja-'+scene+'-graphic');
    const stream=overviewState(c,run?.config.stream,run?.session);
    const identity=stream.url?stream.key:'status:'+stream.message;
    if(container.dataset.connection!==identity) {
      container.dataset.connection=identity;container.replaceChildren();
      if(stream.url){const iframe=document.createElement('iframe');iframe.title=sceneName(scene)+' WebRTC overview';iframe.allow='autoplay; fullscreen';iframe.src=stream.url;container.append(iframe);}
      else {const n=document.createElement('div');n.className='ja-placeholder';n.textContent=stream.message;container.append(n);}
    }
  }
  $('#ja-scenes').classList.add('ja-one-scene');
  const g1=run?.children.find(c=>c.scene==='group1'),cap=run?.config.capture;
  text('#ja-camera-rate',g1&&cap.enabled?`Capture every ${cap.cadence_steps*.1} s · ${sceneName('group1')}`:`${sceneName('group1')} capture inactive`);
  $('.ja-photo-grid').hidden=view==='simple';
  text('#ja-save-label',cap?.enabled?(cap.archive?'Automatic pairs archived at their cadence':'Automatic archive off · latest pair cached'):'Automatic capture off · manual photos saved separately');
  if(view==='simple')text('#ja-frame-label',`Camera images belong to ${sceneName('group1')}. Switch View results to see them.`);
  text('#ja-recording-state',active()?'Saving incrementally':'Saved results');
  text('#ja-log-rows',selectedChildren().reduce((a,c)=>a+(c.status.saved_rows||0),0).toLocaleString()+' rows');
  text('#ja-log-time',clock(child?.status.latest?simTime(child.status.latest):0));
  const entries=selectedChildren().flatMap(c=>[`${sceneName(c.scene)} · ${c.status.state}${c.status.error?' · '+c.status.error:''}`, ...(c.submission_warning?[`${sceneName(c.scene)} · Scheduler: ${c.submission_warning}`]:[]), ...(c.status.summaries||[]).map(s=>`Episode ${s.episode_id} · ${s.steps} steps · return ${display(s.episode_return)} · ${s.termination_reason}${s.partial?' · partial':''}`)]);
  const deliveryOpen=$('#ja-log-events .ja-delivery-packages')?.open||false;
  const captureOpen=$('#ja-log-events .ja-capture-packages')?.open||false;
  $('#ja-log-events').replaceChildren(...entries.map(line=>{const n=document.createElement('div');n.textContent=line;return n;}));
  const delivery=deliveryDetails(run?.handoff_packages,{taskState:child?.status.state,open:deliveryOpen});
  if(delivery)$('#ja-log-events').append(delivery);
  const captures=captureDetails(run?.capture_packages,run?.id,{open:captureOpen});
  if(captures)$('#ja-log-events').append(captures);
  text('#ja-log-notice','Every step is appended to disk; files flush at least once per second while stepping. Stop saves partial statistics. Download CSV for all raw rows.');
  $('#ja-downloads').replaceChildren(...selectedChildren().flatMap(c=>(c.available_artifacts??[
    'telemetry.csv','episodes.csv','gate.json','manifest.json',...(c.backend==='seat'?[]:['worker.log'])
  ]).map(file=>{const a=document.createElement('a');a.href=`/api/runs/${run.id}/download?`+
    new URLSearchParams({scene:c.scene,file});a.textContent=sceneName(c.scene)+' / '+file;return a;})));
  const episodes=new Set(run?.children.flatMap(c=>[...(c.status.summaries||[]).map(s=>s.episode_id),c.status.latest?.episode_id].filter(Boolean))||[]),select=$('#ja-episode-view'),old=select.value;
  select.replaceChildren(new Option('Latest common episode','live'),...[...episodes].sort((a,b)=>a-b).map(e=>new Option('Episode '+e,e)));select.value=[...select.options].some(n=>n.value===old)?old:'live';
  refreshControls();
}
function selectRun(value,preserveLifecycle=false){
  if(!preserveLifecycle)pendingLifecycle=null;
  selectionVersion++;displayedEpisode=null;run=value;coverageView=null;coverageVisit='latest';
  if(run&&!run.children.some(c=>c.scene===view))view=run.children[0]?.scene||'group1';
  // Locked flight settings must describe the selected active task, including CLI-started flights.
  // Browsing BC learning while a Scripted flight runs must keep the BC workspace selected.
  if(run&&active()&&run.config.controller===policy)configToForm(run.config);
  series={};for(const c of run?.children||[])series[c.scene]=new Series();
  lastImageKey='';$('#ja-episode-view').value='live';clearImages();render();
  if(!preserveLifecycle)updateLifecycle(null);
}
function clearImages(){for(const k of ['rt','pt']){const n=$('#ja-'+k+'-graphic');n.querySelectorAll('img').forEach(img=>URL.revokeObjectURL(img.src));n.replaceChildren();const t=document.createElement('div');t.className='ja-placeholder';t.textContent='Waiting for a complete RT / PT capture';n.append(t);}text('#ja-frame-label','No captured pair available');text('#ja-log-pairs','—');}
async function images(version) {
  if(!run||view==='simple'||imageBusy)return;
  imageBusy=true;
  try {
    const id=run.id,pair=await request(`/api/runs/${id}/images`);if(version!==selectionVersion)return;
    if(!pair.available){if(lastImageKey){lastImageKey='';clearImages();}return;}
    const key=pair.rt;if(key===lastImageKey)return;
    const buffers=await Promise.all([pair.rt,pair.pt].map(async url=>{const response=await fetch(url);if(!response.ok)throw Error('Image rotated before loading');return response.blob();}));
    const nodes=await Promise.all(buffers.map(async b=>{const img=new Image();img.src=URL.createObjectURL(b);try{await img.decode();return img;}catch(e){URL.revokeObjectURL(img.src);throw e;}}));
    if(version!==selectionVersion){nodes.forEach(n=>URL.revokeObjectURL(n.src));return;}
    ['rt','pt'].forEach((k,i)=>{const container=$('#ja-'+k+'-graphic');container.querySelectorAll('img').forEach(n=>URL.revokeObjectURL(n.src));nodes[i].alt=k.toUpperCase()+' Inspector image';container.replaceChildren(nodes[i]);});
    lastImageKey=key;text('#ja-frame-label',`${sceneName('group1')} · EP ${pair.record.episode_id} · STEP ${pair.record.control_step} · matched RT / PT`);
  } finally{imageBusy=false;}
}
async function archives(version){if(!run)return;const data=await request(`/api/runs/${run.id}/archives`);if(version!==selectionVersion)return;$('#ja-retained-episodes').replaceChildren(...data.episodes.map(e=>{const n=document.createElement('span');n.className='ja-chip';n.textContent=`${e.cadence_steps*.1}s · EP ${e.episode_id} · ${e.pairs} pairs`;return n;}));const ep=chosen()?.status.latest?.episode_id;text('#ja-log-pairs',data.episodes.filter(e=>e.belongs_to_run&&e.episode_id===ep).reduce((a,e)=>a+e.pairs,0)+' pairs · '+sceneName('group1'));}
async function poll() {
  if(polling||busy)return;polling=true;
  const version=selectionVersion;
  try{
    if(run){const previous=run,previousCurrent=run.session?.current_run_id,value=await request('/api/runs/'+run.id);if(version!==selectionVersion)return;run=value;
      if(previousCurrent===run.id&&run.session?.current_run_id&&run.session.current_run_id!==run.id){
        const next=await request('/api/runs/'+run.session.current_run_id);
        // A reused live-flight session keeps its new run in the BC workspace.
        if(policy==='bc'&&next.config.controller!=='bc'&&workbench?.isLiveFlight(previous))workbench.adoptLiveFlight(next);
        else configToForm(next.config);
        selectRun(next,true);updateLifecycle(previous);await refreshHistory();return;
      }
      updateLifecycle(previous);
      const available=run.children.map(c=>c.status.latest?.episode_id).filter(Boolean);
      const wanted=$('#ja-episode-view').value==='live'?Math.min(...(available.length?available:[1])):Number($('#ja-episode-view').value);
      if(wanted!==displayedEpisode){displayedEpisode=wanted;for(const c of run.children){series[c.scene]=new Series();series[c.scene].cursor=c.status.episode_offsets?.[wanted]||0;}}
      await Promise.all(run.children.map(async c=>{const s=series[c.scene];for(let i=0;i<8;i++){const batch=await request(`/api/runs/${run.id}/telemetry?`+new URLSearchParams({scene:c.scene,cursor:s.cursor,episode:wanted}));if(version!==selectionVersion)return;s.ingest(batch,String(wanted));if(!batch.more)break;}}));
      if(version!==selectionVersion)return;render();await Promise.all([images(version),archives(version)]);
    }
  }catch(e){message(e.message,true);}finally{polling=false;}
}
function renderHistory(){const selected=run?.id||'';$('#ja-history').replaceChildren(new Option('Select a saved '+policy.toUpperCase()+' run',''),...runs.filter(r=>r.config.controller===policy).map(r=>new Option(new Date(r.created_at*1000).toLocaleString()+' · '+sceneName(r.config.scene,r.config)+' · '+r.config.controller,r.id)));$('#ja-history').value=selected;}
async function refreshHistory(){runs=await request('/api/runs');renderHistory();}
function initialRun(){return runs.find(r=>r.children.some(c=>!terminal.has(c.status.state))||['starting','running','paused','idle','closing'].includes(r.session?.state))||runs.find(r=>r.config.controller===policy)||null;}
$$('[data-score-range]').forEach(button=>button.addEventListener('click',()=>{
  scoreRangeMode=button.dataset.scoreRange;
  $$('[data-score-range]').forEach(item=>item.setAttribute('aria-pressed',item===button));
  draw('reward');
}));
function selectPolicy(selected){
  if(busy||!policies.find(item=>item.name===selected)?.available)return;
  if(run&&(active()||sessionOpen())&&run.config.controller===selected)configToForm(run.config);
  else{policy=selected;formChanged();}
  if(!active()&&!sessionOpen()&&run?.config.controller!==policy){selectRun(runs.find(r=>r.config.controller===policy)||null);poll();}
  renderHistory();
  const url=new URL(location.href);url.searchParams.set('policy',policy);history.replaceState(null,'',url);
}
$('#ja-policy-buttons').addEventListener('click',event=>{const button=event.target.closest('[data-policy]');if(button&&!button.disabled)selectPolicy(button.dataset.policy);});
$$('[data-view]').forEach(n=>n.addEventListener('click',()=>{view=n.dataset.view;render();poll();}));
$$('[data-jump]').forEach(n=>n.addEventListener('click',()=>{const target=document.getElementById(n.dataset.jump);if(target)target.scrollIntoView({behavior:'smooth'});}));
root.addEventListener('input',event=>{if(!event.target.dataset.liveControl&&event.target.matches('.ja-sidebar input,.ja-sidebar select,.ja-imaging-controls input,.ja-imaging-controls select,#ja-gpu-resources input')){if(event.target.id==='ja-rotation')rotationDirty=true;formChanged();}});
$('#ja-reset').addEventListener('click',()=>configToForm(defaults));
$('#ja-load-config').addEventListener('click',()=>configToForm(run.config));
$('#ja-history').addEventListener('change',()=>{selectRun(runs.find(r=>r.id===$('#ja-history').value)||null);poll();});
$('#ja-episode-view').addEventListener('change',()=>{selectionVersion++;displayedEpisode=null;coverageVisit='latest';for(const c of run?.children||[])series[c.scene]=new Series();render();poll();});
async function action(stop=false){
  if(busy)return;busy=true;refreshControls();
  try{
    if(active()){
      const command=stop?'stop':run.children.some(c=>c.status.state==='paused')?'resume':'pause';
      run=await request(`/api/runs/${run.id}/control`,{command});
      lifecycleRequest(command,command+' requested · applied at a control-step boundary');
    }else if(sessionOpen()){
      const previousRunId=run.id;
      const config=policy!==run.config.controller?run.config:policy==='bc'
        ?{...run.config,u2_handoff:readForm().config.u2_handoff}:readForm().config;
      run=await request(`/api/runs/${run.id}/control`,{command:'start',config});
      lifecycleRequest('start','Starting a new flight in this session…',previousRunId);
    }else{
      message('Starting the inspection runtime…');selectRun(await request('/api/runs',readForm().config));
      await refreshHistory();lifecycleRequest('start','Started · waiting for workstation resources');
    }
  }catch(e){message(e.message,true);if(e.run_id){selectRun(await request('/api/runs/'+e.run_id));await refreshHistory();}}
  finally{busy=false;render();poll();}
}
$('#ja-play').addEventListener('click',()=>action());$('#ja-stop').addEventListener('click',()=>action(true));
$('#ja-close-session').addEventListener('click',async()=>{
  if(busy||!run)return;busy=true;operatorControls.release();refreshControls();
  try{run=await request(`/api/runs/${run.id}/control`,{command:'close_session'});lifecycleRequest('close_session','Closing session · releasing GPU');}
  catch(error){message(error.message,true);}finally{busy=false;render();poll();}
});
async function maneuver(command) {
  if(busy||!active())return;
  busy=true;refreshControls();
  try {
    run=await request(`/api/runs/${run.id}/control`,{command});
    const labels={abort:'Abort',return_to_inspect:'Return to inspect',hover:'Hover',continue_inspection:'Continue inspection',take_photo:'Photo'};
    message(labels[command]+' requested · applied at the next control step');
  } catch(error) {message(error.message,true);}
  finally {busy=false;render();poll();}
}
$('#ja-abort').addEventListener('click',()=>maneuver($('#ja-abort').dataset.command));
$('#ja-hover').addEventListener('click',()=>maneuver($('#ja-hover').dataset.command));
$('#ja-take-photo').addEventListener('click',()=>maneuver('take_photo'));
async function inspectionTask(mode) {
  if(busy||!active())return;
  const parameters={mode};
  if(mode==='segment_total_nbv'){
    parameters.regions=$$('[data-segment-region]:checked').map(node=>node.value);
    parameters.coverage_target=Number($('#ja-segment-threshold').value)/100;
  }
  busy=true;refreshControls();
  try{
    run=await request(`/api/runs/${run.id}/control`,{command:'inspection_task',...parameters});
    message((mode==='total_nbv'?'Total NBV':'New regional inspection')+' requested · awaiting worker confirmation');
  }catch(error){message(error.message,true);}
  finally{busy=false;render();poll();}
}
$('#ja-apply-segment-task').addEventListener('click',()=>inspectionTask('segment_total_nbv'));
$('#ja-resume-total').addEventListener('click',()=>inspectionTask('total_nbv'));
$('#ja-region-history-enabled').addEventListener('change',async()=>{
  const enabled=$('#ja-region-history-enabled').checked;
  if(!active()){formChanged();return;}
  if(busy)return;
  busy=true;refreshControls();
  try{
    run=await request(`/api/runs/${run.id}/control`,{command:'region_history',enabled});
    message('Regional history '+(enabled?'enable':'disable')+' request sent');
  }catch(error){message(error.message,true);}
  finally{busy=false;render();poll();}
});
$$('[data-coverage-view]').forEach(button=>button.addEventListener('click',()=>{
  coverageView=button.dataset.coverageView;render();
}));
$('#ja-region-visit').addEventListener('change',()=>{coverageVisit=$('#ja-region-visit').value;render();});
async function init(){try{const boot=await request('/api/config');({defaults,capabilities,token,policies}=boot);motionProfiles=boot.motion_profiles||{};const fields=setupPolicyControls(root,policies);for(const field of fields)bindings[field.path]=field.id;specs=setupParameters(root,fields);
  workbench=new BCWorkbench(root,{request,isFlightActive:active,
    getHandoff:()=>$('#ja-u2-handoff').checked,
    setHandoff:enabled=>{$('#ja-u2-handoff').checked=enabled;formChanged();},onFlight:value=>{
    // Step 6 starts every flight here; a teacher is a Scripted run that stays in the BC workspace.
    if(workbench.flightPolicy(value)==='bc')configToForm(value.config);
    selectRun(value);refreshHistory();poll();
  }});
  const requestedPolicy=new URLSearchParams(location.search).get('policy');
  const initial=policies.some(item=>item.name===requestedPolicy&&item.available)?{...defaults,controller:requestedPolicy}:defaults;
  configToForm(initial);text('.ja-demo',capabilities.can_launch?'WORKSTATION CONTROL':'LOCAL VIEW · SLURM UNAVAILABLE');text('.ja-subtitle','Continuous inspection · policy control · mission telemetry');message(capabilities.launch_reason||capabilities.capture_reason||'Configure the run, then start through Slurm.');await refreshHistory();selectRun(initialRun());$('#ja-history').value=run?.id||'';await poll();setInterval(poll,1000);}catch(e){message('Dashboard initialization failed: '+e.message,true);}}
init();
