import {setupParameters,motionParameters,setupPolicyControls,refreshPolicyControls,maneuverRewardFields} from './parameters.js';
import {Series,fields,simTime,chartSeries} from './telemetry.js';
import {TelemetryChart} from './charts.js';
import {overviewState} from './stream_state.js';
import {BCWorkbench} from './bc_workbench.js';

const root=document.getElementById('jwst-autonomous-preview-v5');
const $=s=>root.querySelector(s), $$=s=>[...root.querySelectorAll(s)];
const text=(s,v)=>{$(s).textContent=v;};
let specs=[],policies=[];
const terminal=new Set(['completed','stopped','failed','cancelled','interrupted']);
const names={simple:'Simple',group1:'Group 1',both:'Archived comparison'};
const colors={simple:'#91cd21',group1:'#65a9ff'};
let scoreRangeMode='detail';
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
let displayedEpisode=null;
let motionProfiles={}, previousScene=null;
let workbench=null;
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
function message(value,error=false){text('#ja-action-status',value);$('#ja-action-status').classList.toggle('ja-error',error);}
function active(){return !!run?.children.some(c=>!terminal.has(c.status.state));}
const configuredSteps=c=>c.episode_length_steps??c.duration_minutes*600;
function simulationDuration(steps) {
  if(!Number.isInteger(steps)||steps<1)return '—';
  const seconds=Number((steps*.1).toFixed(1)),minutes=Math.floor(seconds/60),rest=Number((seconds%60).toFixed(1));
  return minutes?(minutes+' min'+(rest?' '+rest+' s':'')):seconds+' s';
}
function applyMotionRanges(profile) {
  if(!profile)return;
  const controls=profile.controls||{};
  for(const [path,id] of Object.entries({...bindings,'mission.angular_velocity_limit_radps':'ja-rotation'})){
    const item=controls[path.split('.').at(-1)];if(!item)continue;
    const scale=id==='ja-rotation'?180/Math.PI:1;
    const min=item.minimum*scale,max=item.maximum*scale,base=item.value*scale;
    const step=Number((item.step*scale).toPrecision(12)),unit=id==='ja-rotation'?' °/s':' '+item.unit;
    const field=$('#'+id);if(!field)continue;
    const value=Number(field.value);field.min=min;field.max=max;field.step=step;
    field.value=Number((Math.max(min,Math.min(max,Math.round(value/step)*step))).toPrecision(12));
    const labels=field.parentElement.querySelectorAll('.ja-slider-meta span');
    const digits=id==='ja-nbv-travel'?3:2;
    [min.toFixed(digits)+unit,`Default ${base.toFixed(digits)}`,max.toFixed(digits)+unit].forEach((value,i)=>{if(labels[i])labels[i].textContent=value;});
  }
}
function configToForm(c) {
  c={...c,episode_length_steps:configuredSteps(c)};
  applyMotionRanges(motionProfiles[c.scene==='both'?view:c.scene]);
  for(const [path,id] of Object.entries(bindings)) $('#'+id).value=getPath(c,path)??(path==='reward.attitude_effort'?0:getPath(defaults,path));
  rotationExact=c.mission.angular_velocity_limit_radps;rotationDirty=false;
  $('#ja-rotation').value=rotationExact*180/Math.PI;
  policy=c.controller;$('#ja-checkpoint').value=c.checkpoint;
  const scene=c.scene==='both'?view:c.scene;
  previousScene=scene;
  const profile=motionProfiles[scene];
  $('#ja-thrust').value=c.mission.max_thrust_n??profile?.thrust_default_n;
  $('#ja-scene-select').value=scene==='simple'?'simple':(c.group1_scene_mode??defaults.group1_scene_mode);
  $('#ja-capture').checked=c.capture.enabled&&capabilities?.live_capture!==false;$('#ja-archive').checked=c.capture.archive;
  $('#ja-factory').value=c.capture.factory_root;$('#ja-stream').checked=c.stream;
  $('#ja-gpu-time-override').checked=c.wall_time_override??(c.wall_time_minutes!==60);
  $('#ja-gpu-time').value=c.wall_time_minutes??60;
  $$('[name="ja-v2-cadence"]').forEach(n=>n.checked=Number(n.value)===c.capture.cadence_steps);
  $$('[data-keep]').forEach(n=>n.value=c.capture.keep_by_cadence[n.dataset.keep]);
  formChanged();
}
function readForm() {
  const c=structuredClone(defaults);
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
  c.capture.enabled=$('#ja-capture').checked;c.capture.archive=$('#ja-archive').checked;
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
  const partition=$('#ja-stream').checked?'interactive':'batch';
  const gpuMax=capabilities?.gpu_limits?.partitions?.[partition]?.max_slices_per_job;
  if(gpuMax){$('#ja-gpu-slices').max=gpuMax;text('#ja-gpu-resources .ja-gpu-maximum',`/ ${gpuMax}`);}
  text('#ja-gpu-resources .ja-gpu-default',partition==='batch'&&capabilities?.automatic_gpu_plan?'Default: automatic':'Default: 60 min');
  const scene=$('#ja-scene-select').value==='simple'?'simple':'group1', profile=motionProfiles[scene];
  if(profile){
    const old=motionProfiles[previousScene];
    const oldActuators={thrust:Number($('#ja-thrust').value),torque:Number($('#ja-torque').value)};
    applyMotionRanges(profile);
    if(old&&previousScene!==scene){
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
    }
  }
  previousScene=scene;
  if(!$('#ja-stream').checked)$('#ja-capture').checked=false;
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
  text('#ja-estimate-summary',capabilities?.live_capture===false?'RT / PT capture requires the workstation GPU worker':!c.stream?'Capture is off · enable Live WebRTC to capture RT / PT images':!c.capture.enabled?'Capture is off · no images generated':c.capture.archive?`Up to ${count.toLocaleString()} pairs / episode · ${(count*2).toLocaleString()} RGB images`:'Archive disabled · only the latest complete pair is cached');
  text('#ja-retention-limit',`Keep ${keep} episode${keep===1?'':'s'} at this cadence`);
  text('#ja-edited-count',JSON.stringify(c)===JSON.stringify(defaults)?'Default settings':'Custom settings');
  refreshControls();
  if(!run){view=c.scene;render();}
}
function refreshControls() {
  $('#ja-gpu-resources').hidden=policy!=='scripted';
  const locked=busy||active();
  $$('.ja-sidebar input,.ja-sidebar select,.ja-imaging-controls input,.ja-imaging-controls select').forEach(n=>n.disabled=locked);
  $('#ja-gpu-resources').querySelectorAll('input').forEach(n=>n.disabled=locked);
  $('#ja-gpu-time').disabled=locked||!$('#ja-gpu-time-override').checked;
  $('#ja-gpu-resources .ja-gpu-default').hidden=$('#ja-gpu-time-override').checked;
  $('#ja-capture').disabled=locked||!$('#ja-stream').checked||capabilities?.live_capture===false;
  $('#ja-archive').disabled=locked||!$('#ja-stream').checked||!$('#ja-capture').checked||capabilities?.live_capture===false;
  $('#ja-factory').disabled=locked||capabilities?.live_capture===false;
  $('#ja-reset').disabled=locked;$('#ja-load-config').disabled=!run||locked;
  refreshPolicyControls(root,policies,policy,locked);
  workbench?.setPolicy(policy);
  const paused=active()&&run.children.some(c=>c.status.state==='paused');
  text('#ja-play span',active()?(paused?'Resume':'Pause'):policy==='bc'?'Use the model selector':'Start run');
  $('#ja-play').disabled=busy||(!active()&&(policy==='bc'||!capabilities?.can_launch||!capabilities?.controllers[policy]));
  $('#ja-stop').disabled=busy||!active();
  const child=chosen(),commands=child?.status.available_flight_commands||[];
  const phase=child?.status.latest?.phase;
  const abortCommand=phase==='outer_orbit'||phase==='return'?'return_to_inspect':'abort';
  $('#ja-abort').disabled=busy||!commands.includes(abortCommand);
  $('#ja-abort').dataset.command=abortCommand;
  text('#ja-abort',phase==='abort'?'Retreating…':phase==='return'?'Returning…':phase==='outer_orbit'?'Return to inspect':'Abort now');
  const hoverCommand=phase==='hover'?'continue_inspection':'hover';
  $('#ja-hover').disabled=busy||!commands.includes(hoverCommand);
  $('#ja-hover').dataset.command=hoverCommand;
  text('#ja-hover',phase==='hover'?'Continue inspection':'Hover');
  text('#ja-hover-status',phase==='hover'?'Position hold active · time and capture continue':'Hold position while time and capture continue.');
  const phaseText={approach:'Approaching',hold:'Settling at inspection distance',inspect:'Inspecting',hover:'Holding inspection position',abort:'Retreating',outer_orbit:'Retreat complete · outer orbit',return:'Returning to inspection'};
  text('#ja-abort-status',active()?(phaseText[phase]||'Waiting for flight state'):'Available during inspection.');
}
function selectedChildren(){return (run?.children||[]).filter(c=>c.scene===view);}
function chosen(){const cs=selectedChildren();return cs.find(c=>c.scene==='group1')||cs[0];}
function clock(value){if(!Number.isFinite(value))return '—';const ticks=Math.round(Math.max(0,value)*10),v=Math.floor(ticks/10);return [Math.floor(v/3600),Math.floor(v/60)%60,v%60].map(n=>String(n).padStart(2,'0')).join(':')+(ticks%10?'.'+ticks%10:'');}
function display(value,digits=2){return value==null||!Number.isFinite(Number(value))?'—':Number(value).toFixed(digits);}
// Adapt the selected run to the shared renderer; display settings never enter the flight configuration.
function draw(key) {
  const datasets=selectedChildren().map(child=>({
    id:`${run.id}:${child.scene}:${series[child.scene]?.episode}`,label:names[child.scene],color:colors[child.scene],
    data:chartSeries(series[child.scene]?.rows||[],key)
  }));
  charts[key].render(datasets,{mode:scoreRangeMode});
}
function render() {
  const child=chosen(),data=series[child?.scene]?.rows||[],last=data.at(-1),label=child?names[child.scene]:names[view];
  const maxSteps=run?configuredSteps(run.config):Number($('#ja-steps').value);
  text('#ja-view-note',names[view]+' · display filter only');
  $$('[data-view]').forEach(n=>{n.setAttribute('aria-pressed',n.dataset.view===view);n.disabled=!!run&&!run.children.some(c=>c.scene===n.dataset.view);});
  text('#ja-state-label',selectedChildren().map(c=>`${names[c.scene]}: ${c.status.state}`).join(' · ')||'Ready · no run selected');
  text('#ja-active-policy',run?.config.controller.toUpperCase()||policy.toUpperCase());
  text('#ja-episode-label',last?.episode_id??'—');text('#ja-step-label',`${last?.step??0} / ${maxSteps}`);
  text('#ja-time-label',`${clock(last?simTime(last):0)} / ${clock(maxSteps*.1)}`);
  const progress=maxSteps>0?Math.min(100,(last?.step||0)/maxSteps*100):0;
  $('#ja-duration-fill').style.width=progress+'%';$('#ja-duration-progress').setAttribute('aria-valuenow',progress);
  text('#ja-cycle-label',label+' · inspection cycle '+(last?.cycle_id??'—'));
  text('#ja-cycle-progress','Cycle '+display(last?last.coverage_fraction*100:null,1)+'%');
  text('#ja-cycle-count',(last?.completed_cycles??0)+' completed');
  text('#ja-cycle-event','At 100%: restart coverage while inspecting, preserving motion and cumulative score. Hover defers the restart until inspection resumes.');
  for(const key of Object.keys(fields)){text('#ja-metric-'+key,display(last?last[fields[key]]*(key==='coverage'?100:1):null,key==='coverage'?1:2));draw(key);}
  text('#ja-score-step',`${label} · STEP ${last?.step??'—'} · 0.1 s / control step`);
  text('#ja-score-total-note',`${label} · Σ rₜ · retained across coverage cycles`);
  text('#ja-unique-coverage',`${label} · unique episode coverage: ${display(last?last.unique_coverage_fraction*100:null,1)}% · direction proxy`);
  $('#ja-metrics .ja-heading .ja-kicker').textContent=`Recorded data · ${label} values in cards · peaks preserved for display`;
  $$('.ja-legend>span').forEach((n,i)=>n.hidden=view!==['simple','group1'][i]);
  for(const scene of ['simple','group1']) {
    const card=$(`[data-scene="${scene}"]`),c=run?.children.find(c=>c.scene===scene);
    card.hidden=view!==scene;
    const footer=card.querySelector('.ja-panel-footer');footer.firstElementChild.textContent=c?(c.backend==='seat'?`Archived seat ${c.seat||'—'} · ${c.status.state}`:`Slurm ${c.job_id||'—'} · ${c.status.state}`):'No task';footer.lastElementChild.textContent=c?.status.latest?.phase||'Overview camera';
    const container=$('#ja-'+scene+'-graphic');
    const stream=overviewState(c,run?.config.stream);
    const identity=stream.url?stream.key:'status:'+stream.message;
    if(container.dataset.connection!==identity) {
      container.dataset.connection=identity;container.replaceChildren();
      if(stream.url){const iframe=document.createElement('iframe');iframe.title=names[scene]+' WebRTC overview';iframe.allow='autoplay; fullscreen';iframe.src=stream.url;container.append(iframe);}
      else {const n=document.createElement('div');n.className='ja-placeholder';n.textContent=stream.message;container.append(n);}
    }
  }
  $('#ja-scenes').classList.add('ja-one-scene');
  const g1=run?.children.find(c=>c.scene==='group1'),cap=run?.config.capture;
  text('#ja-camera-rate',g1&&cap.enabled?`Capture every ${cap.cadence_steps*.1} s · Group 1`:'Group 1 capture inactive');
  $('.ja-photo-grid').hidden=view==='simple';
  text('#ja-save-label',cap?.enabled?(cap.archive?'Every captured pair archived at its cadence':'Latest pair cache only · numerical logs retained'):'Capture disabled');
  if(view==='simple')text('#ja-frame-label','Camera images belong to Group 1. Switch View results to see them.');
  text('#ja-recording-state',active()?'Saving incrementally':'Saved results');
  text('#ja-log-rows',selectedChildren().reduce((a,c)=>a+(c.status.saved_rows||0),0).toLocaleString()+' rows');
  text('#ja-log-time',clock(child?.status.latest?simTime(child.status.latest):0));
  const entries=selectedChildren().flatMap(c=>[`${names[c.scene]} · ${c.status.state}${c.status.error?' · '+c.status.error:''}`, ...(c.submission_warning?[`${names[c.scene]} · Scheduler: ${c.submission_warning}`]:[]), ...(c.status.summaries||[]).map(s=>`Episode ${s.episode_id} · ${s.steps} steps · return ${display(s.episode_return)} · ${s.termination_reason}${s.partial?' · partial':''}`)]);
  $('#ja-log-events').replaceChildren(...entries.map(line=>{const n=document.createElement('div');n.textContent=line;return n;}));
  text('#ja-log-notice','Every step is appended to disk; files flush at least once per second while stepping. Stop saves partial statistics. Download CSV for all raw rows.');
  $('#ja-downloads').replaceChildren(...selectedChildren().flatMap(c=>['telemetry.csv','episodes.csv','gate.json','manifest.json',...(c.backend==='seat'?[]:['worker.log'])].map(file=>{const a=document.createElement('a');a.href=`/api/runs/${run.id}/download?`+new URLSearchParams({scene:c.scene,file});a.textContent=names[c.scene]+' / '+file;return a;})));
  const episodes=new Set(run?.children.flatMap(c=>[...(c.status.summaries||[]).map(s=>s.episode_id),c.status.latest?.episode_id].filter(Boolean))||[]),select=$('#ja-episode-view'),old=select.value;
  select.replaceChildren(new Option('Latest common episode','live'),...[...episodes].sort((a,b)=>a-b).map(e=>new Option('Episode '+e,e)));select.value=[...select.options].some(n=>n.value===old)?old:'live';
  refreshControls();
}
function selectRun(value){selectionVersion++;displayedEpisode=null;run=value;if(run&&!run.children.some(c=>c.scene===view))view=run.children[0]?.scene||'group1';series={};for(const c of run?.children||[])series[c.scene]=new Series();lastImageKey='';$('#ja-episode-view').value='live';clearImages();render();}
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
    lastImageKey=key;text('#ja-frame-label',`Group 1 · EP ${pair.record.episode_id} · STEP ${pair.record.control_step} · matched RT / PT`);
  } finally{imageBusy=false;}
}
async function archives(version){if(!run)return;const data=await request(`/api/runs/${run.id}/archives`);if(version!==selectionVersion)return;$('#ja-retained-episodes').replaceChildren(...data.episodes.map(e=>{const n=document.createElement('span');n.className='ja-chip';n.textContent=`${e.cadence_steps*.1}s · EP ${e.episode_id} · ${e.pairs} pairs`;return n;}));const ep=chosen()?.status.latest?.episode_id;text('#ja-log-pairs',data.episodes.filter(e=>e.belongs_to_run&&e.episode_id===ep).reduce((a,e)=>a+e.pairs,0)+' pairs · Group 1');}
async function poll() {
  if(polling||busy)return;polling=true;
  const version=selectionVersion;
  try{
    if(run){const wasActive=active(),value=await request('/api/runs/'+run.id);if(version!==selectionVersion)return;run=value;
      if(wasActive&&!active())message(run.children.some(c=>c.status.state==='failed')?'Run ended with a worker error; inspect the run log.':'Run ended · recorded results are saved.',run.children.some(c=>c.status.state==='failed'));
      const available=run.children.map(c=>c.status.latest?.episode_id).filter(Boolean);
      const wanted=$('#ja-episode-view').value==='live'?Math.min(...(available.length?available:[1])):Number($('#ja-episode-view').value);
      if(wanted!==displayedEpisode){displayedEpisode=wanted;for(const c of run.children){series[c.scene]=new Series();series[c.scene].cursor=c.status.episode_offsets?.[wanted]||0;}}
      await Promise.all(run.children.map(async c=>{const s=series[c.scene];for(let i=0;i<8;i++){const batch=await request(`/api/runs/${run.id}/telemetry?`+new URLSearchParams({scene:c.scene,cursor:s.cursor,episode:wanted}));if(version!==selectionVersion)return;s.ingest(batch,String(wanted));if(!batch.more)break;}}));
      if(version!==selectionVersion)return;render();await Promise.all([images(version),archives(version)]);
    }
  }catch(e){message(e.message,true);}finally{polling=false;}
}
async function refreshHistory(){runs=await request('/api/runs');const selected=run?.id||'';$('#ja-history').replaceChildren(new Option('Select a saved run',''),...runs.map(r=>new Option(new Date(r.created_at*1000).toLocaleString()+' · '+names[r.config.scene]+' · '+r.config.controller,r.id)));$('#ja-history').value=selected;}
$$('[data-score-range]').forEach(button=>button.addEventListener('click',()=>{
  scoreRangeMode=button.dataset.scoreRange;
  $$('[data-score-range]').forEach(item=>item.setAttribute('aria-pressed',item===button));
  draw('reward');
}));
$('#ja-policy-buttons').addEventListener('click',event=>{const button=event.target.closest('[data-policy]');if(button&&!button.disabled){policy=button.dataset.policy;formChanged();}});
$$('[data-view]').forEach(n=>n.addEventListener('click',()=>{view=n.dataset.view;render();poll();}));
$$('[data-jump]').forEach(n=>n.addEventListener('click',()=>{const target=document.getElementById(n.dataset.jump);if(target)target.scrollIntoView({behavior:'smooth'});}));
root.addEventListener('input',event=>{if(event.target.matches('.ja-sidebar input,.ja-sidebar select,.ja-imaging-controls input,.ja-imaging-controls select,#ja-gpu-resources input')){if(event.target.id==='ja-rotation')rotationDirty=true;formChanged();}});
$('#ja-reset').addEventListener('click',()=>configToForm(defaults));
$('#ja-load-config').addEventListener('click',()=>configToForm(run.config));
$('#ja-history').addEventListener('change',()=>{selectRun(runs.find(r=>r.id===$('#ja-history').value)||null);poll();});
$('#ja-episode-view').addEventListener('change',()=>{selectionVersion++;displayedEpisode=null;for(const c of run?.children||[])series[c.scene]=new Series();render();poll();});
async function action(stop=false){if(busy)return;busy=true;refreshControls();try{if(active()){const command=stop?'stop':run.children.some(c=>c.status.state==='paused')?'resume':'pause';run=await request(`/api/runs/${run.id}/control`,{command});message(command+' requested · applied at a control-step boundary');}else{message('Starting the inspection runtime…');selectRun(await request('/api/runs',readForm().config));await refreshHistory();message('Started · waiting for workstation resources');}}catch(e){message(e.message,true);if(e.run_id){selectRun(await request('/api/runs/'+e.run_id));await refreshHistory();}}finally{busy=false;render();poll();}}
$('#ja-play').addEventListener('click',()=>action());$('#ja-stop').addEventListener('click',()=>action(true));
async function maneuver(command) {
  if(busy||!active())return;
  busy=true;refreshControls();
  try {
    run=await request(`/api/runs/${run.id}/control`,{command});
    const labels={abort:'Abort',return_to_inspect:'Return to inspect',hover:'Hover',continue_inspection:'Continue inspection'};
    message(labels[command]+' requested · applied at the next control step');
  } catch(error) {message(error.message,true);}
  finally {busy=false;render();poll();}
}
$('#ja-abort').addEventListener('click',()=>maneuver($('#ja-abort').dataset.command));
$('#ja-hover').addEventListener('click',()=>maneuver($('#ja-hover').dataset.command));
async function init(){try{const boot=await request('/api/config');({defaults,capabilities,token,policies}=boot);motionProfiles=boot.motion_profiles||{};const fields=setupPolicyControls(root,policies);for(const field of fields)bindings[field.path]=field.id;specs=setupParameters(root,fields);
  workbench=new BCWorkbench(root,{request,isFlightActive:active,onFlight:value=>{
    configToForm(value.config);selectRun(value);refreshHistory();poll();
  }});
  const initial=new URLSearchParams(location.search).get('policy')==='bc'?{...defaults,controller:'bc'}:defaults;
  configToForm(initial);text('.ja-demo',capabilities.can_launch?'WORKSTATION CONTROL':'LOCAL VIEW · SLURM UNAVAILABLE');text('.ja-subtitle','Continuous inspection · policy control · mission telemetry');message(capabilities.launch_reason||capabilities.capture_reason||'Configure the run, then start through Slurm.');await refreshHistory();selectRun(runs[0]||null);$('#ja-history').value=run?.id||'';await poll();setInterval(poll,1000);}catch(e){message('Dashboard initialization failed: '+e.message,true);}}
init();
