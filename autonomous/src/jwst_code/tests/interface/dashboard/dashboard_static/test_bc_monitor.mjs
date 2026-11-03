import assert from 'node:assert/strict';
import {BCWorkbench,stageMonitor,newLearningDraft,recoveryLines} from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';

const task={id:'active',job_id:'17',state:'measuring',stages:['optimize','collect','train','validate'],
  gpu_preparation:{stage:'optimize'},settings:{trials:2,episodes:4,training_trials:2},elapsed_seconds:185};
assert.equal(stageMonitor(task,'optimize').title,'Measuring GPU resources');
assert.equal(stageMonitor(task,'train').title,'Waiting for earlier steps');
assert.equal(stageMonitor(undefined,'train').title,'Not started');
const failure=stageMonitor({...task,state:'failed',error:'Optuna is missing'},'optimize');
assert.equal(failure.title,'Failed');assert.equal(failure.error,'Optuna is missing');
const optimize=stageMonitor({...task,state:'running',flight_activity:{label:'Parameter set 1',completed:2,total:4,
  cases:[{scenario:'hover',state:'running',step:3500,steps:6000}]}},'optimize');
assert.ok(optimize.lines.includes('Scenarios completed: 2 / 4'));
assert.ok(optimize.lines.includes('Hover / Continue · Step 3,500 / 6,000'));
const compensated=stageMonitor({...task,stage:'optimize',state:'running',flight_activity:{completed:0,total:1,
  cases:[{scenario:'hover',state:'running',step:6500,steps:6000,budget:{base_steps:6000,
    base_steps_used:5900,maneuver_steps:600}}]}},'optimize');
assert.ok(compensated.lines.includes('Hover / Continue · Base steps 5,900 / 6,000 · Maneuver steps +600'));
const families=stageMonitor({...task,stage:'optimize',state:'running',flight_activity:{completed:1,total:3,cases:[
  {scenario:'maneuvers',state:'running',step:10,steps:6000},{scenario:'viewpoint',state:'running',step:20,steps:6000}]}},'optimize');
assert.deepEqual(families.details,['Hover / Abort · Step 10 / 6,000','Viewpoints · Step 20 / 6,000']);
const regionCheck=stageMonitor({id:'check',state:'running',stage:'validate',stages:['validate'],purpose:'region_static',
  settings:{},elapsed_seconds:5,flight_activity:{completed:3,total:32,cases:[]}},'validate');
assert.ok(regionCheck.lines.includes('Region flights completed: 3 / 32'));
assert.ok(regionCheck.lines.includes('Preparing region check flights'));
const train={...task,stage:'train',state:'running',automl_progress:{trials:[],running_trials:[
  {index:0,progress:{epoch:7,epochs:10,best_validation_mse:.0123}},{index:1,progress:null}]}};
assert.ok(stageMonitor(train,'train').lines.includes('Active trials: 2'));
assert.deepEqual(stageMonitor(train,'train').details,['Trial 1 · Epoch 7 / 10','Trial 2 · Starting']);
const collect=stageMonitor({...task,stage:'collect',state:'running',collect_progress:{episodes:[
  {completed:true,qualified:true},{completed:true,qualified:false},{completed:false,qualified:true}]}},'collect');
assert.ok(collect.lines.includes('Demonstrations saved: 1 / 4'));

// Choosing history never redirects cancellation to a finished job.
const workbench=Object.create(BCWorkbench.prototype);
workbench.data={tasks:[{id:'old',state:'completed',stages:['optimize']},task]};workbench.stage='optimize';workbench.selections={optimize:'old'};
workbench.cancelRequested=new Set();workbench.pendingTask=null;
assert.equal(workbench.task().id,'old');assert.equal(workbench.activeTask().id,'active');
assert.equal(workbench.monitorTask().id,'active');
workbench.cancelRequested.add('active');assert.equal(workbench.monitorTask().state,'cancelling');
console.log('BC monitor presentation checks passed');

// Five histories remain independent, including duplicate task IDs in different roots.
workbench.data.tasks.push({id:'old',history_id:'cli:old',state:'completed',stages:['train']});
workbench.selections.train='cli:old';
assert.equal(workbench.task('optimize').id,'old');
assert.equal(workbench.task('train').history_id,'cli:old');
workbench.data.tasks.push({id:'refinement',state:'completed',stages:['dagger']});
workbench.selections.dagger='refinement';
assert.equal(workbench.task('dagger').id,'refinement');
assert.equal(workbench.task('train').history_id,'cli:old');

const single=stageMonitor({...task,stage:'train',state:'running',settings:{training_automl:false},
  train_progress:{epoch:5,epochs:10,best_validation_mse:.01}},'train');
assert.ok(single.lines.includes('Single training configuration'));
assert.ok(single.lines.includes('Epoch 5 / 10'));
assert.ok(!single.lines.some(line=>line.includes('trials')));
const dagger=stageMonitor({...task,stage:'dagger',state:'running',settings:{dagger_rounds:3},
  dagger_progress:{round:2,rounds:3,phase:'training',round_results:[{new_samples:1200}]}},'dagger');
assert.ok(dagger.lines.includes('DAgger round: 2 / 3'));
assert.ok(dagger.lines.includes('Retraining on aggregated examples'));
assert.ok(dagger.lines.includes('Teacher-labelled samples: 1,200'));

// Distinct model selectors cannot replace each other's explicit selection. Each step sends only the artifact
// kinds the server's stage_inputs names; an unchosen picker sends the latest saved result of its kind.
const sources=Object.create(BCWorkbench.prototype);
sources.data={artifacts:[{kind:'model',path:'/models/latest'},{kind:'dataset',path:'/datasets/latest'}],
  stage_inputs:{optimize:[],collect:['teacher'],train:['dataset'],dagger:['model'],validate:['model']}};
const pickers=[{dataset:{artifact:'teacher',artifactStage:'collect'},value:'/teachers/unrelated'},
  {dataset:{artifact:'dataset',artifactStage:'train'},value:'/datasets/unrelated'},
  {dataset:{artifact:'model',artifactStage:'dagger'},value:'/models/start'},
  {dataset:{artifact:'model',artifactStage:'validate'},value:'/models/final'}];
sources.node={querySelectorAll:()=>pickers};
assert.deepEqual(sources.inputs('optimize'),{});
assert.deepEqual(sources.inputs('collect'),{teacher:'/teachers/unrelated'},'no dataset or model rides along');
assert.deepEqual(sources.inputs('train'),{dataset:'/datasets/unrelated'});
assert.deepEqual(sources.inputs('dagger'),{model:'/models/start'});
assert.deepEqual(sources.inputs('validate'),{model:'/models/final'},'a model step never sends the collection teacher');
pickers[1].value='';pickers[2].value='';
assert.deepEqual(sources.inputs('train'),{dataset:'/datasets/latest'},'Use latest');
assert.deepEqual(sources.inputs('dagger'),{model:'/models/latest'});
pickers[1].value='/datasets/unrelated';pickers[2].value='/models/start';
sources.data.stage_inputs.validate=['model','teacher'];
assert.deepEqual(sources.inputs('validate'),{model:'/models/final',teacher:'/teachers/unrelated'},
  'the server list alone decides the kinds');
delete sources.data.stage_inputs;
assert.deepEqual(sources.inputs('collect'),{},'without the server list nothing is sent, so the server names the missing input');

// The pipeline and stage-four checkboxes share one saved setting in both directions.
const switches=[{dataset:{setting:'dagger_enabled'},type:'checkbox',checked:true},
  {dataset:{setting:'dagger_enabled'},type:'checkbox',checked:false}];
sources.settings={dagger_enabled:false};sources.node.querySelectorAll=()=>switches;
sources.$=()=>null;sources.persist=()=>{};sources.renderTraining=()=>{};sources.lock=()=>{};
sources.input({target:switches[0]});assert.equal(switches[1].checked,true);
switches[1].checked=false;sources.input({target:switches[1]});
assert.equal(switches[0].checked,false);assert.equal(sources.settings.dagger_enabled,false);
workbench.selections.optimize='';assert.equal(workbench.task('optimize'),undefined);
assert.equal(workbench.task('train').history_id,'cli:old');


// Inspection speed has an editable search interval; historical rows keep their recorded values.
const draft=Object.create(BCWorkbench.prototype);
draft.settings={scene:'jwst',parameter_space:{}};
draft.data={search_catalog:{control:{jwst:{orbit_speed_mps:{label:'Inspection speed',unit:'m/s',
  value:.5,kind:'float',low:.4,high:.7}}}}};
draft.task=()=>null;draft.$=()=>({});
let shown;
draft.renderParameters=(_node,summary)=>{shown=summary;};
draft.renderOptimization();
assert.deepEqual(shown.rows[0],{name:'orbit_speed_mps',label:'Inspection speed',unit:'m/s',
  initial:.5,range:[.4,.7],selected:null});
const originalDocument=globalThis.document;
const node=()=>({children:[],append(...children){this.children.push(...children);}});
globalThis.document={createElement:node};
const table=node();
BCWorkbench.prototype.renderParameterTable(table,shown.rows);
const texts=n=>[n.textContent||'',...(n.children||[]).flatMap(texts)].join(' ');
assert.ok(texts(table).includes('0.4 – 0.7'));
const historical=node();
BCWorkbench.prototype.renderParameterTable(historical,[{name:'orbit_speed_mps',label:'Inspection speed',
  unit:'m/s',initial:.45,selected:.45,range:null}]);
assert.ok(texts(historical).includes('Not searched (saved run)'));
assert.ok(texts(historical).includes('0.45'));
globalThis.document=originalDocument;

// Browser-form migration never rewrites historical requests, and ordinary-flight U2 stays separate.
const oldDraft={flight_backend:'process',training_automl:false,u2_handoff:true,
  continue_from:'/obsolete/source',continue_from_sha256:'old-hash',batch_environments:8};
const migrated=newLearningDraft({training_automl:true},oldDraft);
assert.equal(migrated.flight_backend,'gpu_batch');assert.equal(migrated.training_automl,false);
assert.equal(migrated.batch_environments,8);assert.equal(migrated.u2_handoff,false);
assert.equal(migrated.continue_from,'');assert.equal(oldDraft.flight_backend,'process');
assert.equal(newLearningDraft({training_automl:true}).training_automl,true);

// Saved and merely reported epochs stay visibly distinct; the backend owns fallback selection.
const recovery={available:true,verified:false,stage:'train',completed_stages:['optimize','collect'],
  cases:{completed:3,total:4},training:[{trial:0,round:null,saved_epoch:4,current_epoch:7,
    selected:'previous',saved_at:1700000000}],restart_scope:'Unfinished epoch and cases will be repeated.'};
const lines=recoveryLines(recovery).join('\n');
assert.match(lines,/Trial 1 · Saved epoch 4 · Last reported epoch 7 · Previous valid checkpoint/);
assert.match(lines,/Committed flight cases: 3 \/ 4/);assert.match(lines,/Unfinished epoch/);
assert.match(recoveryLines({...recovery,training:[{saved_epoch:0,selected:'initialization'}]}).join(' '),
  /Saved epoch 0 · Saved initialization/);
assert.match(recoveryLines({available:false,reason:'Source identity differs'}).join(' '),/Source identity differs/);

const previousStorage=globalThis.localStorage,stored=new Map();
globalThis.localStorage={getItem:key=>stored.get(key)||null,setItem:(key,value)=>stored.set(key,value)};
const actions=Object.create(BCWorkbench.prototype),requests=[],messages=[];
const field={value:'train',hidden:false,scrollIntoView(){}};
Object.assign(actions,{stage:'train',settings:{training_automl:false,gpu_slices:2,wall_minutes:30,
  wall_time_override:true,validation_episodes:4,flight_backend:'process',u2_handoff:true},
  drafts:{initialization:{mode:'model',model:'/models/parent',path:'/manual/model'},
    artifacts:{'train:dataset':'/datasets/selected'}},
  data:{tasks:[],artifacts:[]},selections:{train:'original'},cancelRequested:new Set(),
  $:()=>field,getHandoff:()=>true,inputs:()=>({dataset:'/datasets/selected',model:'/models/frozen'}),
  pipelinePlan:()=>null,lock(){},renderMonitors(){},renderInitialization(){},refresh:async()=>{},
  message:(message,error)=>messages.push({message,error}),
  request:async(url,body)=>{requests.push({url,body});return {id:'submitted',stages:[body.stage||'validate'],state:'completed'};}});
const clickAction=(action,extra={})=>actions.click({target:{closest:()=>({dataset:{action,...extra},disabled:false})}});
actions.persist();
assert.equal(JSON.parse(stored.get('jwst-bc-workbench-v15')).continue_from,'');
assert.equal(stored.has('jwst-bc-workbench-v14'),false,'four-family drafts are left behind, not migrated');
assert.equal(JSON.parse(stored.get('jwst-bc-sources-v1')).initialization.model,'/models/parent');
assert.equal(JSON.parse(stored.get('jwst-bc-sources-v1')).artifacts['train:dataset'],'/datasets/selected');
actions.settings.training_automl=true;
assert.equal(actions.continuationSettings('train').continue_from,'','AutoML does not use the single-model draft');
assert.equal(actions.drafts.initialization.model,'/models/parent','Toggling AutoML does not erase the draft');
actions.settings.training_automl=false;
await clickAction('collect');
assert.equal(requests.at(-1).body.settings.continue_from,'');
assert.equal(requests.at(-1).body.settings.flight_backend,'gpu_batch');
assert.equal(requests.at(-1).body.settings.u2_handoff,false);
assert.equal(actions.drafts.initialization.model,'/models/parent','Other steps keep the unsubmitted Train draft');
const send=actions.request;
actions.request=async()=>{throw Error('Parent model is unavailable');};
await clickAction('train');
assert.equal(actions.drafts.initialization.model,'/models/parent','Failed submission retains the source draft');
assert.match(messages.at(-1).message,/Parent model is unavailable/);
actions.request=send;await clickAction('train');
assert.equal(requests.at(-1).body.settings.continue_from,'/models/parent');
assert.equal(actions.drafts.initialization.mode,'scratch','Only successful Train consumes its source draft');
assert.equal(JSON.parse(stored.get('jwst-bc-sources-v1')).initialization.model,'');
assert.equal(actions.data.tasks[0].id,'submitted','Clearing the draft does not delete saved task history');
actions.drafts.initialization={mode:'model',model:'',path:''};
assert.throws(()=>actions.continuationSettings('train',true),/Choose the model/);

// A compatibility request targets one fixed model and does not replace the displayed GPU result.
actions.selections.validate='gpu-result';
await clickAction('compatibility');
assert.deepEqual(requests.at(-1),{url:'/api/learning/compatibility',body:{inputs:{model:'/models/frozen'},
  settings:{gpu_slices:2,wall_minutes:30,wall_time_override:true,validation_episodes:4}}});
assert.equal(actions.selections.validate,'gpu-result');
// Region checks use their own route with a purpose and only the job resources; seeds and steps are fixed.
for(const purpose of ['region_static','region_dynamic']){
  await clickAction('region-check',{purpose});
  assert.deepEqual(requests.at(-1),{url:'/api/learning/region-check',body:{inputs:{model:'/models/frozen'},purpose,
    settings:{gpu_slices:2,wall_minutes:30,wall_time_override:true}}});
}
assert.match(messages.at(-1).message,/Region command check submitted/);
assert.equal(actions.selections.validate,'gpu-result');
const gpuTask={id:'gpu-result',state:'completed',stages:['validate']};
const cpuTask={id:'cpu-result',state:'completed',stages:['validate'],purpose:'cpu_compatibility'};
const regionTask={id:'region-result',state:'completed',stages:['validate'],purpose:'region_static'};
actions.data.tasks=[cpuTask,regionTask,gpuTask];delete actions.selections.validate;
assert.equal(actions.task('validate').id,'gpu-result','model checks never become the automatic main result');

// Checking a selected checkpoint is explicit and cached; the Resume request still contains only task ID.
const stopped={id:'stopped',state:'interrupted',stages:['train'],recovery};
actions.data.tasks=[stopped];actions.selections.train='stopped';
actions.recoveryChecks=new Map();actions.recoveryChecking=new Set();actions.renderHistories=()=>{};
let checks=0;
actions.request=async(url,body)=>{
  requests.push({url,body});
  if(url==='/api/learning/recovery'){checks++;return {...recovery,verified:true,
    training:[{trial:0,saved_epoch:4,selected:'previous'}]};}
  return {...stopped,state:'queued'};
};
await actions.verifyRecovery('train');await actions.verifyRecovery('train');
assert.equal(checks,1,'Repeated refreshes do not reload large checkpoints');
assert.equal(actions.recovery(stopped).training[0].selected,'previous');
await clickAction('resume',{resumeStage:'train'});
assert.deepEqual(requests.at(-1),{url:'/api/learning/resume',body:{id:'stopped'}});
stopped.state='cancelled';
assert.equal(actions.recovery(stopped).verified,false,'State changes invalidate the cached verification');
actions.request=async()=>({...recovery,available:false,verified:true,reason:'Source identity differs'});
await actions.verifyRecovery('train',true);
assert.equal(actions.recovery(stopped).available,false);assert.match(actions.recovery(stopped).reason,/Source identity/);
globalThis.localStorage=previousStorage;
console.log('BC GPU defaults, source drafts, checkpoint selection, resume and independent CPU checks passed.');
