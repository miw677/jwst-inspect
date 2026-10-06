import assert from 'node:assert/strict';
import {BCWorkbench,stageMonitor} from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';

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

// Distinct model selectors cannot replace each other's explicit selection.
const sources=Object.create(BCWorkbench.prototype);
sources.data={artifacts:[{kind:'model',path:'/models/latest'}]};
sources.node={querySelectorAll:()=>[
  {dataset:{artifact:'teacher',artifactStage:'collect'},value:'/teachers/unrelated'},
  {dataset:{artifact:'dataset',artifactStage:'train'},value:'/datasets/unrelated'},
  {dataset:{artifact:'model',artifactStage:'dagger'},value:'/models/start'},
  {dataset:{artifact:'model',artifactStage:'validate'},value:'/models/final'}]};
assert.deepEqual(sources.inputs('dagger'),{model:'/models/start'});
assert.equal(sources.inputs('validate').model,'/models/final');
assert.equal(sources.inputs('validate').teacher,'/teachers/unrelated');
assert.equal(sources.inputs('validate').dataset,undefined);
sources.data.assessment_plans={'/models/final':{teacher_path:'/teachers/pinned'}};
assert.deepEqual(sources.inputs('validate'),{model:'/models/final'});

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
