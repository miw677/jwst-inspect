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

// Four histories remain independent, including duplicate task IDs in different roots.
workbench.data.tasks.push({id:'old',history_id:'cli:old',state:'completed',stages:['train']});
workbench.selections.train='cli:old';
assert.equal(workbench.task('optimize').id,'old');
assert.equal(workbench.task('train').history_id,'cli:old');
workbench.selections.optimize='';assert.equal(workbench.task('optimize'),undefined);
assert.equal(workbench.task('train').history_id,'cli:old');
