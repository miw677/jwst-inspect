import assert from 'node:assert/strict';
import {BCWorkbench,allocationText,episodeCountValue,newLearningDraft} from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';

// Fixtures represent the weighted allocation maps exported by Python (episode_count_plan), not a frontend scheduler:
// collection weighs viewpoint 2, every other family and stage 1; a quarter of the viewpoint cases are mixed.
const families=['nominal','maneuvers','viewpoint'];
const weights={collect:{viewpoint:2}};
function plans(selected){
  const result={};
  for(const [stage,minimum,defaultUnits] of [['collect',3,48],['dagger',1,32],['validate',1,16]]){
    const weight=family=>weights[stage]?.[family]??1,step=selected.reduce((sum,family)=>sum+weight(family),0);
    const allocations={},variants={};
    for(let units=1;units*step<=256;units++)if(units*step>=minimum){
      const total=String(units*step);
      allocations[total]=Object.fromEntries(selected.map(family=>[family,units*weight(family)]));
      if(selected.includes('viewpoint'))variants[total]={viewpoint_mixed:Math.round(allocations[total].viewpoint/4)};
    }
    const permitted=Object.keys(allocations).map(Number);
    result[stage]={families:selected,scenario_count:selected.length,min:Math.min(...permitted),
      max:Math.max(...permitted),step,default:step*defaultUnits,allocations,variants};
  }
  return result;
}
const one=plans(['nominal']),two=plans(families.slice(0,2)),three=plans(families),mixedPair=plans(['nominal','viewpoint']);
assert.equal(three.collect.default,192);assert.equal(three.validate.default,48);assert.equal(three.dagger.default,96);
// A changed source keeps the flights per weight unit: 192 over weights 1+1+2 is 48 per unit.
assert.equal(episodeCountValue(192,one.collect,three.collect),48);
assert.equal(episodeCountValue(48,mixedPair.collect,three.collect),36);
assert.equal(episodeCountValue(130,three.collect),128);
assert.equal(episodeCountValue(300,three.validate),255);
assert.equal(episodeCountValue(undefined,three.collect),192);
assert.equal(episodeCountValue(1,one.collect),3);
assert.equal(episodeCountValue(5,three.dagger),6);
assert.equal(allocationText(three.collect,192),'Inspection 48 · Hover / Abort 48 · Viewpoints 96 (24 mixed)');
assert.equal(allocationText(one.validate,3),'Inspection 3');
assert.equal(allocationText(three.collect,5),'','an unexported count has no allocation');

const originalDocument=globalThis.document;
const node=()=>({children:[],dataset:{},textContent:'',classList:{toggle(){}},
  append(...children){this.children.push(...children);},replaceChildren(...children){this.children=children;}});
globalThis.document={createElement:node};
const wb=Object.create(BCWorkbench.prototype),nodes=new Map();
const get=selector=>{if(!nodes.has(selector))nodes.set(selector,node());return nodes.get(selector);};
wb.$=get;wb.stage='optimize';wb.busy=false;wb.cancelRequested=new Set();wb.isFlightActive=()=>false;
wb.getHandoff=()=>false;wb.root={querySelector:get};
wb.persist=()=>{};wb.renderTraining=()=>{};wb.renderTeacher=()=>{};wb.selections={};
const progress=[];wb.progress=(...args)=>progress.push(args);
wb.settings={scenarios:[...families],trials:200,episodes:40,dagger_episodes:4,validation_episodes:8,
  dagger_rounds:2,dagger_epochs:37,epochs:19,dagger_enabled:true};
wb.defaults={...wb.settings};wb.episodePlans={};wb.episodeSources={};wb.episodeAdjustments={};
// Preview keys join a selection in the server's SCENARIO_FAMILIES order; stage_inputs and integer_ranges are the
// server's lists of the artifacts each step reads and of its integer bounds.
wb.data={tasks:[],artifacts:[],can_launch:true,scenario_families:families,scenario_previews:{
  [families.join(',')]:three,[families.slice(0,2).join(',')]:two,'nominal,viewpoint':mixedPair,nominal:one},
  stage_inputs:{optimize:[],collect:['teacher'],train:['dataset'],dagger:['model'],validate:['model']},
  integer_ranges:{episodes:[1,256],dagger_episodes:[1,256],validation_episodes:[1,256]}};
get('#bc-start-at').value='optimize';
const keys=['episodes','dagger_episodes','validation_episodes'];
const inputs=keys.flatMap(key=>{
  const field=get(`[data-setting="${key}"]`),range=get(`[data-range="${key}"]`);
  field.dataset.setting=key;field.type='number';range.dataset.range=key;range.type='range';
  return [field,range];
});
const pickers=[['collect','teacher'],['train','dataset'],['dagger','model'],['validate','model']]
  .map(([stage,kind])=>({dataset:{artifactStage:stage,artifact:kind},value:''}));
const buttons=['collect','dagger','validate','all','live'].map(action=>get(`[data-action="${action}"]`));
const regionButtons=['region_static','region_dynamic']
  .map(purpose=>({dataset:{action:'region-check',purpose},disabled:false,title:''}));
wb.node={querySelectorAll(selector){
  if(selector==='[data-artifact]')return pickers;
  if(selector.startsWith('.bc-launch'))return buttons;
  if(selector==='[data-action="region-check"]')return regionButtons;
  if(selector==='[data-setting],[data-range],[data-scenario],[data-artifact],#bc-start-at')return inputs;
  return inputs.filter(input=>selector.includes(`="${input.dataset.setting||input.dataset.range}"`));
}};
for(const id of ['bc-collection-plan','bc-dagger-plan','bc-assessment-plan']){
  const section=get('#'+id),children=new Map();
  section.querySelector=selector=>{if(!children.has(selector))children.set(selector,node());return children.get(selector);};
}
const contract=key=>['min','max','step'].map(name=>get(`[data-setting="${key}"]`)[name]);
const setting=key=>wb.settings[key];
const source=id=>get('#'+id).querySelector('.bc-plan-source').textContent;
const cells=id=>get('#'+id).querySelector('tbody').children.map(row=>row.children.map(cell=>cell.textContent));
wb.renderEpisodePlans();wb.lock();
assert.deepEqual(keys.map(setting),[40,3,9],'each count snaps to the nearest exported total');
assert.deepEqual(contract('episodes'),[4,256,4]);
assert.deepEqual(contract('dagger_episodes'),[3,255,3]);
assert.equal(get('[data-action="collect"]').disabled,true,'Individual collection needs a saved teacher');
assert.equal(get('[data-action="all"]').disabled,false,'A pipeline can create the teacher');
assert.match(get('#bc-pipeline-plan').textContent,/Search: 200 sets × 3 scenarios = 600 flights/);
assert.match(get('#bc-pipeline-plan').textContent,/Collection: Inspection 10 · Hover \/ Abort 10 · Viewpoints 20 \(5 mixed\) = 40/);
assert.match(source('bc-collection-plan'),/Range 4–256 · step 4\. Inspection 10 · Hover \/ Abort 10 · Viewpoints 20 \(5 mixed\) · Total 40\./);
assert.deepEqual(cells('bc-collection-plan'),[['Inspection','10'],['Hover / Abort','10'],['Viewpoints','20'],
  ['of which mixed · goals inside a Total inspection','5']]);
assert.match(get('#bc-teacher-validation-plan').textContent,
  /Teacher validation · Inspection 3 · Hover \/ Abort 3 · Viewpoints 3 \(1 mixed\) = 9 per policy/);

wb.settings.scenarios=families.slice(0,2);wb.renderEpisodePlans();
assert.deepEqual(keys.map(setting),[20,2,6],'flights per weight unit survive the new source');
assert.ok(progress.some(([stage,done,total])=>stage==='collect'&&done===0&&total===20));
assert.deepEqual(contract('episodes'),[4,256,2]);
for(const key of ['dagger_episodes','validation_episodes']){
  assert.deepEqual(contract(key),[2,256,2]);
  assert.deepEqual(['min','max','step'].map(name=>get(`[data-range="${key}"]`)[name]),contract(key));
}
assert.deepEqual(cells('bc-collection-plan'),[['Inspection','10'],['Hover / Abort','10']],'no mixed row without viewpoints');
wb.settings.scenarios=['nominal'];wb.renderEpisodePlans();
assert.deepEqual(keys.map(setting),[10,1,3]);
assert.deepEqual(contract('episodes'),[3,256,1]);
assert.deepEqual(contract('dagger_episodes'),[1,256,1]);
assert.match(source('bc-dagger-plan'),/Inspection 1 · Total 1 per round/);

// Current Stage 1 selections cannot rewrite the saved model's scenario lineage.
pickers[2].value='/model/three';pickers[3].value='/model/one';
wb.data.dagger_plans={'/model/three':three.dagger};
wb.data.assessment_plans={'/model/one':{...one.validate,teacher_path:'/teacher/one'},'/model/three':three.validate};
wb.renderEpisodePlans();wb.lock();
assert.deepEqual(contract('dagger_episodes'),[3,255,3]);
assert.deepEqual(contract('validation_episodes'),[1,256,1]);
assert.equal(get('[data-action="dagger"]').disabled,false);
assert.equal(get('[data-action="validate"]').disabled,false);
// Region-check buttons follow the server's region_check_prerequisites and name every missing capability by the
// server's capability_labels.
wb.data.model_summaries={'/model/one':{maneuver_support:{capabilities:{nominal:'passed',hover:'failed',
  abort_return:'not_checked',viewpoint:'passed',region_static:'passed',region_dynamic:'not_checked'}}}};
wb.lock();
assert.deepEqual(regionButtons.map(n=>[n.disabled,n.title]),[[true,'Region check prerequisites are unavailable.'],
  [true,'Region check prerequisites are unavailable.']],'without the server lists no check starts');
wb.data.region_check_prerequisites={region_static:['viewpoint'],
  region_dynamic:['viewpoint','hover','abort_return','region_static']};
wb.data.capability_labels={nominal:'Total inspection',hover:'Hover',abort_return:'Abort / Return',
  viewpoint:'Viewpoint goals',region_static:'Region check',region_dynamic:'Region command check'};
wb.lock();
assert.deepEqual(regionButtons.map(n=>[n.disabled,n.title]),[[false,''],
  [true,'Needs passed capabilities: Hover, Abort / Return.']]);
delete wb.data.model_summaries;

// Typing can finish before normalization; commit snaps to an exported permissible count.
const typed=get('[data-setting="dagger_episodes"]');typed.value='5';
wb.input({target:typed});
assert.equal(wb.settings.dagger_episodes,5);assert.equal(get('[data-action="dagger"]').disabled,true);
wb.change({target:typed});
assert.equal(wb.settings.dagger_episodes,6);
assert.equal(get('[data-range="dagger_episodes"]').value,6);
const slider=get('[data-range="dagger_episodes"]');slider.value='9';
wb.input({target:slider});assert.equal(typed.value,9);assert.equal(wb.settings.dagger_episodes,9);

// The visible remaining-steps plan follows its starting lineage, including independent DAgger epochs.
wb.settings.scenarios=families.slice(0,2);wb.renderEpisodePlans();
const pipeline=wb.pipelinePlan('optimize');
assert.equal(pipeline.settings.dagger_episodes,6,'9 over the model\'s 3 units becomes 6 over the 2 selected units');
assert.equal(wb.settings.dagger_episodes,9,'Individual saved-model controls stay independent');
assert.equal(pipeline.settings.epochs,19);assert.equal(pipeline.settings.dagger_epochs,37);
assert.equal(pipeline.settings.dagger_rounds,2);
assert.match(get('#bc-pipeline-plan').textContent,/DAgger: Inspection 3 · Hover \/ Abort 3 = 6 per round/);
assert.match(get('#bc-pipeline-plan').textContent,/Search: 200 sets × 2 scenarios = 400 flights/);
assert.match(get('#bc-pipeline-plan').textContent,/2 DAgger rounds · up to 37 epochs each/);
pickers[1].value='/dataset/one';wb.data.dataset_plans={'/dataset/one':one};
assert.equal(wb.pipelinePlan('train').settings.dagger_episodes,3);
assert.ok(!('families' in wb.pipelinePlan('train').source),'only a Step 1 start names its search');
let submitted;
wb.renderMonitors=()=>{};wb.persistHistory=()=>{};wb.selections={};wb.refresh=async()=>{};
wb.request=async(_url,body)=>{submitted=body;return {id:'test-job',state:'completed',stages:['optimize','collect','train','dagger','validate']};};
await wb.click({target:{closest:()=>({dataset:{action:'all'},disabled:false})}});
assert.equal(submitted.run_all,true);assert.equal(submitted.settings.dagger_episodes,6);
assert.equal(submitted.settings.dagger_epochs,37);assert.equal(submitted.settings.epochs,19);
assert.deepEqual(submitted.inputs,{},'A fresh pipeline does not verify unrelated saved artifacts');
await wb.click({target:{closest:()=>({dataset:{action:'dagger'},disabled:false})}});
assert.equal(submitted.run_all,false);assert.equal(submitted.settings.dagger_episodes,9);
assert.equal(submitted.settings.dagger_epochs,37);
assert.deepEqual(submitted.inputs,{model:'/model/three'});

// Individual Optimize validates its new teacher on the selected scenarios, even with stale source pickers.
wb.settings.scenarios=[...families];pickers[0].value='/teacher/obsolete';pickers[1].value='/dataset/obsolete';
wb.renderEpisodePlans();
assert.equal(wb.settings.validation_episodes,3,'The independent one-scenario model keeps its assessment count');
assert.match(get('#bc-teacher-validation-plan').textContent,/Inspection 3 · Hover \/ Abort 3 · Viewpoints 3 \(1 mixed\) = 9 per policy/);
await wb.click({target:{closest:()=>({dataset:{action:'optimize'},disabled:false})}});
assert.equal(submitted.run_all,false);assert.equal(submitted.settings.validation_episodes,9);
assert.deepEqual(submitted.inputs,{});assert.equal(wb.settings.validation_episodes,3);

// Broken source metadata is explicit and never silently falls back to a different source.
pickers[2].value='/model/missing';wb.renderEpisodePlans();wb.lock();
assert.equal(wb.episodeSources.dagger.error,'Selected model scenarios unavailable.');
assert.equal(get('[data-setting="dagger_episodes"]').disabled,true);
assert.deepEqual(contract('dagger_episodes'),[1,256,1],'without a plan the inputs show the server bounds, not a stale plan');
assert.equal(get('[data-action="dagger"]').disabled,true);
assert.match(source('bc-dagger-plan'),/Selected model scenarios unavailable/);
assert.equal(wb.pipelinePlan('dagger').error,'Selected model scenarios unavailable.');
// An older four-family teacher keeps its summary card and names why it has no new-request plans.
wb.data.teacher_summaries={'/teacher/obsolete':{status:'validated_teacher',scenarios:['hover','combined'],
  plans_error:'Retired scenario families: hover, combined'}};
assert.equal(wb.scenarioSource('collect').error,'Retired scenario families: hover, combined');
delete wb.data.teacher_summaries;
pickers.forEach(picker=>picker.value='');wb.settings.scenarios=[];wb.renderEpisodePlans();wb.lock();
assert.equal(get('[data-action="all"]').disabled,true);
assert.ok(inputs.every(n=>n.disabled),'no family selected: no plan, so every count is disabled');
assert.deepEqual(keys.map(contract),[[1,256,1],[1,256,1],[1,256,1]]);
assert.match(get('#bc-pipeline-plan').textContent,/Select at least one mission scenario/);
// A CLI job can differ from the browser draft. Show its frozen settings without saving over the draft.
pickers.forEach(picker=>picker.value='');
wb.data.tasks=[];
wb.settings={...wb.settings,scene:'jwst',scenarios:[...families],steps:12000,episodes:40,
  dagger_episodes:4,validation_episodes:8,dagger_enabled:false};
wb.episodePlans={};wb.renderEpisodePlans();
assert.deepEqual(keys.map(setting),[40,3,9]);
const savedDraft=structuredClone(wb.settings),savedPlans=structuredClone(wb.episodePlans);
wb.selections={optimize:'historical',train:'other-history'};
const savedSelections={...wb.selections};
const cliTask={id:'cli-active',state:'running',stage:'optimize',
  stages:['optimize','collect','train','dagger','validate'],inputs:{},
  settings:{...savedDraft,scenarios:['nominal'],steps:8000,episodes:3,dagger_episodes:1,
    validation_episodes:1,dagger_enabled:true,dagger_rounds:2,dagger_epochs:20}};
wb.data.tasks=[cliTask];
const frozenSettings=structuredClone(cliTask.settings);
const scenarioNodes=families.map(scenario=>({dataset:{scenario},type:'checkbox'}));
const daggerSwitches=Array.from({length:2},()=>({dataset:{setting:'dagger_enabled'},type:'checkbox'}));
const stepsField={dataset:{setting:'steps'},type:'number'},stepsRange={dataset:{range:'steps'},type:'range'};
const fields=[...inputs.filter(n=>n.dataset.setting),...daggerSwitches,stepsField];
const ranges=[...inputs.filter(n=>n.dataset.range),stepsRange];
const query=wb.node.querySelectorAll;
wb.node.querySelectorAll=selector=>selector==='[data-setting]'?fields:selector==='[data-range]'?ranges:
  selector==='[data-scenario]'?scenarioNodes:query(selector);
wb.renderSettings();wb.renderEpisodePlans();
// The Stage 1 chips are built once from the server's families: a checkbox, a label and a short hint each.
const chips=get('.bc-scenarios').children;
assert.deepEqual(chips.map(chip=>chip.children[0].dataset.scenario),families);
assert.deepEqual(chips.map(chip=>chip.children[1].children[0].textContent),['Inspection','Hover / Abort','Viewpoints']);
assert.ok(chips.every(chip=>chip.children[1].children[1].textContent.length>0));
assert.match(chips[1].children[1].children[1].textContent,/^Step 1: .* · later: /,
  'Step 1 flies a fixed maneuver shape');
wb.renderSettings();assert.equal(get('.bc-scenarios').children,chips,'unchanged families are not rebuilt');
assert.equal(stepsField.value,8000);assert.equal(stepsRange.value,8000);
assert.deepEqual(scenarioNodes.map(n=>n.checked),[true,false,false]);
assert.ok(daggerSwitches.every(n=>n.checked));
assert.equal(get('[data-setting="episodes"]').value,3);
assert.equal(get('[data-setting="dagger_episodes"]').value,1);
assert.deepEqual(contract('dagger_episodes'),[1,256,1]);
assert.match(get('#bc-pipeline-plan').textContent,/2 DAgger rounds · 1 flights per round · up to 20 epochs each/);
assert.deepEqual(wb.settings,savedDraft);
assert.deepEqual(wb.episodePlans,savedPlans);
assert.deepEqual(cliTask.settings,frozenSettings);
assert.deepEqual(wb.selections,savedSelections);

// Later-stage CLI jobs use their entering model's lineage, not the draft pickers or unused Step 1 options.
const activeModel={...cliTask,state:'running',stage:'dagger',stages:['dagger'],
  inputs:{model:{path:'/model/three'}},settings:{...frozenSettings,dagger_episodes:3}};
pickers[2].value='/model/one';wb.data.tasks=[activeModel];
wb.renderSettings();wb.renderEpisodePlans();
assert.deepEqual(contract('dagger_episodes'),[3,255,3]);
assert.match(source('bc-dagger-plan'),/Inspection 1 · Hover \/ Abort 1 · Viewpoints 1 · Total 3 per round/);
assert.equal(pickers[2].value,'/model/one');
assert.deepEqual(wb.settings,savedDraft);

// Completing the remote job restores the original browser draft and its original scenario count.
activeModel.state='completed';pickers[2].value='';
wb.renderSettings();wb.renderEpisodePlans();
assert.equal(stepsField.value,12000);
assert.deepEqual(scenarioNodes.map(n=>n.checked),[true,true,true]);
assert.ok(daggerSwitches.every(n=>!n.checked));
assert.deepEqual(contract('dagger_episodes'),[3,255,3]);
assert.deepEqual(wb.settings,savedDraft);
assert.deepEqual(wb.selections,savedSelections);

// GPU drafts cannot offer an unsupported choice; a saved true value requires an explicit user change.
const solarField=get('[data-setting="solar_dynamics"]');
solarField.dataset.setting='solar_dynamics';solarField.type='checkbox';
fields.push(solarField);inputs.push(solarField);
wb.data.tasks=[];wb.settings={...savedDraft,scene:'solar',flight_backend:'gpu_batch',solar_dynamics:false};
wb.renderSettings();
assert.equal(get('.bc-solar-dynamics').hidden,true);
const legacySolar={scene:'solar',flight_backend:'process',solar_dynamics:true};
wb.settings={...savedDraft,...newLearningDraft({},legacySolar)};
wb.renderSettings();
assert.equal(get('.bc-solar-dynamics').hidden,false);assert.equal(solarField.checked,true);
assert.match(get('#bc-solar-dynamics-label').textContent,/Uncheck to start a new run/);
assert.equal(wb.settings.solar_dynamics,true);assert.equal(legacySolar.solar_dynamics,true);
assert.equal(legacySolar.flight_backend,'process');
solarField.checked=false;wb.input({target:solarField});
assert.equal(wb.settings.solar_dynamics,false);assert.equal(get('.bc-solar-dynamics').hidden,true);

// A historical CPU job still shows its actual setting through the existing read-only controls.
const processSolar={...cliTask,settings:{...frozenSettings,scene:'solar',flight_backend:'process',solar_dynamics:true}};
const frozenSolar=structuredClone(processSolar.settings);
wb.data.tasks=[processSolar];wb.renderSettings();wb.lock();
assert.equal(get('.bc-solar-dynamics').hidden,false);assert.equal(solarField.checked,true);
assert.equal(solarField.disabled,true);assert.equal(get('#bc-solar-dynamics-label').textContent,'Solar orbital dynamics');
assert.deepEqual(processSolar.settings,frozenSolar);assert.equal(wb.settings.solar_dynamics,false);

// The server's SETTINGS counts are set for every family: a fresh form whose scene flies two families scales them
// per weight unit, like the server's default for an omitted count; a restored draft's own count only snaps.
wb.data.tasks=[];pickers.forEach(picker=>picker.value='');
wb.renderOptimization=()=>{};wb.renderInitialization=()=>{};
wb.data.scene_scenarios={jwst:[...families],roman:families.slice(0,2)};
const serverSettings={...savedDraft,scene:'roman',scenarios:[...families],episodes:192,dagger_episodes:96,
  validation_episodes:48,patience:15,collection_rounds:3,startup_trials:12};
wb.applySettings(serverSettings);
assert.deepEqual(wb.settings.scenarios,families.slice(0,2));
assert.deepEqual(keys.map(setting),[96,64,32],'192 / 4 × 2, 96 / 3 × 2 and 48 / 3 × 2 as on the server');
assert.ok(['patience','collection_rounds','startup_trials'].every(key=>!(key in wb.settings)),
  'the server fixes these settings, so the form keeps no copy');
wb.applySettings({...serverSettings,episodes:40},{episodes:40});
assert.deepEqual(keys.map(setting),[40,64,32]);
wb.applySettings({...serverSettings,scene:'jwst'});
assert.deepEqual(keys.map(setting),[192,96,48],'every family keeps the server counts');

// The server's integer_ranges replace the markup's stand-in bounds for every key it publishes; a key it does not
// publish keeps them, and the episode counts keep their plan bounds.
const ranged=Object.create(BCWorkbench.prototype);
const rangeNodes={trials:[{min:1,max:500,step:'1'},{min:1,max:500,step:'1'}],steps:[{min:6000,max:24000,step:'1000'},
  {min:6000,max:24000,step:'1000'}],episodes:[{min:4,max:256,step:'4'}],seed:[{step:''}],epochs:[{min:1,max:500,step:'1'}]};
ranged.node={querySelectorAll:selector=>Object.entries(rangeNodes).filter(([key])=>selector.includes(`="${key}"`))
  .flatMap(([,nodes])=>nodes)};
ranged.data={integer_ranges:{trials:[1,400],steps:[1000,24000],episodes:[1,256],seed:[0,2000000000],gpu_slices:[1,32]}};
ranged.applyRanges();
assert.deepEqual(rangeNodes.trials.map(n=>[n.min,n.max,n.step]),[[1,400,'1'],[1,400,'1']]);
assert.deepEqual(rangeNodes.steps.map(n=>[n.min,n.max,n.step]),[[1000,24000,'1000'],[1000,24000,'1000']]);
assert.deepEqual(rangeNodes.episodes[0],{min:4,max:256,step:'4'},'episode counts follow their plan');
assert.deepEqual(rangeNodes.seed[0],{min:0,max:2000000000,step:''});
assert.deepEqual(rangeNodes.epochs[0],{min:1,max:500,step:'1'},'an unpublished key keeps the markup bounds');

globalThis.document=originalDocument;
console.log('BC three-family chips, weighted allocations, source lineage, and DAgger settings checks passed');
