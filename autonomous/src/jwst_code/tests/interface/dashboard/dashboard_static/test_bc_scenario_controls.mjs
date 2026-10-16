import assert from 'node:assert/strict';
import {BCWorkbench,episodeCountValue,newLearningDraft} from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';

// Fixtures represent the allocation maps exported by Python, not a second frontend scheduler.
const families=['nominal','hover','abort_return','combined'];
function plans(selected){
  const count=selected.length,result={};
  for(const [stage,minimum,defaultEach] of [['collect',3,10],['dagger',1,1],['validate',1,2]]){
    const allocations={};
    for(let each=1;each*count<=100;each++)if(each*count>=minimum)
      allocations[String(each*count)]=Object.fromEntries(selected.map(family=>[family,each]));
    const permitted=Object.keys(allocations).map(Number);
    result[stage]={families:selected,scenario_count:count,min:Math.min(...permitted),
      max:Math.max(...permitted),step:count,default:count*defaultEach,allocations};
  }
  return result;
}
const one=plans(families.slice(0,1)),three=plans(families.slice(0,3)),four=plans(families);
assert.equal(episodeCountValue(40,three.collect,four.collect),30);
assert.equal(episodeCountValue(40,three.collect),39);
assert.equal(episodeCountValue(100,three.validate),99);
assert.equal(episodeCountValue(1,one.collect),3);
assert.equal(episodeCountValue(5,three.dagger),6);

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
wb.settings={scenarios:[...families],episodes:40,dagger_episodes:4,validation_episodes:8,
  dagger_rounds:2,dagger_epochs:37,epochs:19,dagger_enabled:true};
wb.defaults={...wb.settings};wb.episodePlans={};wb.episodeSources={};wb.episodeAdjustments={};
wb.data={tasks:[],artifacts:[],can_launch:true,scenario_previews:{
  [families.join(',')]:four,[families.slice(0,3).join(',')]:three,nominal:one}};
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
wb.node={querySelectorAll(selector){
  if(selector==='[data-artifact]')return pickers;
  if(selector.startsWith('.bc-launch'))return buttons;
  if(selector==='[data-setting],[data-range],[data-scenario],[data-artifact],#bc-start-at')return inputs;
  return inputs.filter(input=>selector.includes(`="${input.dataset.setting||input.dataset.range}"`));
}};
for(const id of ['bc-collection-plan','bc-dagger-plan','bc-assessment-plan']){
  const section=get('#'+id),children=new Map();
  section.querySelector=selector=>{if(!children.has(selector))children.set(selector,node());return children.get(selector);};
}
const contract=key=>['min','max','step'].map(name=>get(`[data-setting="${key}"]`)[name]);
const setting=key=>wb.settings[key];
wb.renderEpisodePlans();wb.lock();
assert.deepEqual(contract('episodes'),[4,100,4]);
assert.equal(get('[data-action="collect"]').disabled,true,'Individual collection needs a saved teacher');
assert.equal(get('[data-action="all"]').disabled,false,'A pipeline can create the teacher');
assert.match(get('#bc-pipeline-plan').textContent,/Collection: 4 scenarios × 10 flights = 40/);

wb.settings.scenarios=families.slice(0,3);wb.renderEpisodePlans();
assert.deepEqual(keys.map(setting),[30,3,6]);
assert.ok(progress.some(([stage,done,total])=>stage==='collect'&&done===0&&total===30));
for(const key of keys){
  assert.deepEqual(contract(key),[3,99,3]);
  assert.deepEqual(['min','max','step'].map(name=>get(`[data-range="${key}"]`)[name]),contract(key));
}
wb.settings.scenarios=['nominal'];wb.renderEpisodePlans();
assert.deepEqual(keys.map(setting),[10,1,2]);
assert.deepEqual(contract('episodes'),[3,100,1]);
assert.deepEqual(contract('dagger_episodes'),[1,100,1]);
assert.match(get('#bc-dagger-plan').querySelector('.bc-plan-source').textContent,/1 scenarios · 1 flights each · Total 1 per round/);

// Current Stage 1 selections cannot rewrite the saved model's scenario lineage.
pickers[2].value='/model/three';pickers[3].value='/model/one';
wb.data.dagger_plans={'/model/three':three.dagger};
wb.data.assessment_plans={'/model/one':{...one.validate,teacher_path:'/teacher/one'},'/model/three':three.validate};
wb.renderEpisodePlans();wb.lock();
assert.deepEqual(contract('dagger_episodes'),[3,99,3]);
assert.deepEqual(contract('validation_episodes'),[1,100,1]);
assert.equal(get('[data-action="dagger"]').disabled,false);
assert.equal(get('[data-action="validate"]').disabled,false);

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
wb.settings.scenarios=families;wb.renderEpisodePlans();
const pipeline=wb.pipelinePlan('optimize');
assert.equal(pipeline.settings.dagger_episodes,12);
assert.equal(wb.settings.dagger_episodes,9,'Individual saved-model controls stay independent');
assert.equal(pipeline.settings.epochs,19);assert.equal(pipeline.settings.dagger_epochs,37);
assert.equal(pipeline.settings.dagger_rounds,2);
assert.match(get('#bc-pipeline-plan').textContent,/DAgger: 4 scenarios × 3 flights = 12 per round/);
assert.match(get('#bc-pipeline-plan').textContent,/2 DAgger rounds · up to 37 epochs each/);
pickers[1].value='/dataset/one';wb.data.dataset_plans={'/dataset/one':one};
assert.equal(wb.pipelinePlan('train').settings.dagger_episodes,3);
let submitted;
wb.renderMonitors=()=>{};wb.persistHistory=()=>{};wb.selections={};wb.refresh=async()=>{};
wb.request=async(_url,body)=>{submitted=body;return {id:'test-job',state:'completed',stages:['optimize','collect','train','dagger','validate']};};
await wb.click({target:{closest:()=>({dataset:{action:'all'},disabled:false})}});
assert.equal(submitted.run_all,true);assert.equal(submitted.settings.dagger_episodes,12);
assert.equal(submitted.settings.dagger_epochs,37);assert.equal(submitted.settings.epochs,19);
assert.deepEqual(submitted.inputs,{},'A fresh pipeline does not verify unrelated saved artifacts');
await wb.click({target:{closest:()=>({dataset:{action:'dagger'},disabled:false})}});
assert.equal(submitted.run_all,false);assert.equal(submitted.settings.dagger_episodes,9);
assert.equal(submitted.settings.dagger_epochs,37);
assert.deepEqual(submitted.inputs,{model:'/model/three'});

// Individual Optimize validates its new teacher on the selected scenarios, even with stale source pickers.
wb.settings.scenarios=families.slice(0,3);pickers[0].value='/teacher/obsolete';pickers[1].value='/dataset/obsolete';
wb.renderEpisodePlans();
assert.equal(wb.settings.validation_episodes,2,'The independent one-scenario model keeps its assessment count');
assert.match(get('#bc-teacher-validation-plan').textContent,/3 scenarios × 2 flights = 6 per policy/);
await wb.click({target:{closest:()=>({dataset:{action:'optimize'},disabled:false})}});
assert.equal(submitted.run_all,false);assert.equal(submitted.settings.validation_episodes,6);
assert.deepEqual(submitted.inputs,{});assert.equal(wb.settings.validation_episodes,2);

// Broken source metadata is explicit and never silently falls back to a different source.
pickers[2].value='/model/missing';wb.renderEpisodePlans();wb.lock();
assert.equal(wb.episodeSources.dagger.error,'Selected model scenarios unavailable.');
assert.equal(get('[data-setting="dagger_episodes"]').disabled,true);
assert.equal(get('[data-action="dagger"]').disabled,true);
assert.match(get('#bc-dagger-plan').querySelector('.bc-plan-source').textContent,/Selected model scenarios unavailable/);
assert.equal(wb.pipelinePlan('dagger').error,'Selected model scenarios unavailable.');
wb.settings.scenarios=[];wb.renderEpisodePlans();wb.lock();
assert.equal(get('[data-action="all"]').disabled,true);
assert.match(get('#bc-pipeline-plan').textContent,/Select at least one mission scenario/);
// A CLI job can differ from the browser draft. Show its frozen settings without saving over the draft.
pickers.forEach(picker=>picker.value='');
wb.data.tasks=[];
wb.settings={...wb.settings,scene:'jwst',scenarios:[...families],steps:12000,episodes:40,
  dagger_episodes:4,validation_episodes:8,dagger_enabled:false};
wb.episodePlans={};wb.renderEpisodePlans();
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
wb.renderSettings();wb.renderSchedule();wb.renderEpisodePlans();
assert.equal(stepsField.value,8000);assert.equal(stepsRange.value,8000);
assert.deepEqual(scenarioNodes.map(n=>n.checked),[true,false,false,false]);
assert.ok(daggerSwitches.every(n=>n.checked));
assert.match(get('.bc-schedule-note').textContent,/step 4,000/);
assert.equal(get('[data-setting="episodes"]').value,3);
assert.equal(get('[data-setting="dagger_episodes"]').value,1);
assert.deepEqual(contract('dagger_episodes'),[1,100,1]);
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
assert.deepEqual(contract('dagger_episodes'),[3,99,3]);
assert.match(get('#bc-dagger-plan').querySelector('.bc-plan-source').textContent,/3 scenarios · 1 flights each · Total 3 per round/);
assert.equal(pickers[2].value,'/model/one');
assert.deepEqual(wb.settings,savedDraft);

// Completing the remote job restores the original browser draft and its original scenario count.
activeModel.state='completed';pickers[2].value='';
wb.renderSettings();wb.renderSchedule();wb.renderEpisodePlans();
assert.equal(stepsField.value,12000);
assert.deepEqual(scenarioNodes.map(n=>n.checked),[true,true,true,true]);
assert.ok(daggerSwitches.every(n=>!n.checked));
assert.deepEqual(contract('dagger_episodes'),[4,100,4]);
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

globalThis.document=originalDocument;
console.log('BC scenario-linked controls, source lineage, and DAgger settings checks passed');
