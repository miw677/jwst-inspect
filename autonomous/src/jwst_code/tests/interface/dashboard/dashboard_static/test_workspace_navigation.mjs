import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js',import.meta.url),'utf8');
const selection=source.slice(source.indexOf('function selectPolicy('),source.indexOf("\n$('#ja-policy-buttons').addEventListener"));
const controls=source.slice(source.indexOf('function refreshControls('),source.indexOf('\nfunction selectedChildren('));
const action=source.slice(source.indexOf('async function action('),source.indexOf("\n$('#ja-play').addEventListener"));
const selectRun=source.slice(source.indexOf('function selectRun('),source.indexOf('\nfunction clearImages('));
const historyHelpers=source.slice(source.indexOf('function renderHistory('),source.indexOf("\n$$('[data-score-range]')"));
const buttons=['scripted','bc','ppo'].map(name=>({dataset:{policy:name},disabled:true}));
const policies=buttons.map(button=>({name:button.dataset.policy,available:button.dataset.policy!=='ppo'}));
const elements=new Map();
const $=selector=>{
  if(!elements.has(selector))elements.set(selector,{value:'',checked:false,dataset:{},querySelectorAll:()=>[],replaceChildren(...items){this.items=items;}});
  return elements.get(selector);
};
const input={disabled:false};
const $$=selector=>selector==='[data-policy]'?buttons:[input];
let forms=0,restored=null,flightActive=true,replaced=null,lifecyclePrevious='untouched';
const context=vm.createContext({$, $$,policies,root:{},busy:false,policy:'bc',run:{
  id:'one',config:{controller:'scripted',checkpoint:'',inspection_target:'mirror'},
  children:[{scene:'group1',status:{state:'running'}}],session:{state:'running'}},
  URL,location:{href:'http://127.0.0.1:8094/?policy=bc&keep=yes#flight'},
  history:{replaceState:(_,__,url)=>{replaced=url.href;}},active:()=>flightActive,
  sessionOpen:()=>['starting','running','paused','idle','closing'].includes(context.run?.session?.state),configToForm:config=>{restored=config;context.policy=config.controller;},
  formChanged:()=>{forms++;},capabilities:{controllers:{scripted:true,bc:true},can_launch:true},
  refreshPolicyControls:(_,__,___,locked)=>{buttons.forEach(button=>button.disabled=locked);},
  operatorControls:{update:()=>{}},chosen:()=>undefined,text:()=>{},
  workbench:{setPolicy:()=>{},activeTask:()=>null,refreshHandoffControl:()=>{}},
  selectionVersion:0,displayedEpisode:null,view:'group1',series:{},Series:class {},lastImageKey:'',
  pendingLifecycle:null,inheritedFlightSettings:{},coverageView:null,coverageVisit:'latest',clearImages:()=>{},render:()=>{},
  updateLifecycle:previous=>{lifecyclePrevious=previous;},runs:[],poll:()=>{},
  terminal:new Set(['completed','stopped','failed','cancelled','interrupted']),
  Option:class {constructor(text,value){this.text=text;this.value=value;}},sceneName:()=> 'JWST'});
vm.runInContext(selection+'\n'+controls+'\n'+selectRun+'\n'+historyHelpers,context);

// Running/paused sessions lock parameters but still let the user reach the actual Scripted workspace.
context.refreshControls();
assert.equal(input.disabled,true);
assert.deepEqual(buttons.map(button=>button.disabled),[false,false,true]);
const configBefore=JSON.stringify(context.run.config);
context.selectPolicy('scripted');
assert.equal(restored,context.run.config);
assert.equal(context.policy,'scripted');
assert.equal(replaced,'http://127.0.0.1:8094/?policy=scripted&keep=yes#flight');
context.selectPolicy('bc');
assert.equal(context.policy,'bc');assert.equal(forms,1);
assert.equal(JSON.stringify(context.run.config),configBefore,'Workspace navigation cannot edit the running config');
context.selectPolicy('ppo');assert.equal(context.policy,'bc','Unavailable controller stays unavailable');
context.busy=true;context.refreshControls();
assert.ok(buttons.every(button=>button.disabled));
context.selectPolicy('scripted');assert.equal(context.policy,'bc');context.busy=false;

// Selecting a saved or active run initializes feedback once; internal polling migration preserves pending feedback.
const selected=context.run;
context.selectRun(selected);assert.equal(lifecyclePrevious,null);
lifecyclePrevious='untouched';context.pendingLifecycle={command:'start'};
context.selectRun(selected,true);assert.equal(lifecyclePrevious,'untouched');
assert.equal(context.pendingLifecycle.command,'start');

// Even an open session viewed from another workspace restarts with its existing controller/model configuration.
flightActive=false;context.run.session.state='idle';context.policy='ppo';
let posted=null;
Object.assign(context,{refreshControls:()=>{},readForm:()=>({config:{controller:'ppo',checkpoint:'other'}}),
  request:async(_,body)=>{posted=body;return context.run;},lifecycleRequest:()=>{},message:()=>{},
  render:()=>{},poll:()=>{}});
vm.runInContext(action,context);
await context.action();
assert.equal(posted.command,'start');assert.equal(posted.config,selected.config);
assert.equal(posted.config.controller,'scripted');assert.equal(posted.config.checkpoint,'');

// The existing history selector stays within its workspace and chooses a genuine CLI BC flight when idle.
const savedBC={id:'bc-cli',created_at:2,config:{controller:'bc'},children:[{scene:'group1',status:{state:'completed'}}]};
context.run.session.state='closed';context.run.children[0].status.state='stopped';context.policy='scripted';
context.runs=[context.run,savedBC];
context.selectPolicy('bc');
assert.equal(context.run.id,'bc-cli');
assert.deepEqual($('#ja-history').items.map(item=>item.value),['','bc-cli']);
assert.equal(context.initialRun(),savedBC);
context.runs[0].session.state='running';context.runs[0].children[0].status.state='running';
assert.equal(context.initialRun(),context.runs[0],'Page load must retain access to an active other-policy session');
context.runs=[];
assert.equal(context.initialRun(),null,'No BC results must not fall back to a Scripted record');
console.log('Dashboard workspace navigation, URL retention, session locking and initial feedback checks passed.');
