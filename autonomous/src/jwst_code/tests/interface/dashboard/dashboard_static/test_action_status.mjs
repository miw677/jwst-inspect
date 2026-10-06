import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

// Exercise the real app feedback helpers, including a control POST that already returns its final state.
const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js',import.meta.url),'utf8');
const helpers=source.slice(source.indexOf('function message('),source.indexOf('\nconst configuredSteps='));
const status={textContent:'',error:false,classList:{
  toggle(name,value){assert.equal(name,'ja-error');status.error=value;},
  contains(name){assert.equal(name,'ja-error');return status.error;}
}};
let writes=0;
const context=vm.createContext({$:()=>status,text:(_,value)=>{status.textContent=value;writes++;}});
vm.runInContext(`let run=null,pendingLifecycle=null;
  const terminal=new Set(['completed','stopped','failed','cancelled','interrupted']);
  ${helpers}
  function setRun(value){run=value;}`,context);
const flight=(state,session=null,id='one')=>({id,children:[{status:{state}}],session:session?{state:session}:null});
const advance=(previous,next)=>{context.setRun(next);context.updateLifecycle(previous);};
const unchanged=value=>advance(value,value);

// A fresh page/history selection starts from the actual saved state, not the generic setup instruction.
for(const state of ['running','paused']){
  context.message('Configure the run, then start through Slurm.');
  advance(null,flight(state,state));
  assert.match(status.textContent,state==='running'?/^Running/:/^Paused/);
}

// Queued/starting is replaced as soon as the actual worker is running, without requiring it to end first.
for(const before of [flight('queued'),flight('starting','starting')]){
  context.message('Started · waiting for workstation resources');
  advance(before,flight('running','running'));
  assert.match(status.textContent,/^Running/);
  const count=writes;
  unchanged(flight('running','running'));
  assert.equal(writes,count,'Steady-state polling must not rewrite feedback');
}
// Fast acknowledgement: state was already updated by the POST response; the pending request still resolves.
for(const [command,state,session,expected] of [
  ['start','running','running',/^Running/],['pause','paused','paused',/^Paused/],
  ['resume','running','running',/^Running/],['stop','stopped','idle',/Ready to start again/],
  ['close_session','stopped','closed',/GPU released/]
]){
  const value=flight(state,session);
  context.setRun(value);context.lifecycleRequest(command,`${command} requested`);
  unchanged(value);
  assert.match(status.textContent,expected);
}
// Old statuses cannot prematurely clear a newly submitted request.
for(const [command,value] of [['pause',flight('running','running')],['resume',flight('paused','paused')],
  ['stop',flight('running','running')],['close_session',flight('stopped','idle')]]){
  context.setRun(value);context.lifecycleRequest(command,`${command} pending`);
  unchanged(value);
  assert.equal(status.textContent,`${command} pending`);
}
// Starting another flight in the same session must wait for the new run, not reuse the old saved episode.
const old=flight('stopped','idle','old');
context.setRun(old);context.lifecycleRequest('start','Starting a new flight…','old');
unchanged(old);
assert.equal(status.textContent,'Starting a new flight…');
advance(old,flight('stopped',null,'old'));
assert.equal(status.textContent,'Starting a new flight…');
advance(old,flight('running','running','old'));
assert.equal(status.textContent,'Starting a new flight…','Restart must acknowledge the new run identity');
advance(old,flight('running','running','new'));
assert.match(status.textContent,/^Running/);
// A genuinely new short flight may finish before the next poll.
context.lifecycleRequest('start','Starting…','old');
advance(old,flight('completed',null,'new'));
assert.match(status.textContent,/Run ended/);
context.lifecycleRequest('start','Starting…','old');
advance(old,flight('completed','idle','new'));
assert.match(status.textContent,/Ready to start again/);

// Photo/maneuver feedback survives normal polling, and a detailed error survives even a state transition.
for(const label of ['Photo requested · applied at the next control step','Hover requested · applied at the next control step']){
  context.message(label);unchanged(flight('running','running'));
  assert.equal(status.textContent,label);
}
context.message('The worker could not apply this command',true);
advance(flight('starting'),flight('running'));
assert.equal(status.textContent,'The worker could not apply this command');
assert.equal(status.error,true);
context.lifecycleRequest('start','Starting…');
unchanged(flight('running'));
assert.match(status.textContent,/^Running/);
assert.equal(status.error,false);

// Controls used in Isaac or another tab also produce meaningful state transitions.
for(const [before,after,expected] of [
  [flight('running','running'),flight('paused','paused'),/^Paused/],
  [flight('paused','paused'),flight('running','running'),/^Running/],
  [flight('running','running'),flight('stopped','idle'),/Ready to start again/],
  [flight('stopped','closing'),flight('stopped','closed'),/GPU released/],
  [flight('running'),flight('failed'),/worker error/]
]){
  context.message('Earlier feedback');advance(before,after);assert.match(status.textContent,expected);
}
assert.equal(status.error,true);
console.log('Dashboard action feedback: worker transitions, acknowledgements and retained command/error feedback passed.');
