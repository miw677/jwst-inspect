import assert from 'node:assert/strict';
import {motionDirection,operatorPresentation} from '../../../../interface/dashboard/dashboard_static/flight_controls.js';

const live={enabled:true,active:true,phase:'inspect',commanded_move:[1,-1,1],commanded_turn:[0,1,-1]};
assert.equal(motionDirection(live),'Move: Forward + Left + Closer · Turn: Yaw left + Roll left');
assert.equal(motionDirection({...live,commanded_move:[-1,1,-1],commanded_turn:[1,-1,1]}),
  'Move: Back + Right + Farther · Turn: Pitch up + Yaw right + Roll right');
assert.equal(motionDirection({}),'Motion command not recorded');
assert.equal(operatorPresentation(live,true).active,true);
assert.equal(operatorPresentation(live,false).active,false);
for(const recovery_state of ['retreat','return']){
  const view=operatorPresentation({...live,recovery_state,safety_failed:true},true);
  assert.equal(view.active,false);assert.equal(view.takeover,false);
  assert.match(view.text,/Recovery/);assert.match(view.text,/Safety failed/);
}
const completed=operatorPresentation({...live,active:false,recovery_state:'completed',safety_failed:true},true);
assert.equal(completed.takeover,true);assert.match(completed.text,/Recovery completed.*Safety failed/);
assert.match(operatorPresentation({...live,recovery_state:'completed'},true).text,/Move: Forward/,
  'A later manual takeover shows its actual motion rather than the old completed recovery');
assert.match(operatorPresentation({...live,active:false,recovery_state:'failed',recovery_failure:'Return timed out'},true).text,
  /Recovery failed.*Return timed out/);
for(const recovery_state of ['completed','failed']){
  const terminal=operatorPresentation({...live,enabled:false,active:false,recovery_state,safety_failed:true},false);
  assert.match(terminal.text,/Recovery/);assert.match(terminal.text,/Safety failed/);
  assert.equal(terminal.active,false);assert.equal(terminal.takeover,false);
}
console.log('Operator presentation checks passed: authoritative axes, recovery locks and retained safety failure.');
