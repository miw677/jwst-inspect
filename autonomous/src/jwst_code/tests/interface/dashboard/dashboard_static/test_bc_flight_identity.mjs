import assert from 'node:assert/strict';
import {BCWorkbench} from '../../../../interface/dashboard/dashboard_static/bc_workbench.js';

const nodes=new Map();
function node(key){
  if(!nodes.has(key))nodes.set(key,{hidden:false,textContent:'',children:[],dataset:{},
    append(...children){this.children.push(...children);},after(...children){this.children=children;},
    querySelector:selector=>node(key+' '+selector),closest:selector=>node(key+' '+selector)});
  return nodes.get(key);
}
let flying=false;
const wb=Object.create(BCWorkbench.prototype);
Object.assign(wb,{enabled:false,node:node('workbench'),root:{querySelector:node,dataset:{},classList:{toggle:()=>{}}},
  mission:node('mission'),missionAnchor:node('mission-anchor'),flightHistory:node('history'),historyAnchor:node('history-anchor'),
  flightNotice:node('notice'),returnToFlight:node('return'),extraNavigation:node('extra'),liveNavigation:node('live'),
  liveRunIds:new Set(),isFlightActive:()=>flying,
  navigation:[node('nav')],navigationLabels:['Mission control'],$:node,selectStage:()=>{},refresh:()=>{}});
const scripted={id:'scripted',config:{controller:'scripted'}};
const bc={id:'bc-cli',config:{controller:'bc'}};
wb.setPolicy('bc',scripted);
assert.equal(wb.mission.hidden,true);
for(const id of ['#ja-imaging','#ja-recording','.ja-close-session'])assert.equal(node(id).hidden,true);
for(const id of ['ja-play','ja-abort','ja-hover'])assert.equal(node('#'+id).closest('.ja-section-actions').hidden,true);
assert.equal(wb.flightNotice.hidden,false);
assert.match(wb.returnToFlight.textContent,/SCRIPTED/);
assert.equal(wb.otherFlightPolicy,'scripted');
assert.equal(wb.flightHistory,node('#bc-live-slot').children[0]);

// Updating the selected flight while staying in BC must restore only genuine BC results.
wb.setPolicy('bc',bc);
assert.equal(wb.mission.hidden,false);assert.equal(node('#ja-recording').hidden,false);
assert.equal(node('live').hidden,false);
assert.equal(wb.flightNotice.hidden,true);assert.equal(wb.returnToFlight.hidden,true);
assert.equal(wb.mission.querySelector('h2').textContent,'BC flight');
// BC flights start from the Step 6 card; the shared Pause / Stop buttons show only while one flies, and their
// section keeps the shared action status line visible.
assert.equal(node('#ja-play').closest('.ja-section-actions').hidden,false);
assert.equal(node('#ja-play').hidden,true);assert.equal(node('#ja-stop').hidden,true);
flying=true;wb.setPolicy('bc',bc);assert.equal(node('#ja-play').hidden,false);assert.equal(node('#ja-stop').hidden,false);
flying=false;

// A teacher started from the Live flight view is a Scripted run shown in the BC workspace with its telemetry.
const teacher={id:'teacher-live',config:{controller:'scripted'}};
wb.adoptLiveFlight(teacher);wb.setPolicy('bc',teacher);
assert.equal(wb.mission.hidden,false);assert.equal(wb.returnToFlight.hidden,true);
assert.equal(wb.mission.querySelector('h2').textContent,'Teacher flight');
wb.setPolicy('bc',scripted);assert.equal(wb.mission.hidden,true);assert.match(wb.returnToFlight.textContent,/SCRIPTED/);
wb.setPolicy('bc',null);
assert.equal(wb.mission.hidden,true);assert.equal(node('#ja-imaging').hidden,true);
assert.match(wb.flightNotice.textContent,/No saved BC flight selected/);

// Leaving the learning workspace returns shared nodes and controls to their original positions.
wb.setPolicy('scripted',scripted);
assert.equal(wb.mission.hidden,false);assert.equal(node('#ja-recording').hidden,false);
assert.equal(node('#ja-play').closest('.ja-section-actions').hidden,false);assert.equal(node('#ja-play').hidden,false);
assert.equal(wb.historyAnchor.children[0],wb.flightHistory);
assert.equal(wb.mission.querySelector('h2').textContent,'Inspection workspace');
assert.equal(node('live').hidden,true);
console.log('BC flight presentation keeps Scripted records separate and restores shared controls.');
