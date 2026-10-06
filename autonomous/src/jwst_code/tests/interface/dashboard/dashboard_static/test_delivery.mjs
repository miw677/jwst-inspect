import assert from 'node:assert/strict';
import {deliveryRows,deliveryDetails} from '../../../../interface/dashboard/dashboard_static/handoff_view.js';

const packages=[
  {path:'/results/scripted/run',relative_path:'.',status:'completed',finalized:true},
  {path:'/results/bc/run/dagger/round_01',relative_path:'dagger/round_01',stage:'dagger',status:'running',finalized:false},
  {path:'/results/bc/run/validate/case_01',relative_path:'validate/case_01',stage:'validate',status:'failed',finalized:true,error:'Export denied'},
];
assert.deepEqual(deliveryRows(undefined),[]);
assert.equal(deliveryDetails([]),null);
assert.equal(deliveryRows(packages)[0].status,'Saved');
assert.equal(deliveryRows(packages,{stage:'dagger'})[0].status,'Recording');
assert.equal(deliveryRows(packages,{stage:'dagger',taskState:'completed'})[0].status,'Incomplete');
assert.deepEqual(deliveryRows(packages,{stage:'optimize'}),[]);
assert.equal(deliveryRows(packages,{stage:'validate'})[0].error,'Export denied');
assert.equal(deliveryRows(packages,{stage:'validate'})[0].status,'Finalized with errors');
assert.equal(deliveryRows([{...packages[2],error:'Native simulation stopped unexpectedly'}])[0].status,
  'Finalized with errors');
assert.equal(deliveryRows([{...packages[2],finalized:false}])[0].status,'Incomplete');
const documentBefore=globalThis.document;
globalThis.document={createElement:tag=>({tag,style:{},children:[],append(...children){this.children.push(...children);}})};
const details=deliveryDetails(packages,{stage:'dagger',taskState:'completed'});
assert.equal(details.tag,'details');
assert.equal(details.open,false);
assert.equal(details.children[0].textContent,'Flight delivery packages · 1');
assert.equal(details.children[1].textContent,'dagger/round_01 · Incomplete');
assert.equal(details.children[2].textContent,'/results/bc/run/dagger/round_01');
details.open=true;
assert.equal(deliveryDetails(packages,{open:details.open}).open,true);
globalThis.document=documentBefore;
console.log('Shared flight/BC delivery package display checks passed.');
