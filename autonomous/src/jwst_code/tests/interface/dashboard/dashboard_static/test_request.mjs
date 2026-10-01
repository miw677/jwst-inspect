import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

// Exercise the actual shared request helper without booting the Dashboard or a GPU task.
const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/app.js',import.meta.url),'utf8');
const helper=source.slice(source.indexOf('async function request('),source.indexOf('\nfunction message('));
assert.ok(helper.startsWith('async function request('));
const reply=(status,value)=>({status,ok:status>=200&&status<300,statusText:'Error',json:async()=>value});
const denied=()=>reply(403,{error:'Missing dashboard request token'});
function client(responses,initialToken='A') {
  const calls=[];
  const context=vm.createContext({fetch:async(path,options)=>{
    calls.push({path,options});
    const result=responses.shift();
    assert.ok(result,'Unexpected extra request');
    if(result instanceof Error)throw result;
    return result;
  }});
  vm.runInContext(`let token=${JSON.stringify(initialToken)};\n${helper}`,context);
  return {calls,request:context.request};
}

// An API restart rotates A to B. Recover only the token; preserve the submitted settings and endpoint.
for(const path of ['/api/runs','/api/learning','/api/learning/saved-task/cancel']) {
  const {calls,request}=client([denied(),reply(200,{token:'B'}),reply(200,{id:'one-task'})]);
  const settings={steps:6000,trials:2};
  assert.equal((await request(path,settings)).id,'one-task');
  assert.deepEqual(calls.map(c=>c.path),[path,'/api/config',path]);
  assert.equal(calls[0].options.headers['X-JWST-Token'],'A');
  assert.equal(calls[2].options.headers['X-JWST-Token'],'B');
  assert.equal(calls[0].options.body,calls[2].options.body);
  assert.equal(calls[1].options.method,undefined);
}

// No retry loop if another restart happens during recovery.
{
  const {calls,request}=client([denied(),reply(200,{token:'B'}),denied()]);
  await assert.rejects(request('/api/learning',{}),/Missing dashboard request token/);
  assert.equal(calls.length,3);
}
// A disconnected API or ambiguous submission must never create a second POST.
for(const response of [new Error('Network disconnected'),reply(500,{error:'Server error'}),
  reply(403,{error:'Cross-origin request rejected'}),reply(400,{error:'Invalid settings'}),
  reply(409,{error:'Submission uncertain',run_id:'existing'})]) {
  const {calls,request}=client([response]);
  await assert.rejects(request('/api/learning',{}),error=>{
    if(response.status===409)assert.equal(error.run_id,'existing');
    return true;
  });
  assert.equal(calls.length,1);
}
for(const refresh of [new Error('API offline'),reply(500,{error:'Config unavailable'}),reply(200,{})]) {
  const {calls,request}=client([denied(),refresh]);
  await assert.rejects(request('/api/learning',{}));
  assert.equal(calls.length,2);
}
{
  const {calls,request}=client([denied()]);
  await assert.rejects(request('/api/runs'),/Missing dashboard request token/);
  assert.equal(calls.length,1);
}
{
  const {calls,request}=client([reply(200,{ok:true}),reply(200,{id:'created'})]);
  assert.equal((await request('/api/config')).ok,true);
  assert.equal((await request('/api/learning',{})).id,'created');
  assert.equal(calls.length,2);
}
console.log('Shared Dashboard token recovery checks passed');
