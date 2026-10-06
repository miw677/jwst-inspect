import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {overviewState} from '../../../../interface/dashboard/dashboard_static/stream_state.js';

const child={id:'simple',stream_host:'127.0.0.1',signal_port:49100,media_port:47998,
  stream_width:1920,stream_height:1080,
  status:{state:'running'},manifest:{runtime:{viewport_ready:false,viewport_state:'warming_up'}}};
assert.match(overviewState(child,true).message,/shader compilation/);
assert.equal(overviewState(child,true).url,undefined);
child.manifest.runtime={viewport_ready:true,viewport_state:'ready'};
const ready=overviewState(child,true);
assert.ok(ready.url.includes('signal=49100'));
assert.ok(ready.url.includes('width=1920'));
assert.ok(ready.url.includes('height=1080'));
child.stream_width=undefined;assert.match(overviewState(child,true).message,/resolution is missing/);
child.stream_width=1920;
child.signal_port=49109;assert.notEqual(overviewState(child,true).key,ready.key);
child.status.state='stopped';assert.equal(overviewState(child,true).url,undefined);
assert.match(overviewState(child,true).message,/results and images remain/);
const idleSession={id:'session',state:'idle',revision:1};
const persistent=overviewState(child,true,idleSession);
assert.ok(persistent.url);
assert.equal(overviewState({...child,id:'new-flight'},true,{...idleSession,state:'starting'}).key,persistent.key);
assert.equal(overviewState(child,true,{...idleSession,state:'closed'}).url,undefined);
child.status.state='running';
assert.equal(overviewState(child,true,{...idleSession,state:'closed'}).url,undefined,
  'Closed session wins over a stale running flight record');
assert.match(overviewState(child,true,{...idleSession,state:'closing'}).message,/releasing GPU/);
child.status.state='running';assert.equal(overviewState(child,false).url,undefined);
child.manifest.runtime={viewport_ready:false,viewport_state:'error',viewport_error:'Capture mismatch'};
assert.match(overviewState(child,true).message,/Capture mismatch/);

// Execute the actual viewer against a controllable SDK, DOM and timer boundary.
const listeners={},nodes={};
for(const id of ['status','connect','remote-video'])nodes[id]={textContent:'',disabled:false,
  addEventListener:(event,fn)=>listeners[id+':'+event]=fn};
const clients=[],timers=new Map();let timerId=0,connectFailure=null,deferStart=false;
class Streamer {
  constructor(){clients.push(this);this.streamStatus='none';this.disposed=false;}
  async connect(options){
    this.options=options;
    if(connectFailure){const failure=connectFailure;connectFailure=null;throw failure;}
    if(deferStart){this.streamStatus='starting';return {status:'inProgress'};}
    this.streamStatus='streaming';options.streamConfig.onStart({status:'success'});
  }
  async terminate(remote){
    assert.equal(remote,false,'Reconnect must not terminate the remote Isaac session');
    this.disposed=true;this.streamStatus='none';this.options.streamConfig.onStop();
    return {status:'success'};
  }
}
const context=vm.createContext({URLSearchParams,location:{search:'?host=localhost&signal=49100&media=47998&width=1920&height=1080'},
  document:{getElementById:id=>nodes[id]},window:{addEventListener:(event,fn)=>listeners[event]=fn},
  AppStreamer:Streamer,StreamType:{DIRECT:'direct'},StreamStatus:{NONE:'none',STARTING:'starting',STOPPING:'stopping'},
  LogLevel:{WARN:'warn'},EventStatus:{SUCCESS:'success',ERROR:'error',IN_PROGRESS:'inProgress'},
  setTimeout:(fn,ms)=>{timers.set(++timerId,{fn,ms});return timerId;},clearTimeout:id=>timers.delete(id)});
const source=fs.readFileSync(new URL('../../../../interface/dashboard/dashboard_static/viewer.js',import.meta.url),'utf8');
vm.runInContext(source.replace(/^import[^\n]+\n/,''),context);
await new Promise(resolve=>setImmediate(resolve));
assert.equal(clients.length,1);assert.match(nodes.status.textContent,/waiting for video/);
assert.equal(clients[0].options.streamConfig.width,1920);
assert.equal(clients[0].options.streamConfig.height,1080);
listeners['remote-video:playing']();assert.equal(nodes.status.textContent,'Live overview');
clients[0].options.streamConfig.onStop();assert.equal(timers.size,1);
clients[0].options.streamConfig.onStop();assert.equal(timers.size,1,'Duplicate disconnects do not spawn retries');
const [id,timer]=[...timers][0];timers.delete(id);timer.fn();
await new Promise(resolve=>setImmediate(resolve));
assert.equal(clients.length,2);assert.equal(timers.size,0,'Stopping the old client cannot restart it');
assert.equal(clients[0].disposed,true,'Release the old browser backend before creating another client');
clients[0].options.streamConfig.onStop();assert.equal(timers.size,0,'Ignore stale callbacks');

// SDK 6.7 rejects with {status, info}, not necessarily an Error carrying .message.
connectFailure={status:'error',info:'The renderer is busy'};
listeners['connect:click']();
await new Promise(resolve=>setImmediate(resolve));
assert.match(nodes.status.textContent,/renderer is busy.*retrying/);
assert.doesNotMatch(nodes.status.textContent,/undefined/);
assert.equal(timers.size,1);
const [failureId,failureTimer]=[...timers][0];timers.delete(failureId);failureTimer.fn();
await new Promise(resolve=>setImmediate(resolve));
assert.equal(clients.length,4,'A failed SDK instance is replaced on retry');
assert.match(nodes.status.textContent,/waiting for video/);

clients.at(-1).streamStatus='stopping';
listeners['connect:click']();
await new Promise(resolve=>setImmediate(resolve));
assert.equal(clients.length,4,'Do not overlap a new handshake with SDK teardown');
assert.match(nodes.status.textContent,/previous stream connection/);
clients.at(-1).streamStatus='stopped';
const [pendingId,pendingTimer]=[...timers][0];timers.delete(pendingId);pendingTimer.fn();
await new Promise(resolve=>setImmediate(resolve));
assert.equal(clients.length,5);
listeners.pagehide();assert.equal(timers.size,0,'Leaving the iframe stops reconnect activity');
await new Promise(resolve=>setImmediate(resolve));
assert.equal(clients.at(-1).disposed,true);
clients.at(-1).options.streamConfig.onStop();assert.equal(timers.size,0);

// Direct connect can resolve before its asynchronous onStart callback arrives.
deferStart=true;
vm.runInNewContext(source.replace(/^import[^\n]+\n/,''),{...context});
await new Promise(resolve=>setImmediate(resolve));
const pendingClient=clients.at(-1);
assert.equal(pendingClient.streamStatus,'starting');
listeners.pagehide();
await new Promise(resolve=>setImmediate(resolve));
assert.equal(pendingClient.disposed,false,'SDK refuses disposal while a handshake is starting');
const closedMessage=nodes.status.textContent;
pendingClient.streamStatus='streaming';
pendingClient.options.streamConfig.onStart({status:'success'});
await new Promise(resolve=>setImmediate(resolve));
assert.equal(pendingClient.disposed,true,'Delayed startup must release a client whose page already closed');
assert.equal(nodes.status.textContent,closedMessage,'Late callbacks do not update the closed page');
assert.equal(timers.size,0,'Late startup must not reconnect a closed page');
console.log('Stream checks passed: warm-up, closed sessions, SDK error details, client disposal, retry and teardown.');
