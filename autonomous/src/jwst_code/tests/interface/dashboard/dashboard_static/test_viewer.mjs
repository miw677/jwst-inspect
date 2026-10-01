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
child.status.state='running';assert.equal(overviewState(child,false).url,undefined);
child.manifest.runtime={viewport_ready:false,viewport_state:'error',viewport_error:'Capture mismatch'};
assert.match(overviewState(child,true).message,/Capture mismatch/);

// Execute the actual viewer against a controllable SDK, DOM and timer boundary.
const listeners={},nodes={};
for(const id of ['status','connect','remote-video'])nodes[id]={textContent:'',disabled:false,
  addEventListener:(event,fn)=>listeners[id+':'+event]=fn};
const clients=[],timers=new Map();let timerId=0;
class Streamer {
  constructor(){clients.push(this);}
  async connect(options){this.options=options;options.streamConfig.onStart({status:'success'});}
  async stop(){this.options.streamConfig.onStop();}
}
const context=vm.createContext({URLSearchParams,location:{search:'?host=localhost&signal=49100&media=47998&width=1920&height=1080'},
  document:{getElementById:id=>nodes[id]},window:{addEventListener:(event,fn)=>listeners[event]=fn},
  AppStreamer:Streamer,StreamType:{DIRECT:'direct'},LogLevel:{WARN:'warn'},EventStatus:{SUCCESS:'success'},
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
clients[0].options.streamConfig.onStop();assert.equal(timers.size,0,'Ignore stale callbacks');
listeners.pagehide();assert.equal(timers.size,0,'Leaving the iframe stops reconnect activity');
clients[1].options.streamConfig.onStop();assert.equal(timers.size,0);
console.log('Stream checks passed: warm-up gating, independent ports, actual video status, reconnect and teardown.');
