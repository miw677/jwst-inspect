import {AppStreamer,StreamType,LogLevel,EventStatus} from './vendor/stream.js';
const params=new URLSearchParams(location.search),host=params.get('host');
const status=document.getElementById('status'),button=document.getElementById('connect');
const video=document.getElementById('remote-video');
let client=null,generation=0,retryTimer=null,retries=0,connecting=false,closed=false;
function retry(token){
  if(closed||token!==generation||retryTimer||retries>=5)return;
  const seconds=Math.min(30,3*2**retries++);
  status.textContent=`Stream disconnected · retrying in ${seconds} s`;
  retryTimer=setTimeout(()=>{retryTimer=null;connect();},seconds*1000);
}
async function connect(){
  if(closed||connecting)return;
  connecting=true;
  clearTimeout(retryTimer);retryTimer=null;
  const token=++generation;
  button.disabled=true;
  try{
    if(!host||!/^[-a-zA-Z0-9.]+$/.test(host))throw Error('Invalid stream host');
    const signal=Number(params.get('signal')),media=Number(params.get('media'));
    if(![signal,media].every(v=>Number.isInteger(v)&&v>0&&v<=65535))throw Error('Invalid stream port');
    const width=Number(params.get('width')),height=Number(params.get('height'));
    if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||width>7680||height<1||height>4320)
      throw Error('Invalid stream resolution');
    if(client)await client.stop();
    client=new AppStreamer();status.textContent='Connecting to the ready renderer…';
    await client.connect({streamSource:StreamType.DIRECT,logLevel:LogLevel.WARN,streamConfig:{
      server:host,signalingServer:host,signalingPort:signal,mediaServer:host,mediaPort:media,
      width,height,fps:30,videoElementId:'remote-video',audioElementId:'remote-audio',
      enableMic:false,authenticate:false,forceWSS:false,autoLaunch:true,
      onStart:event=>{if(token===generation)status.textContent=event.status===EventStatus.SUCCESS?'Connected · waiting for video frames':'Connecting · '+(event.info||event.status);},
      onStop:()=>{if(token===generation){status.textContent='Stream disconnected · use Reconnect to retry';retry(token);}},
      onStreamStatusChange:value=>{if(token===generation&&String(value).toLowerCase().includes('error'))retry(token);}
    }});
  }catch(e){status.textContent='Connection unavailable: '+e.message;retry(token);}finally{button.disabled=false;connecting=false;}
}
video.addEventListener('playing',()=>{if(!closed){status.textContent='Live overview';retries=0;}});
button.addEventListener('click',()=>{retries=0;connect();});
window.addEventListener('pagehide',()=>{closed=true;++generation;clearTimeout(retryTimer);if(client)client.stop();});
connect();
