import {AppStreamer,StreamType,StreamStatus,LogLevel,EventStatus} from './vendor/stream.js';
const params=new URLSearchParams(location.search),host=params.get('host');
const status=document.getElementById('status'),button=document.getElementById('connect');
const video=document.getElementById('remote-video');
let client=null,generation=0,retryTimer=null,retries=0,connecting=false,closed=false;
function errorMessage(error){
  const detail=error?.info??error?.message??error;
  if(typeof detail==='string'&&detail.trim())return detail;
  if(typeof detail?.message==='string')return detail.message;
  return error?.status?'Stream status: '+error.status:'The stream connection could not be established';
}
function retry(token,reason='Stream disconnected'){
  if(closed||token!==generation||retryTimer)return;
  if(retries>=5){status.textContent=reason+' · use Reconnect to retry';return;}
  const seconds=Math.min(30,3*2**retries++);
  status.textContent=`${reason} · retrying in ${seconds} s`;
  retryTimer=setTimeout(()=>{retryTimer=null;connect();},seconds*1000);
}
async function releaseClient(){
  if(!client)return true;
  if([StreamStatus.STARTING,StreamStatus.STOPPING].includes(client.streamStatus))return false;
  // Direct-mode false disposes this browser client, without ending the Isaac allocation.
  if(client.streamStatus!==StreamStatus.NONE){
    const result=await client.terminate(false);
    if(result?.status===EventStatus.IN_PROGRESS)return false;
    if(result?.status===EventStatus.ERROR)throw result;
  }
  client=null;
  return true;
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
    if(!await releaseClient()){retry(token,'Waiting for the previous stream connection to finish');return;}
    client=new AppStreamer();status.textContent='Connecting to the ready renderer…';
    await client.connect({streamSource:StreamType.DIRECT,logLevel:LogLevel.WARN,streamConfig:{
      server:host,signalingServer:host,signalingPort:signal,mediaServer:host,mediaPort:media,
      width,height,fps:30,videoElementId:'remote-video',audioElementId:'remote-audio',
      enableMic:false,authenticate:false,forceWSS:false,autoLaunch:true,
      onStart:event=>{if(closed){releaseClient().catch(()=>{});return;}if(token===generation){
        if(event.status===EventStatus.ERROR)retry(token,'Connection unavailable: '+errorMessage(event));
        else status.textContent=event.status===EventStatus.SUCCESS?'Connected · waiting for video frames':'Connecting · '+errorMessage(event);
      }},
      onStop:event=>{if(token===generation&&!closed)
        retry(token,event?.status===EventStatus.ERROR?'Stream disconnected: '+errorMessage(event):'Stream disconnected');},
      onStreamStatusChange:value=>{if(token===generation&&String(value).toLowerCase().includes('error'))retry(token);}
    }});
    if(closed)await releaseClient();
  }catch(e){retry(token,'Connection unavailable: '+errorMessage(e));}finally{button.disabled=false;connecting=false;}
}
video.addEventListener('playing',()=>{if(!closed){status.textContent='Live overview';retries=0;}});
button.addEventListener('click',()=>{retries=0;connect();});
window.addEventListener('pagehide',()=>{closed=true;++generation;clearTimeout(retryTimer);releaseClient().catch(()=>{});});
connect();
