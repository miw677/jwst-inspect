// Keep renderer warm-up distinct from an established video connection.
export function overviewState(child, enabled, session) {
  if(!child)return {key:'',message:'Start a run to view the overview'};
  if(!enabled)return {key:'',message:'Live WebRTC is disabled for this run'};
  const state=child.status?.state||child.state, runtime=child.manifest?.runtime||{};
  if(session?.state==='closing')return {key:'',message:'Closing session · releasing GPU'};
  if(['closed','failed'].includes(session?.state))
    return {key:'',message:'Session ended · recorded results and images remain available'};
  const open=['starting','running','paused','idle'].includes(session?.state);
  if(!open&&['completed','stopped','failed','interrupted','cancelled'].includes(state))
    return {key:'',message:'Run ended · recorded results and images remain available'};
  if(runtime.viewport_state==='error')return {key:'',message:'Renderer unavailable · '+(runtime.viewport_error||'See worker log')};
  if((runtime.viewport_ready||open&&session?.revision>0)&&child.stream_host&&Number.isInteger(child.signal_port)&&Number.isInteger(child.media_port)&&(open||['running','paused'].includes(state))) {
    if(!Number.isInteger(child.stream_width)||!Number.isInteger(child.stream_height))
      return {key:'',message:'Stream resolution is missing. Start a new run with the current worker.'};
    const query=new URLSearchParams({host:child.stream_host,signal:child.signal_port,media:child.media_port,
      width:child.stream_width,height:child.stream_height});
    return {key:(session?.id||child.id)+':'+query.toString(),url:'viewer.html?'+query,message:''};
  }
  if(runtime.viewport_state==='unavailable')return {key:'',message:'This worker has no overview viewport'};
  if(runtime.viewport_state==='warming_up'||state==='starting'||state==='running'||state==='paused')
    return {key:'',message:'Preparing renderer · first-time shader compilation can take several minutes. Video connects when frames are ready.'};
  return {key:'',message:'Waiting for the Slurm worker to start'};
}
