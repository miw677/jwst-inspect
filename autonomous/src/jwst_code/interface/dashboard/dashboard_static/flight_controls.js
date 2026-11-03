// Operator controls only send shared worker commands; no physics or flight decisions live in the page.
export function motionDirection(state){
  const names={commanded_move:[['Forward','Back'],['Right','Left'],['Closer','Farther']],
    commanded_turn:[['Pitch up','Pitch down'],['Yaw left','Yaw right'],['Roll right','Roll left']]};
  const parts=[];
  for(const [key,axes] of Object.entries(names)){
    const vector=state[key];if(!Array.isArray(vector))continue;
    const directions=vector.flatMap((value,i)=>value?[axes[i][value>0?0:1]]:[]);
    parts.push(`${key==='commanded_move'?'Move':'Turn'}: ${directions.join(' + ')||'hold'}`);
  }
  return parts.join(' · ')||'Motion command not recorded';
}
export function operatorPresentation(state={},running=false){
  const recovering=['retreat','return'].includes(state.recovery_state);
  const mode=recovering?`Recovery · ${state.recovery_state==='retreat'?'retreating':'returning'}`:
    state.recovery_state==='failed'?'Recovery failed':state.active?'Manual control':'Automatic';
  const detail=state.recovery_state==='failed'?state.recovery_failure||'Recovery could not complete':
    state.active?motionDirection(state):state.recovery_state==='completed'?'Recovery completed':state.phase||'';
  const hasOutcome=['completed','failed'].includes(state.recovery_state)||state.safety_failed;
  const text=state.enabled||hasOutcome?`${mode}${detail?' · '+detail:''}${state.safety_failed?' · Safety failed':''}`:
    'Available during Scripted flight';
  return {text,recovering,active:running&&!!state.enabled&&!!state.active&&!recovering,
    takeover:running&&!!state.enabled&&!state.active&&!recovering&&['approach','hold','inspect'].includes(state.phase)};
}
export function setupFlightControls(root, send) {
  const $=selector=>root.querySelector(selector);
  const sidebar=$('.ja-sidebar'), scene=$('.ja-policy-section');
  const group=(label,id)=>{const node=document.createElement('details');node.className='ja-section ja-control-group';node.id=id;
    const heading=document.createElement('summary');heading.textContent=label;node.append(heading);return node;};
  const manual=group('Manual flight & camera direction','ja-manual-controls');
  manual.innerHTML+='<div class="ja-control-buttons"><button data-command="manual">Manual takeover</button><button data-command="automatic">Resume automatic</button></div><div class="ja-hint" id="ja-manual-state" role="status" aria-live="polite">Available during Scripted flight</div>';
  const pad=(label,rows)=>{const title=document.createElement('p');title.textContent=label;manual.append(title);
    for(const row of rows){const line=document.createElement('div');line.className='ja-direction-row';
      for(const [name,kind,values] of row){const button=document.createElement('button');button.type='button';button.textContent=name;
        if(values){button.dataset.kind=kind;button.dataset.vector=values.join(',');}else button.dataset.command=kind;
        line.append(button);}manual.append(line);}};
  pad('Move · relative to target',[[['↑ Forward','move',[1,0,0]]],
    [['← Left','move',[0,-1,0]],['■ Brake','brake'],['Right →','move',[0,1,0]]],
    [['↓ Back','move',[-1,0,0]]],[['⇧ Up · Closer','move',[0,0,1]],['⇩ Down · Farther','move',[0,0,-1]]]]);
  pad('Camera direction · turns Inspector',[[['↑ Pitch','turn',[1,0,0]]],
    [['← Yaw','turn',[0,1,0]],['Yaw →','turn',[0,-1,0]]],
    [['↓ Pitch','turn',[-1,0,0]]],[['↶ Roll','turn',[0,0,-1]],['↷ Roll','turn',[0,0,1]]]]);
  manual.innerHTML+='<button type="button" data-command="look_at_target">Look at target</button><label class="ja-field">Move speed · m/s<input type="range" min="0.01" max="0.8" step="0.01" data-live-control="speed_mps" value="0.1"/></label><label class="ja-field">Turn speed · deg/s<input type="range" min="0.1" max="10" step="0.1" data-live-control="turn_degps" value="2"/></label><div class="ja-hint">Click to move · Brake to hold · hold to turn. Up = Closer; Down = Farther.</div>';
  const lighting=group('Lighting','ja-lighting-controls');
  const fillDirections=[['positive_x','+X'],['negative_x','−X'],['positive_y','+Y'],['negative_y','−Y'],
    ['positive_z','+Z'],['negative_z','−Z']];
  const lightSlider=(name,label,maximum,initial=1)=>`<label class="ja-field">${label} · ${initial==null?'—':initial+'×'}<input type="range" data-live-control="${name}" data-light-label="${label}" min="0" max="${maximum}" step="0.05" value="${initial??0}"/></label>`;
  lighting.innerHTML+=lightSlider('lamp_brightness','Inspector lights',4)+lightSlider('fill_brightness','All fill lights',2,null)+
    '<details class="ja-fill-directions"><summary>Individual fill lights</summary>'+
    fillDirections.map(([direction,label])=>lightSlider(`fill_${direction}_brightness`,label,2,null)).join('')+'</details>'+
    '<div class="ja-hint">0 = off. All fill lights sets all six to the same value; individual sliders change only their direction. Restore defaults restores the preset for each light.</div><button type="button" data-command="reset_lighting">Restore default lighting</button>';
  // Capture settings and retained images stay together below the RT / PT previews.
  scene.after(manual,lighting);
  scene.querySelector('.ja-section-caption').textContent='Scene & mission';
  const controller=document.createElement('div');controller.className='ja-section ja-controller-section';
  controller.innerHTML='<div class="ja-section-caption">Controller</div>';
  controller.append($('#ja-policy-buttons'),$('#ja-policy-note'),$('#ja-checkpoint-wrap'));
  $('.ja-sidebar-title').after(controller);
  const steps=$('#ja-steps').closest('section');scene.append(...steps.children);steps.remove();
  const close=document.createElement('section');close.className='ja-section ja-close-session';
  close.innerHTML='<button id="ja-close-session" type="button" disabled>Close session & release GPU</button><div class="ja-hint">Closes Isaac. Saved results stay available.</div>';
  sidebar.append(close);

  let move=[0,0,0],turn=[0,0,0],interval=null,inFlight=null,dirty=false;
  let state={},running=false,notice='',noticeError=false,pendingMode=null,lastAck=null,intentStamp=null;
  const moving=()=>move.some(Boolean)||turn.some(Boolean);
  const feedback=(text,error=false)=>{notice=text;noticeError=error;paint();};
  function startHeartbeat(){if(moving()&&!interval)interval=setInterval(()=>flush(),150);}
  function flush(){
    // A release queues the final zero vector behind an in-flight request, then mode commands may follow.
    if(inFlight){dirty=true;return inFlight;}
    inFlight=(async()=>{
      try{do{dirty=false;await send('manual_input',{move:[...move],turn:[...turn],duration_s:2});}while(dirty);}
      catch(error){release(false);dirty=false;feedback(error.message||'Movement request failed. Click again to retry.',true);}
      finally{inFlight=null;}
    })();
    return inFlight;
  }
  function releaseTurn(){if(turn.some(Boolean)){turn=[0,0,0];flush();}
    if(!moving()){clearInterval(interval);interval=null;}}
  function release(sendZero=true){const wasMoving=moving();move=[0,0,0];turn=[0,0,0];
    clearInterval(interval);interval=null;return wasMoving&&sendZero?flush():inFlight;}
  async function command(name,parameters={}){
    if(['manual','automatic'].includes(name))pendingMode={name,at:Date.now(),ack:state.last_command?.id};
    feedback(`Requested ${name==='automatic'?'automatic recovery':name.replaceAll('_',' ')} · awaiting worker`);
    try{if(!['manual_speed','lighting','reset_lighting'].includes(name))await release();await send(name,parameters);}
    catch(error){pendingMode=null;feedback(error.message||'Command failed. Try again.',true);}
  }
  for(const node of [manual,lighting]){
    node.addEventListener('click',event=>{
      const direction=event.target.closest('[data-vector]');
      if(direction&&!direction.disabled&&direction.dataset.kind==='move'){
        move=direction.dataset.vector.split(',').map(Number);intentStamp=state.published_at;
        feedback(`Requested ${direction.textContent} · awaiting worker`);flush();startHeartbeat();return;
      }
      const button=event.target.closest('[data-command]');
      if(button&&!button.disabled)command(button.dataset.command);
    });
    node.addEventListener('change',event=>{const name=event.target.dataset.liveControl;if(name){
      command(name.endsWith('brightness')?'lighting':'manual_speed',{[name]:Number(event.target.value)});}});
  }
  manual.addEventListener('pointerdown',event=>{
    const button=event.target.closest('[data-vector]');
    if(!button||button.disabled||button.dataset.kind!=='turn')return;
    event.preventDefault();turn=button.dataset.vector.split(',').map(Number);intentStamp=state.published_at;
    feedback(`Requested ${button.textContent} · awaiting worker`);
    button.setPointerCapture(event.pointerId);flush();startHeartbeat();
  });
  for(const event of ['pointerup','pointercancel','lostpointercapture'])manual.addEventListener(event,releaseTurn);
  manual.addEventListener('toggle',()=>{if(!manual.open)release();});
  window.addEventListener('blur',release);window.addEventListener('pagehide',release);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)release();});
  function paint(){
    const view=operatorPresentation(state,running);
    $('#ja-manual-state').textContent=view.text+(notice?' · '+notice:'');
    $('#ja-manual-state').classList.toggle('ja-control-error',noticeError||state.safety_failed||state.recovery_state==='failed');
    manual.querySelectorAll('button,input').forEach(n=>n.disabled=!view.active||!!pendingMode);
    manual.querySelector('[data-command="manual"]').disabled=!view.takeover||!!pendingMode;
    manual.querySelector('[data-command="automatic"]').disabled=!view.active||!!pendingMode;
    manual.querySelectorAll('[data-vector]').forEach(button=>{
      const values=state[button.dataset.kind==='move'?'commanded_move':'commanded_turn'];
      const pressed=view.active&&state.input_state!=='expired'&&Array.isArray(values)&&
        button.dataset.vector.split(',').every((value,index)=>Number(value)===values[index]);
      button.setAttribute('aria-pressed',String(pressed));
    });
  }
  return {update(child){
    state={...child?.status?.latest,...child?.status?.operator};running=child?.status?.state==='running'&&state.enabled;
    const view=operatorPresentation(state,running),ack=state.last_command;
    if(!view.active)release(false);
    if(ack?.id&&ack.id!==lastAck){lastAck=ack.id;
      if(ack.accepted===false){release(false);notice=ack.reason||'Command rejected';noticeError=true;}
      else if(!pendingMode){notice='';noticeError=false;}
    }
    if(pendingMode){
      const confirmed=pendingMode.name==='manual'?state.active:view.recovering||!state.active;
      if(confirmed||ack?.command===pendingMode.name&&ack.id!==pendingMode.ack){pendingMode=null;if(ack?.accepted!==false){notice='';noticeError=false;}}
      else if(Date.now()-pendingMode.at>5000){pendingMode=null;notice='Worker has not confirmed the mode request. Check status and retry.';noticeError=true;}
    }else if(!noticeError&&moving()&&state.input_state!=='expired'&&
      JSON.stringify(state.commanded_move)===JSON.stringify(move)&&JSON.stringify(state.commanded_turn)===JSON.stringify(turn))notice='';
    if(view.active&&state.input_state==='expired'&&state.published_at!==intentStamp){
      release(false);notice='Input expired · movement stopped. Click a direction to continue.';noticeError=true;
    }
    paint();
    for(const input of manual.querySelectorAll('input')){const key=input.dataset.liveControl;
      input.max=state[key==='speed_mps'?'max_speed_mps':'max_turn_degps']||input.max;
      if(document.activeElement!==input)input.value=state[key]??input.value;}
    lighting.querySelectorAll('input').forEach(n=>{
      const key=n.dataset.liveControl,info=state.lighting?.[key.split('_')[0]];
      const direction=key.startsWith('fill_')&&key!=='fill_brightness'?key.slice(5,-11):null;
      const value=direction?info?.individual?.[direction]:info?.brightness;
      n.disabled=!running||!info?.available||direction!==null&&!Number.isFinite(value);
      const displayed=value??(direction?info?.individual_defaults?.[direction]:info?.default);
      if(document.activeElement!==n)n.value=displayed??0;
      const mixed=key==='fill_brightness'&&info?.mixed;
      n.closest('label').firstChild.textContent=`${n.dataset.lightLabel} · ${mixed?'mixed':Number.isFinite(displayed)?Number(displayed).toFixed(2)+'×':'—'}`;
      n.title=mixed?'Directions differ; this slider sets all six.':'Brightness × reference; 0 = off';
    });
    lighting.querySelector('button').disabled=!running;
  },release};
}
