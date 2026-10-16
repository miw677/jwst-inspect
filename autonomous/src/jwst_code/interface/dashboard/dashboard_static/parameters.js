// Use the server's scene bounds; cruise ceilings always round down to a reachable command step.
export function controlSliderState(item, value, speedLimit=null) {
  const step=item.step,min=item.minimum;
  const ceiling=item.group==='speeds'&&speedLimit!==null?Math.min(item.maximum,speedLimit):item.maximum;
  const max=Number((Math.floor((ceiling+1e-10)/step)*step).toPrecision(12));
  const snapped=Number((Math.round(value/step+1e-9)*step).toPrecision(12));
  return {min,max,step,value:Math.max(min,Math.min(max,snapped))};
}

// Preview of the core braking formulas, using the active scene's server-supplied physical profile.
export function motionParameters(thrust, speed, angularSpeedRadps=10*Math.PI/180, profile=null, torqueNm=null) {
  const mass=profile?.mass_kg??12, inertia=profile?.inertia_kgm2??.8;
  const torque=torqueNm??profile?.torque_default_nm??.05;
  return {
    torque_nm:torque,
    braking_angle_rad:inertia*angularSpeedRadps**2/(2*torque*(profile?.braking_reserve??1))+angularSpeedRadps*(profile?.delay_s??0)+2*Math.PI/180,
    braking_distance_m:mass*speed**2/(2*thrust*(profile?.braking_reserve??1))+speed*(profile?.delay_s??0)+.1
  };
}

// Four rows, two independently signed outcomes per request. Shared by bindings and slider construction.
export const maneuverRewardFields = ['hover','hover_inspect','abort','abort_inspect'].flatMap(name=>
  ['failure','success'].map(outcome=>({
    id:`ja-reward-${name.replaceAll('_','-')}-${outcome}`,path:`reward.${name}_${outcome}`,
    name:outcome==='failure'?'Failure':'Success',min:outcome==='failure'?-50:0,
    max:outcome==='failure'?0:50,step:1,base:outcome==='failure'?-10:10,digits:0,unit:'',help:false
  }))
);

export function setupParameters(root, policyFields=[]) {
const $=s=>root.querySelector(s), $$=s=>[...root.querySelectorAll(s)];
  const parameterSpecs = [
    {id:'ja-coverage-angle', name:'Total NBV coverage angle', native:'Coverage half-angle β', min:20, max:60, step:1, base:40, digits:0, unit:'°',
      description:'The half-angle on each side of a viewing direction used to estimate covered direction patches.',
      formula:'N_visible ≈ 256 × (1 − cos β) / 2',
      detail:'β is the angle per side: 40° means an 80° full span. This is a spherical direction-coverage estimate, not the optical camera field of view. Visible patches can include patches already covered.',
      example:v=>`Approx. visible patches per view: ${Math.round(256*(1-Math.cos(v*Math.PI/180))/2)} / 256.`},
    {id:'ja-nbv-travel', name:'Travel penalty', native:'NBV travel weight λ', min:0, max:.10, step:.005, base:.05, digits:3, unit:'',
      description:'NBV selects the highest score: new coverage benefit minus travel cost. Higher values favor shorter travel.',
      formula:'NBV score = normalized new coverage − λ × travel cost',
      detail:'Total NBV divides new directional patches by 256 and uses θ / 180° for travel. Segment Total NBV normalizes new surface samples within each eligible region and uses 1 − cos θ. θ is the travel angle around the target. This planning score is separate from the per-step reward.',
      example:v=>`For 90° of travel, the deduction is ${(v*.5).toFixed(4)} in Total NBV or ${v.toFixed(4)} in Segment Total NBV.`},
    {id:'ja-nbv-tolerance', name:'Total NBV waypoint tolerance', native:'NBV arrival tolerance', min:2, max:8, step:.5, base:5, digits:1, unit:'°',
      description:'Replan when the spacecraft is within this angular distance of the current waypoint. Larger values allow earlier replanning.'},
    {id:'ja-reward-coverage', name:'+ Coverage reward', native:'New coverage weight w꜀', min:0, max:20, step:.5, base:10, digits:1, unit:'',
      description:'Adds points when a step covers a previously unseen direction patch. A larger weight gives new coverage more influence on the total score.',
      formula:'r_coverage = +w꜀ × ΔC',
      detail:'ΔC is the number of newly covered direction patches, not percentage points. Coverage is a directional proxy. This scoring weight does not directly change Scripted actions.',
      example:v=>`For 2 newly covered patches, the coverage reward is +${(v*2).toFixed(1)}.`},
    {id:'ja-reward-standoff', name:'− Distance penalty', native:'Standoff error weight wₛ', min:0, max:2, step:.05, base:.50, digits:2, unit:'',
      description:'Deducts more points when the spacecraft is farther from the desired standoff distance. It scores distance keeping; it does not perform the correction.',
      formula:'r_distance = −wₛ × |range − desired range|',
      detail:'Range error is measured in meters. Applies to normal flight, not manual maneuver steps. Section 05 controls the actual correction; this weight changes only the score.',
      example:v=>`At 0.5 m of range error, this step receives a distance penalty of −${(v*.5).toFixed(3)}.`},
    {id:'ja-reward-effort', name:'− Thrust effort penalty', native:'Translation effort weight wₑ', min:0, max:.20, step:.01, base:.05, digits:2, unit:'',
      description:'Deducts more points for greater translational thrust effort. The measure uses accumulated thrust magnitude, not actual fuel mass.',
      formula:'J = (|Fₓ| + |Fᵧ| + |F𝓏|) × Δt\nr_effort = −wₑ × J',
      detail:'J is measured in N·s. Effort penalties apply to normal flight; manual maneuvers still record all effort without this deduction. Attitude torque is measured separately.',
      example:v=>`For 0.1 N·s of translation effort, the step penalty is −${(v*.1).toFixed(3)}.`},
    {id:'ja-reward-attitude-effort', name:'− Attitude effort penalty', native:'Attitude effort weight wτ', min:0, max:2, step:.05, base:.50, digits:2, unit:'',
      description:'Deducts points for torque used to turn or brake the spacecraft. This measures control effort, not actual fuel mass.',
      formula:'Jτ = (|τₓ| + |τᵧ| + |τ𝓏|) × Δt\nr_attitude = −wτ × Jτ',
      detail:'Jτ is measured in N·m·s. Applies to normal flight; maneuver effort is still recorded. Default 0.50 is an initial scoring scale, not a fuel conversion or trained optimum. Set 0 to disable; Scripted actions do not change.',
      example:v=>`For 0.01 N·m·s of attitude effort, the step penalty is −${(v*.01).toFixed(4)}.`},
    {id:'ja-reward-safety', name:'− Safety penalty', native:'Safety violation weight wₖ', min:0, max:100, step:1, base:50, digits:0, unit:'',
      description:'Deducts points for a keep-out, outer-range, approach-corridor or angular-speed violation in any phase. Lowering the penalty does not disable safety rules.',
      formula:'r_safety = −wₖ × 1(any safety violation)',
      detail:'1(condition) is 1 when the condition is true, otherwise 0. One or several of these violations in the same step incur this penalty once. Termination is evaluated separately.',
      example:v=>`A step with a safety violation loses ${v.toFixed(0)} points; otherwise this term is zero.`},
    {id:'ja-reward-speed', name:'− Overspeed penalty', native:'Translational overspeed weight wᵥ', min:0, max:2, step:.05, base:.50, digits:2, unit:'',
      description:'Deducts points when actual translational speed exceeds the common limit. It is a scoring term, not braking strength or a speed governor.',
      formula:'r_speed = −wᵥ × 1(‖v‖ > speed limit)',
      detail:'The penalty is based on whether the step exceeds the limit, not by how much. This expression does not include angular overspeed.',
      example:v=>`A step above the translational speed limit loses ${v.toFixed(2)} points; otherwise this term is zero.`}
  ];
  parameterSpecs.push(...maneuverRewardFields);
  for (const field of policyFields) {
    const spec={...field};
    if (field.example) {
      // Explicit numeric examples only: no executable expressions or HTML arrive from the API.
      spec.example=value=>field.example.template.replace(/\{(\d+)\}/g, (_,index)=>{
        const term=field.example.terms[Number(index)];
        let result=term.input?Number($('#'+term.input).value):value;
        result*=term.factor??1;
        if(term.divide_by)result/=Number($('#'+term.divide_by).value);
        return result.toFixed(term.digits??2);
      });
    }
    parameterSpecs.push(spec);
  }
  function htmlNode(tag,className,text) {
    const node=document.createElement(tag);
    if (className) node.className=className;
    if (text!==undefined) node.textContent=text;
    return node;
  }
  function closeParameterHelp() {
    $$('.ja-help-toggle').forEach(button=>button.setAttribute('aria-expanded','false'));
    $$('.ja-help-panel').forEach(panel=>panel.hidden=true);
  }
  function installParameterControls() {
    parameterSpecs.forEach(spec=>{
      const input=$('#'+spec.id), oldLabel=input.parentElement;
      const field=htmlNode('div','ja-parameter');
      const heading=htmlNode('div','ja-parameter-heading'), name=htmlNode('div','ja-parameter-name');
      const label=htmlNode('label','',spec.name); label.htmlFor=spec.id;
      const help=htmlNode('button','ja-help-toggle'); help.type='button';
      help.setAttribute('aria-label','View '+spec.name.replace(/^[＋−] /,'')+' formula and explanation');
      help.setAttribute('aria-expanded','false'); help.setAttribute('aria-controls',spec.id+'-help');
      help.textContent='?';
      name.append(label);
      if(spec.help!==false)name.append(help);
      const output=htmlNode('output'); output.id=spec.id+'-output'; output.setAttribute('for',spec.id);
      heading.append(name,output);
      oldLabel.replaceWith(field);
      input.type='range'; input.min=spec.min; input.max=spec.max; input.step=spec.step;
      input.value=spec.base; input.setAttribute('value',String(spec.base)); input.dataset.parameterSlider='true';
      const meta=htmlNode('div','ja-slider-meta');
      meta.append(htmlNode('span','',Number(spec.min).toFixed(spec.digits)),htmlNode('span','ja-slider-default','Default '+spec.base.toFixed(spec.digits)),htmlNode('span','',Number(spec.max).toFixed(spec.digits)));
      field.append(heading,input,meta);
      if(spec.help===false)return;
      const panel=htmlNode('div','ja-help-panel'); panel.id=spec.id+'-help'; panel.hidden=true;
      panel.setAttribute('role','region'); panel.setAttribute('aria-label',spec.name+' parameter details');
      panel.append(htmlNode('div','ja-help-title',spec.name),htmlNode('div','ja-help-native',spec.native),htmlNode('p','',spec.description));
      if(spec.formula)panel.appendChild(htmlNode('code','',spec.formula));
      if(spec.detail)panel.appendChild(htmlNode('p','',spec.detail));
      if(spec.example){const example=htmlNode('p','ja-help-example'); example.dataset.exampleFor=spec.id; panel.appendChild(example);}
      field.append(panel);
    });
    // Shared behavior for slider help and the read-only braking summaries.
    $$('.ja-help-toggle').forEach(help=>help.addEventListener('click',()=>{
      const open=help.getAttribute('aria-expanded')!=='true'; closeParameterHelp();
      help.setAttribute('aria-expanded',String(open));
      $('#'+help.getAttribute('aria-controls')).hidden=!open;
    }));
    root.addEventListener('keydown',e=>{if(e.key==='Escape') closeParameterHelp();});
    if (globalThis.lucide) lucide.createIcons({attrs:{width:16,height:16}});
  }


installParameterControls(); return parameterSpecs;
}


// Build policy buttons and fields once from the server's registered forms.
export function setupPolicyControls(root, policies) {
  const buttons=root.querySelector('#ja-policy-buttons');
  const container=root.querySelector('#ja-policy-controls');
  buttons.replaceChildren();container.replaceChildren();
  const fields=[];
  for(const policy of policies) {
    const button=document.createElement('button');
    button.type='button';button.dataset.policy=policy.name;button.textContent=policy.label;
    button.disabled=!policy.available;button.title=policy.unavailable_reason||'';
    buttons.append(button);
    for(const section of policy.sections||[]) {
      const panel=document.createElement('section');
      panel.className='ja-section';panel.id=section.id;panel.dataset.policyPanel=policy.name;
      const title=document.createElement('div');title.className='ja-section-caption';title.textContent=section.title;
      panel.append(title);
      for(const field of section.fields) {
        const label=document.createElement('label');label.className='ja-inline-number';label.textContent=field.name;
        const input=document.createElement('input');input.type='number';input.id=field.id;
        label.append(input);panel.append(label);fields.push(field);
      }
      container.append(panel);
    }
  }
  return fields;
}

// Apply only policy presentation; the caller owns common run locking and backend controls.
export function refreshPolicyControls(root, policies, selected, locked) {
  const policy=policies.find(item=>item.name===selected);
  root.querySelectorAll('[data-policy-panel]').forEach(panel=>panel.hidden=panel.dataset.policyPanel!==selected);
  root.querySelectorAll('[data-policy]').forEach(button=>{
    const item=policies.find(value=>value.name===button.dataset.policy);
    button.setAttribute('aria-pressed',button.dataset.policy===selected);
    button.disabled=locked||!item?.available;
  });
  for(const id of policy?.disabled_controls||[])root.querySelector('#'+id).disabled=true;
  root.querySelector('#ja-checkpoint-wrap').hidden=!policy?.checkpoint;
  root.querySelector('#ja-learned-controls').hidden=!policy?.model_note;
  root.querySelector('#ja-model-placeholder').textContent=policy?.model_note||'';
  root.querySelector('#ja-policy-note').textContent=policy?.policy_note||policy?.unavailable_reason||'Unknown policy';
}
