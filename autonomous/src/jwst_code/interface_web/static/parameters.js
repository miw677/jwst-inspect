// Keep in agreement with schemas.motion_parameters (12 kg, 0.8 kg·m²; fixed 0.10 m / 2° allowances).
export function motionParameters(thrust, speed, angularSpeedRadps=10*Math.PI/180) {
  const torque=Number((thrust*.1).toFixed(10));
  return {
    torque_nm:torque,
    braking_angle_rad:.8*angularSpeedRadps**2/(2*torque)+2*Math.PI/180,
    braking_distance_m:12*speed**2/(2*thrust)+.1
  };
}

export function setupParameters(root) {
const $=s=>root.querySelector(s), $$=s=>[...root.querySelectorAll(s)];
  const parameterSpecs = [
    {id:'ja-coverage-angle', name:'Coverage angle', native:'Coverage half-angle β', min:20, max:60, step:5, base:40, digits:0, unit:'°',
      description:'The half-angle on each side of a viewing direction used to estimate covered direction patches.',
      formula:'N_visible ≈ 256 × (1 − cos β) / 2',
      detail:'β is the angle per side: 40° means an 80° full span. This is a spherical direction-coverage estimate, not the optical camera field of view. Visible patches can include patches already covered.',
      example:v=>`Approx. visible patches per view: ${Math.round(256*(1-Math.cos(v*Math.PI/180))/2)} / 256.`},
    {id:'ja-nbv-travel', name:'Travel penalty', native:'NBV travel weight λ', min:0, max:.10, step:.005, base:.05, digits:3, unit:'',
      description:'NBV selects the highest score: new coverage benefit minus travel cost. Higher values favor shorter travel.',
      formula:'NBV score = G / 256 − λ × θ / 180°',
      detail:'G is the predicted number of newly covered patches. θ is the angle in degrees around the target from the current position to a candidate viewpoint. This planning score is separate from the per-step reward.',
      example:v=>`For 90° of travel, the NBV score deduction is ${(v*.5).toFixed(4)}.`},
    {id:'ja-nbv-tolerance', name:'Waypoint tolerance', native:'NBV arrival tolerance', min:2, max:8, step:.5, base:5, digits:1, unit:'°',
      description:'Replan when the spacecraft is within this angular distance of the current waypoint. Larger values allow earlier replanning.'},
    {id:'ja-gain-radial', name:'Distance recovery', native:'Radial position gain kᵣ', min:.10, max:.70, step:.01, base:.35, digits:2, unit:'/s',
      description:'Turns distance error into a return-speed request. Larger values ask for a faster return to the desired standoff distance.',
      formula:'Return speed = kᵣ × distance error',
      detail:'Too far out: move inward. Too close: move outward. During inspection, radial correction and tangential motion share the total Speed limit. Approach uses the braking distance in Section 04.',
      example:v=>`At 1 m too far out: request ${v.toFixed(3)} m/s inward before the combined Speed limit.`},
    {id:'ja-gain-velocity', name:'Speed response', native:'Velocity gain kᵥ', min:.30, max:1.50, step:.05, base:.80, digits:2, unit:'/s',
      description:'Sets how strongly the spacecraft accelerates or brakes toward its requested velocity. Larger values correct speed differences more strongly.',
      formula:'Acceleration request = kᵥ × (target velocity − current velocity)',
      detail:'Below the target speed: accelerate. Above it: brake. Available thrust limits the acceleration that can actually be delivered.',
      example:v=>`Target 0.5 m/s, current 0.2 m/s: requested acceleration is ${(v*.3).toFixed(3)} m/s² before thrust clipping.`},
    {id:'ja-gain-attitude', name:'Camera alignment', native:'Attitude gain kₚ', min:.30, max:1.50, step:.05, base:.80, digits:2, unit:'/s²',
      description:'Sets how strongly the spacecraft turns its camera toward the target. Larger values request a stronger turn for the same pointing error.',
      formula:'Turn-rate request ≈ (kₚ / k𝒹) × pointing error',
      detail:'This small-angle request is limited by Angular speed limit and tapered near the target using Braking angle. Without those limits, the original alignment and damping equation is unchanged.',
      example:v=>`At about 10° of pointing error and current Turn braking ${Number($('#ja-gain-angular').value).toFixed(2)} /s: request about ${(v*10/Number($('#ja-gain-angular').value)).toFixed(1)} °/s before speed and braking limits.`},
    {id:'ja-gain-angular', name:'Turn braking', native:'Angular velocity damping gain k𝒹', min:.60, max:2.40, step:.05, base:1.20, digits:2, unit:'/s',
      description:'Applies active braking against rotation to reduce overshoot. Larger values resist the current rotation more strongly.',
      formula:'Turning acceleration = k𝒹 × (target rate − current rate)',
      detail:'The target rate comes from Camera alignment, Angular speed limit and Braking angle. Above the requested rate, the controller commands reverse torque. Stronger damping also lowers the raw alignment-rate request at fixed kₚ.',
      example:v=>`With a target rate of 0°/s and current rate of 5°/s: request −${(v*5).toFixed(1)} °/s² before torque clipping.`},
    {id:'ja-command-approach', name:'Approach speed', min:.50, max:1, step:.05, base:.60, digits:2, unit:'m/s', help:false},
    {id:'ja-command-orbit', name:'Inspection speed', min:.50, max:1, step:.05, base:.50, digits:2, unit:'m/s', help:false},
    {id:'ja-command-abort', name:'Abort speed', min:.50, max:1, step:.05, base:.80, digits:2, unit:'m/s', help:false},
    {id:'ja-reward-coverage', name:'+ Coverage reward', native:'New coverage weight w꜀', min:0, max:20, step:.5, base:10, digits:1, unit:'',
      description:'Adds points when a step covers a previously unseen direction patch. A larger weight gives new coverage more influence on the total score.',
      formula:'r_coverage = +w꜀ × ΔC',
      detail:'ΔC is the number of newly covered direction patches, not percentage points. Coverage is a directional proxy. This scoring weight does not directly change Scripted actions.',
      example:v=>`For 2 newly covered patches, the coverage reward is +${(v*2).toFixed(1)}.`},
    {id:'ja-reward-standoff', name:'− Distance penalty', native:'Standoff error weight wₛ', min:0, max:2, step:.05, base:.50, digits:2, unit:'',
      description:'Deducts more points when the spacecraft is farther from the desired standoff distance. It scores distance keeping; it does not perform the correction.',
      formula:'r_distance = −wₛ × |range − desired range|',
      detail:'Range error is measured in meters. Section 05 controls the actual correction; this weight changes only the score.',
      example:v=>`At 0.5 m of range error, this step receives a distance penalty of −${(v*.5).toFixed(3)}.`},
    {id:'ja-reward-effort', name:'− Thrust effort penalty', native:'Translation effort weight wₑ', min:0, max:.20, step:.01, base:.05, digits:2, unit:'',
      description:'Deducts more points for greater translational thrust effort. The measure uses accumulated thrust magnitude, not actual fuel mass.',
      formula:'J = (|Fₓ| + |Fᵧ| + |F𝓏|) × Δt\nr_effort = −wₑ × J',
      detail:'J is measured in N·s and includes translational thrust only. Attitude torque is scored separately by Attitude effort penalty. The weight sets the scoring trade-off between coverage and thrust effort.',
      example:v=>`For 0.1 N·s of translation effort, the step penalty is −${(v*.1).toFixed(3)}.`},
    {id:'ja-reward-attitude-effort', name:'− Attitude effort penalty', native:'Attitude effort weight wτ', min:0, max:2, step:.05, base:.50, digits:2, unit:'',
      description:'Deducts points for torque used to turn or brake the spacecraft. This measures control effort, not actual fuel mass.',
      formula:'Jτ = (|τₓ| + |τᵧ| + |τ𝓏|) × Δt\nr_attitude = −wτ × Jτ',
      detail:'Jτ is measured in N·m·s. Default 0.50 matches relative actuator use with thrust weight 0.05 at the default 0.05 N·m / 0.5 N limits. This is an initial scoring scale, not a fuel conversion or trained optimum. Set 0 to disable; Scripted actions do not change.',
      example:v=>`For 0.01 N·m·s of attitude effort, the step penalty is −${(v*.01).toFixed(4)}.`},
    {id:'ja-reward-safety', name:'− Safety penalty', native:'Safety violation weight wₖ', min:0, max:100, step:1, base:50, digits:0, unit:'',
      description:'Deducts points for a keep-out, outer-range or approach-corridor violation. Lowering the penalty does not disable safety rules.',
      formula:'r_safety = −wₖ × 1(any safety violation)',
      detail:'1(condition) is 1 when the condition is true, otherwise 0. One or several of these violations in the same step incur this penalty once. Termination is evaluated separately.',
      example:v=>`A step with a safety violation loses ${v.toFixed(0)} points; otherwise this term is zero.`},
    {id:'ja-reward-speed', name:'− Overspeed penalty', native:'Translational overspeed weight wᵥ', min:0, max:2, step:.05, base:.50, digits:2, unit:'',
      description:'Deducts points when actual translational speed exceeds the common limit. It is a scoring term, not braking strength or a speed governor.',
      formula:'r_speed = −wᵥ × 1(‖v‖ > speed limit)',
      detail:'The penalty is based on whether the step exceeds the limit, not by how much. This expression does not include angular overspeed.',
      example:v=>`A step above the translational speed limit loses ${v.toFixed(2)} points; otherwise this term is zero.`}
  ];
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
