// BC workflow presentation and requests. Physical rules, qualification and training remain in Python.
import {TelemetryChart} from './charts.js';

const stages=['optimize','collect','train','validate'];
const titles=['Optimize parameters','Collect demonstrations','Train model','Validate flight'];
const descriptions=['Search and qualify a Scripted teacher','Collect varied flights with a fixed teacher',
  'Tune BC models automatically','Select by flight, then test on unseen seeds'];
const labels={nominal:'Inspection',hover:'Hover / Continue',abort_return:'Abort / Return',combined:'Combined'};
const terminal=new Set(['completed','failed','cancelled','interrupted','rejected']);
const palette=['#91cd21','#65a9ff'];
const settingsKey='jwst-bc-workbench-v11';
const historyKey='jwst-bc-stage-history-v1';
const taskKey=task=>task?.history_id||task?.id||'';
const element=(tag,cls,text)=>{const n=document.createElement(tag);n.className=cls||'';if(text!==undefined)n.textContent=text;return n;};
const number=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
// Store angular limits in rad/s; show the same deg/s units as the shared flight controls.
const parameterScale=name=>name==='angular_velocity_limit_radps'?180/Math.PI:1;
const roundedParameters=new Set(['max_thrust_n','max_torque_nm','velocity_limit_mps','angular_velocity_limit_radps']);
const parameterText=(name,value)=>Number.isFinite(value)?
  (roundedParameters.has(name)?value.toFixed(2):String(Number(value.toPrecision(7)))):'—';

// One presentation model for the stage cards and button-side monitors; all counts come from receipts.
export function stageMonitor(task,stage) {
  const current=task?.stage||task?.gpu_preparation?.stage||task?.stages?.[0];
  const done=task?.completed_stages?.includes(stage);
  const state=done?'completed':current===stage?task.state:
    task?.stages?.includes(stage)&&!terminal.has(task.state)?'waiting':'not_started';
  const names={not_started:'Not started',waiting:'Waiting for earlier steps',submitting:'Submitting…',
    queued:'Queued',starting:'Starting worker',preparing:'Preparing GPU resources',measuring:'Measuring GPU resources',running:'Running',
    cancelling:'Cancelling…',cancelled:'Cancelled',completed:'Completed',failed:'Failed',rejected:'Rejected',
    interrupted:'Interrupted',submission_unknown:'Submission needs checking'};
  const view={state,title:names[state]||state,lines:[],details:[],elapsed:null,error:null};
  if(current!==stage)return view;
  view.elapsed=task.elapsed_seconds??Math.max(0,Date.now()/1000-task.created_at);
  view.error=task.error||null;
  if(['submitting','queued','starting','preparing','measuring','cancelling','submission_unknown'].includes(state)) {
    view.lines=[{submitting:'Sending the job request.',queued:'Waiting for the allocated worker to start.',
      starting:'Loading this step in the allocated worker.',preparing:'Preparing resources for this step.',measuring:'Measuring the workload before this step starts.',
      cancelling:'Waiting for the server to confirm. Saved results are retained.',
      submission_unknown:'Check the job log before submitting again.'}[state]];
    return view;
  }
  const options=task.settings||{},flight=task.flight_activity;
  if(stage==='optimize') {
    const trials=task.optimize_progress?.trials||[];
    view.lines.push(`Parameter sets completed: ${trials.filter(t=>t.result).length} / ${options.trials??'—'}`);
    if(flight?.label)view.lines.push(flight.label.startsWith('Parameter set ')?`${flight.label} / ${options.trials??'—'}`:flight.label);
  } else if(stage==='collect') {
    const saved=(task.collect_progress?.episodes||[]).filter(e=>e.qualified&&e.completed).length;
    view.lines.push(`Demonstrations saved: ${saved} / ${options.episodes??'—'}`);
    if(task.collection_progress?.state==='calibrating')view.lines.push('Measuring maneuver duration');
    else if(task.collection_progress?.round>1)view.lines.push('Collecting replacements for excluded demonstrations');
  } else if(stage==='train') {
    const search=task.automl_progress,finished=(search?.trials||[]).filter(t=>['completed','pruned','failed'].includes(t.state));
    view.lines.push(`Training trials completed: ${finished.length} / ${options.training_trials??'—'}`);
    const active=search?.running_trials||[];
    const trainingLine=t=>`Trial ${t.index+1} · ${t.progress?`Epoch ${t.progress.epoch} / ${t.progress.epochs}`:'Starting'}`;
    if(active.length>1){view.lines.push(`${terminal.has(state)?'Last recorded trials':'Active trials'}: ${active.length}`);view.details=active.map(trainingLine);}
    else {
      const progress=active[0]?.progress||search?.current||task.train_progress;
      if(active.length)view.lines.push(trainingLine(active[0]));
      else if(progress)view.lines.push(`Epoch ${progress.epoch} / ${progress.epochs}`);
      if(Number.isFinite(progress?.best_validation_mse))view.lines.push(`Best validation loss: ${number(progress.best_validation_mse,6)}`);
    }
  } else if(stage==='validate') {
    if(flight?.label)view.lines.push(flight.label);
    else view.lines.push('Preparing paired flight assessment');
  }
  if(flight) {
    if(stage!=='collect')view.lines.push(`${stage==='validate'?'Paired cases':'Scenarios'} completed: ${flight.completed} / ${flight.total}`);
    const active=flight.cases.filter(c=>!['completed','waiting','failed','stopped','cancelled'].includes(c.state));
    const caseLine=c=>{
      const clock=c.budget?`Base steps ${c.budget.base_steps_used.toLocaleString('en-US')} / ${c.budget.base_steps.toLocaleString('en-US')} · Maneuver steps +${c.budget.maneuver_steps.toLocaleString('en-US')}`:
        c.step!=null?`Step ${c.step.toLocaleString('en-US')} / ${c.steps?.toLocaleString('en-US')||'—'}`:'Starting flight';
      return `${c.policy?(c.policy==='bc'?'BC':'Teacher')+' · ':''}${labels[c.scenario]||c.scenario} · ${clock}`;
    };
    if(active.length>1){view.lines.push(`${terminal.has(state)?'Last recorded flights':'Active flights'}: ${active.length}`);view.details=active.map(caseLine);}
    else if(active.length)view.lines.push(caseLine(active[0]));
  }
  if(view.error)view.lines.push('Saved results are retained. Open the log for details.');
  return view;
}

export class BCWorkbench {
  constructor(root,{request,onFlight,isFlightActive}) {
    this.root=root;this.request=request;this.onFlight=onFlight;this.isFlightActive=isFlightActive;
    this.stage='optimize';this.enabled=false;this.busy=false;this.polling=false;this.pendingTask=null;
    this.cancelRequested=new Set();
    this.data={tasks:[],artifacts:[],can_launch:false};this.selections={};this.settings={};this.charts={};
    try{this.selections=JSON.parse(localStorage.getItem(historyKey)||'{}');}catch{}
    this.node=element('section','bc-workbench');this.node.id='bc-workbench';this.node.hidden=true;
    root.querySelector('.ja-content').prepend(this.node);
    this.mission=root.querySelector('#ja-mission');this.missionAnchor=document.createComment('Shared flight workspace');
    this.mission.before(this.missionAnchor);
    this.navigation=[...root.querySelectorAll('.ja-nav-items button')];
    this.navigationLabels=this.navigation.map(n=>n.textContent);
    this.navigation.forEach((button,i)=>button.addEventListener('click',()=>{
      if(this.enabled){this.selectStage(stages[i]);this.node.scrollIntoView({behavior:'smooth'});}
    }));
    this.build();
    this.lock();
    this.node.addEventListener('click',e=>this.click(e));
    this.node.addEventListener('input',e=>this.input(e));
    this.node.addEventListener('change',e=>this.change(e));
    this.timer=setInterval(()=>{if(this.enabled)this.refresh();},4000);
  }

  build() {
    // Static English markup only; all server-provided strings are assigned with textContent.
    this.node.innerHTML=`
      <header class="bc-heading"><div><div class="bc-eyebrow">BEHAVIOR CLONING / AUTOML WORKBENCH</div>
        <h2>Let experiments find the settings.</h2>
        <p>Four independent steps. Reuse any saved result, or run the remaining pipeline.</p></div>
        <span class="bc-badge">AUTOML · GROUND TRUTH</span></header>
      <div class="bc-toolbar"><div class="bc-pipeline"><label>Start at <select id="bc-start-at" aria-label="Pipeline starting step"></select></label>
          <button class="bc-primary" data-action="all">Run remaining steps →</button>
          <button class="bc-secondary bc-cancel" data-action="cancel" disabled>Cancel job</button></div>
          <div id="bc-active-status" role="status" aria-live="polite"></div></div>
      <div class="bc-feedback" id="bc-message" role="status" aria-live="polite">Loading learning settings…</div>
      <nav class="bc-steps" aria-label="Learning workflow steps"></nav>
      <div class="bc-context"><span id="bc-inheritance">Each step saves a reusable result.</span>
        <button class="bc-link" data-action="reset">Reset settings</button></div>
      <div class="bc-panels"></div>
      <pre id="bc-worker-log" class="bc-worker-log" hidden></pre>
      <details class="bc-artifacts"><summary>Artifact locations & reuse</summary>
        <p>Import a result directory on the machine running this Dashboard. Existing files are kept in place.</p>
        <div class="bc-import"><select id="bc-import-kind" aria-label="Artifact type"><option value="teacher">Teacher</option>
          <option value="dataset">Dataset</option><option value="model">Model</option></select>
          <input type="text" id="bc-import-path" placeholder="/data/scratch/your-user/experiment/result" aria-label="Existing result directory">
          <button class="bc-secondary" data-action="import">Import result</button></div>
        <div id="bc-artifact-list"></div><button class="bc-link" data-action="export">Download workflow settings</button></details>`;
    const nav=this.$('.bc-steps'),panels=this.$('.bc-panels');
    stages.forEach((stage,i)=>{
      const button=element('button','bc-step');button.type='button';button.dataset.step=stage;
      button.innerHTML=`<span class="bc-step-number">0${i+1}</span><span><strong>${titles[i]}</strong><small>${descriptions[i]}</small></span><span class="bc-step-state">Ready</span>`;
      nav.append(button);this.$('#bc-start-at').append(new Option(`${i+1}. ${titles[i]}`,stage));
      const panel=element('section','bc-panel');panel.dataset.stage=stage;panel.hidden=i!==0;
      panel.innerHTML=`<div class="bc-stage-layout"><div class="bc-configuration"><div class="bc-card-head"><h3>${titles[i]}</h3></div><p class="bc-muted">${descriptions[i]}.</p><div class="bc-fields"></div><button class="bc-primary bc-launch" data-action="${stage}">${titles[i]} →</button><p class="bc-job-note">Saves a new result. Previous results stay available.</p></div><div class="bc-results"><div class="bc-result-heading"><h3>${['Search performance','Demonstration dataset','Learning curves','Flight qualification'][i]}</h3><span class="bc-result-state">Not started</span></div><div class="bc-stat-grid"></div><div class="bc-progress"><span></span></div><div class="bc-progress-label">Waiting for a run</div><div class="bc-result-body"></div></div></div>`;
      panels.append(panel);
      const history=element('div','bc-history');
      const select=document.createElement('select');select.dataset.history=stage;
      select.setAttribute('aria-label',`${titles[i]} history`);
      const log=element('button','bc-secondary','View log');log.dataset.action='log';log.dataset.historyLog=stage;
      if(stage==='validate'){
        const comparisons=document.createElement('select');comparisons.id='bc-validation-batch';
        comparisons.setAttribute('aria-label','Recorded flight batch');
        comparisons.addEventListener('change',()=>this.render());history.append(comparisons);
      }
      history.append(element('span','bc-muted','History'),select,log);
      const results=panel.querySelector('.bc-results');results.prepend(history);
      const saved=element('p','bc-muted bc-path');saved.dataset.resultPath=stage;history.after(saved);
      const launch=panel.querySelector('.bc-launch');launch.dataset.label=launch.textContent;
      const cancel=element('button','bc-secondary bc-cancel','Cancel job');
      cancel.dataset.action='cancel';cancel.dataset.cancelStage=stage;cancel.disabled=true;launch.after(cancel);
      const monitor=element('section','bc-job-monitor');monitor.setAttribute('aria-label',`${titles[i]} job progress`);
      monitor.innerHTML='<strong class="bc-monitor-state" role="status" aria-live="polite">Not started</strong><div class="bc-monitor-lines"></div><p class="bc-monitor-elapsed"></p><p class="bc-monitor-error" role="alert" hidden></p><details class="bc-monitor-details" hidden><summary>Details</summary><ul></ul></details><button class="bc-link" data-action="log" data-monitor-log disabled>View log</button>';
      cancel.after(monitor);
    });
    this.addSelect('optimize','scene','Run scene',[['jwst','JWST · Group 1'],['solar','Solar · Group 1'],['simple','Simple']]);
    const scenarioSection=element('div','bc-scenario-settings'),scenarioHeading=element('div','bc-scenario-heading');
    const scenarioTitle=element('span','','Mission scenarios');scenarioTitle.id='bc-scenarios-title';
    scenarioHeading.append(scenarioTitle);this.addScenarioHelp(scenarioHeading);
    const scenarios=element('fieldset','bc-scenarios');scenarios.setAttribute('aria-labelledby',scenarioTitle.id);
    Object.entries(labels).forEach(([value,label])=>{const n=element('label','bc-scenario');const c=document.createElement('input');c.type='checkbox';c.dataset.scenario=value;c.checked=true;n.append(c,document.createTextNode(label));scenarios.append(n);});
    scenarioSection.append(scenarioHeading,scenarios);this.fields('optimize').append(scenarioSection);
    this.fields('optimize').append(element('p','bc-muted','Each selected scenario is one independent flight per parameter set. All sets reuse the same initial states and schedule.'));
    this.addSlider('optimize','trials','Parameter sets to test',1,500,1,'sets');
    this.fields('optimize').append(element('div','bc-inherit-card','One set contains every searched parameter and flies all selected scenarios. One set tests the starting values; larger totals compare AutoML proposals.'));
    this.addSlider('optimize','steps','Steps per episode',6000,24000,1000,'steps');
    this.fields('optimize').append(element('p','bc-muted','Base steps per episode. Actual maneuver steps are added automatically.'));
    this.fields('optimize').append(element('p','bc-muted bc-schedule-note'));
    this.addNumber('optimize','seed','Experiment seed');
    this.addArtifact('collect','teacher','Teacher source');
    this.fields('collect').append(element('div','bc-inherit-card','Inherits the teacher’s scene, validated scenarios and saved parameters. Episodes are balanced across those scenarios.'));
    this.addSlider('collect','episodes','Demonstration episodes',4,100,4,'episodes');
    const collectionTable=element('section','bc-scenario-plan');collectionTable.id='bc-collection-plan';
    collectionTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.addHelp(collectionTable.querySelector('.bc-scenario-heading'),'Demonstration scenario details',
      '<h4>Demonstration maneuvers</h4><p>Inspection: no maneuvers.</p><p>Hover: 1–3 cycles.</p><p>Abort / Return: 1–2 cycles.</p><p>Combined: 1–2 of each in varied order.</p>');
    this.fields('collect').append(collectionTable);
    this.addArtifact('train','dataset','Dataset source');
    this.addSlider('train','training_trials','Training trials',1,100,1,'models');
    this.addSlider('train','shortlist','Candidates for flight selection',1,10,1,'models');
    this.addSlider('train','epochs','Maximum epochs',10,500,10,'epochs');
    this.fields('train').append(element('div','bc-inherit-card','AutoML searches MLP size, learning rate, batch size, history and weight decay. Each model uses the same data split. Training runs on CUDA.'));
    this.addArtifact('validate','model','BC model source');
    this.addSlider('validate','validation_episodes','Assessment episodes',4,40,4,'per policy / batch');
    const allocationTable=element('section','bc-scenario-plan');allocationTable.id='bc-assessment-plan';
    allocationTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes per policy</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.addHelp(allocationTable.querySelector('.bc-scenario-heading'),'Flight assessment details',
      '<h4>Flight assessment</h4><p>Each candidate and the teacher fly the same scenarios. The selected model then runs a separate final test on new seeds. Counts are per policy, per batch.</p>');
    this.fields('validate').append(allocationTable);
    const live=element('button','bc-secondary');live.dataset.action='live';live.textContent='Open BC live flight ↗';this.fields('validate').append(live);
    const allocation=this.root.querySelector('#ja-gpu-resources').cloneNode(true);allocation.removeAttribute('id');
    allocation.querySelectorAll('[id]').forEach(n=>n.removeAttribute('id'));
    allocation.querySelector('.ja-gpu-default').textContent='Default: automatic';
    this.$('.bc-toolbar').after(allocation);
    this.stats('optimize',[['Completed sets','0'],['Feasible candidates','—'],['Best evaluation','—']]);
    this.stats('collect',[['Recorded episodes','0'],['Saved demonstrations','0'],['Training samples','0']]);
    this.stats('train',[['Epoch','—'],['Validation MSE','—'],['Best epoch','—']]);
    this.stats('validate',[['Paired scenarios','—'],['BC qualified','—'],['Teacher qualified','—']]);
    this.addChart('optimize','search','Evaluation value','Qualified candidates only · lower is better · baseline = 1.00','set');
    this.addEvaluationHelp();
    this.addChart('train','loss','Action prediction error','Training / Validation · lower is better','epoch',1e-8);
    for(const stage of ['optimize','train','validate']){
      const results=element('div','bc-ranking');results.id=`bc-ranking-${stage}`;
      this.panel(stage).querySelector('.bc-result-body').append(results);
    }
    const quotas=element('div','bc-quota');this.panel('collect').querySelector('.bc-results').append(quotas);
    this.panel('collect').querySelector('.bc-result-body').innerHTML='<div class="bc-collection-status bc-inherit-card">Automatic budget and collection progress appear when a job starts.</div><div class="bc-empty"><span class="bc-empty-icon">▤</span><h4>Your flight examples will appear here</h4><p>One shard per episode, paired before each control action.<br>Unsafe or partial episodes remain saved and excluded from training.</p></div><div class="bc-flow"><span>State history</span><b>→</b><span>Teacher action</span><b>→</b><span>Demonstration dataset</span></div>';
    for(const stage of ['optimize','collect','train']){
      const summary=element('section','bc-parameter-summary');summary.id=`bc-parameters-${stage}`;
      if(stage==='optimize')this.$('#bc-chart-search').closest('article').after(summary);
      else if(stage==='train')this.$('#bc-chart-loss').closest('article').after(summary);
      else this.panel(stage).querySelector('.bc-result-body').prepend(summary);
    }
    const provenance=element('details','bc-recorded-teacher');provenance.hidden=true;
    provenance.append(element('summary','','Teacher used by displayed dataset'),element('section','bc-parameter-summary'));
    this.$('#bc-parameters-collect').after(provenance);
    const table=element('div','bc-table-wrap');table.innerHTML='<table class="bc-matrix bc-flight-matrix" id="bc-flight-metrics"><thead><tr><th>Flight metric</th><th>Teacher</th><th>BC</th><th>Criterion</th></tr></thead><tbody></tbody></table><p class="bc-muted">Lowest episode coverage; worst episode distance and pointing errors. Translation effort sums all assessment episodes and has no acceptance threshold.</p>';
    this.panel('validate').querySelector('.bc-result-body').append(table);
    const details=element('details','bc-maneuver-details');details.id='bc-maneuver-details';
    details.innerHTML='<summary>Maneuver details</summary><p class="bc-muted">Recorded maneuver timing and stable hold; the same acceptance limits still apply.</p><div class="bc-table-wrap"><table class="bc-matrix bc-flight-matrix"><thead><tr><th>Maneuver metric</th><th>Teacher</th><th>BC</th><th>Criterion</th></tr></thead><tbody></tbody></table></div>';
    this.panel('validate').querySelector('.bc-result-body').append(details);
    const compare=element('div','bc-comparisons');this.panel('validate').append(compare);
    for(const [key,title,unit] of [['standoff_error_m','Standoff error','m'],['speed_mps','Relative speed','m/s'],['camera_pointing_error_deg','Camera pointing error','deg']])this.addChart('validate',key,title,`Teacher / BC · ${unit} · first recorded episode`,'step',1,compare);
    const slot=element('div','bc-live-slot');slot.id='bc-live-slot';this.panel('validate').append(slot);
    this.renderMatrix(null);
  }

  $(selector){return this.node.querySelector(selector);}
  panel(stage){return this.$(`[data-stage="${stage}"]`);}
  fields(stage){return this.panel(stage).querySelector('.bc-fields');}
  addNumber(stage,key,label){const n=element('label','bc-field',label);const input=document.createElement('input');input.type='number';input.dataset.setting=key;n.append(input);this.fields(stage).append(n);}
  addSelect(stage,key,label,choices){const n=element('label','bc-field',label);const input=document.createElement('select');input.dataset.setting=key;choices.forEach(([v,l])=>input.append(new Option(l,v)));n.append(input);this.fields(stage).append(n);}
  addArtifact(stage,kind,label){const n=element('label','bc-field',label);const select=document.createElement('select');select.dataset.artifact=kind;select.append(new Option('Use latest available result',''));n.append(select);this.fields(stage).append(n);}
  addSlider(stage,key,label,min,max,step,unit,log=false) {
    const n=element('label','bc-field bc-slider');n.innerHTML=`<span>${label}</span><span class="bc-number-wrap"><input type="number" aria-label="${label} value" data-setting="${key}" step="${log?'any':step}" min="${log?10**min:min}" max="${log?10**max:max}"><small>${unit}</small></span><input type="range" aria-label="${label}" data-range="${key}" min="${min}" max="${max}" step="${step}" data-log="${log}">`;
    this.fields(stage).append(n);
  }
  stats(stage,items){const container=this.panel(stage).querySelector('.bc-stat-grid');items.forEach(([label,value])=>{const n=element('div','bc-stat');n.append(element('span','',label),element('strong','',value));container.append(n);});}
  addChart(stage,key,title,subtitle,xUnit,minimumHigh=1,parent=null){const card=element('article','bc-chart');card.append(element('h4','',title),element('p','bc-muted',subtitle));const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.id='bc-chart-'+key;svg.setAttribute('role','img');svg.setAttribute('aria-label',title);card.append(svg);(parent||this.panel(stage).querySelector('.bc-result-body')).append(card);this.charts[key]=new TelemetryChart(svg,'bc',{xUnit,minimumHigh,emptyLabel:'No recorded results yet'});this.charts[key].render([]);}

  setPolicy(policy) {
    const enabled=policy==='bc';if(enabled===this.enabled)return;this.enabled=enabled;this.node.hidden=!enabled;
    this.root.classList.toggle('ja-bc-mode',enabled);
    this.navigation.forEach((n,i)=>n.textContent=enabled?['Optimize','Demonstrations','Training','Validation'][i]:this.navigationLabels[i]);
    this.root.querySelector('.ja-sidebar-title').textContent=enabled?'Learning configuration':'Run configuration';
    this.mission.querySelector('h2').textContent=enabled?'BC live flight':'Inspection workspace';
    if(enabled){this.$('#bc-live-slot').append(this.mission);this.selectStage(this.stage);this.refresh();}
    else {this.missionAnchor.after(this.mission);delete this.root.dataset.bcStage;}
  }
  selectStage(stage){this.stage=stage;this.root.dataset.bcStage=stage;this.node.querySelectorAll('[data-stage]').forEach(n=>n.hidden=n.dataset.stage!==stage);this.node.querySelectorAll('[data-step]').forEach(n=>{n.setAttribute('aria-current',n.dataset.step===stage?'step':'false');});this.navigation.forEach((n,i)=>n.dataset.bcActive=String(stages[i]===stage));this.$('#bc-start-at').value=stage;this.renderMonitors();}
  persist(){try{localStorage.setItem(settingsKey,JSON.stringify(this.settings));}catch{} }
  applySettings(settings){this.settings=structuredClone(settings);this.settings.parameter_space={};this.settings.training_space={};this.settings.patience=15;this.settings.collection_rounds=3;this.settings.history_steps=4;delete this.settings.startup_trials;this.node.querySelectorAll('[data-setting]').forEach(n=>{if(n.type==='checkbox')n.checked=!!settings[n.dataset.setting];else n.value=settings[n.dataset.setting];});this.node.querySelectorAll('[data-range]').forEach(n=>{const v=settings[n.dataset.range];n.value=n.dataset.log==='true'?Math.log10(v):v;});this.node.querySelectorAll('[data-scenario]').forEach(n=>n.checked=settings.scenarios.includes(n.dataset.scenario));this.renderOptimization();this.renderTraining();this.renderSchedule();this.renderAssessmentPlan();this.lock();}
  input(event){
    const n=event.target;
    if(n.dataset.range){
      const value=n.dataset.log==='true'?10**Number(n.value):Number(n.value);
      this.settings[n.dataset.range]=Number(value.toPrecision(6));
      this.$(`[data-setting="${n.dataset.range}"]`).value=this.settings[n.dataset.range];
    }else if(n.dataset.setting){
      this.settings[n.dataset.setting]=n.type==='checkbox'?n.checked:n.type==='number'?Number(n.value):n.value;
      const r=this.$(`[data-range="${n.dataset.setting}"]`);
      if(r)r.value=r.dataset.log==='true'?Math.log10(Number(n.value)):n.value;
    }else if(n.dataset.scenario){
      this.settings.scenarios=[...this.node.querySelectorAll('[data-scenario]:checked')].map(n=>n.dataset.scenario);
    }else return;
    if(n.dataset.setting==='scene'){
      this.settings.parameter_space={};this.renderOptimization();
    }
    this.persist();
    if(n.dataset.setting==='wall_time_override')this.lock();
    if(['trials','episodes'].includes(n.dataset.setting)||['trials','episodes'].includes(n.dataset.range))this.render();
    if(n.dataset.setting==='steps'||n.dataset.range==='steps')this.renderSchedule();
    if(n.dataset.setting==='validation_episodes'||n.dataset.range==='validation_episodes')this.renderAssessmentPlan();
  }
  change(event){if(event.target.dataset.history){this.selections[event.target.dataset.history]=event.target.value;this.persistHistory();this.$('#bc-worker-log').hidden=true;this.render();}if(event.target.id==='bc-start-at')this.selectStage(event.target.value);if(event.target.dataset.artifact==='teacher')this.renderTeacher();if(event.target.dataset.artifact==='model')this.renderTraining();if(event.target.dataset.artifact)this.renderAssessmentPlan();}
  async click(event){const n=event.target.closest('button');if(!n||n.disabled)return;if(n.dataset.step){this.selectStage(n.dataset.step);return;}const a=n.dataset.action;if(!a)return;
    if(a==='reset'){this.applySettings(this.defaults);this.persist();this.message('Learning settings restored. Saved results are unchanged.');return;}
    if(a==='export'){const blob=new Blob([JSON.stringify(this.settings,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='bc_workflow_settings.json';link.click();URL.revokeObjectURL(url);return;}
    const launching=stages.includes(a)||a==='all',cancelTask=a==='cancel'?this.activeTask():null;
    if(launching){const stage=a==='all'?this.$('#bc-start-at').value:a;
      this.pendingTask={state:'submitting',stage,stages:a==='all'?stages.slice(stages.indexOf(stage)):[stage],created_at:Date.now()/1000};}
    if(cancelTask)this.cancelRequested.add(cancelTask.id);
    this.busy=true;this.lock();this.renderMonitors();try{
      if(a==='import'){await this.request('/api/learning/import',{kind:this.$('#bc-import-kind').value,path:this.$('#bc-import-path').value.trim()});this.message('Result imported. It is available in the source selectors.');}
      else if(a==='cancel'){if(!cancelTask)throw Error('No active learning job.');await this.request('/api/learning/cancel',{id:taskKey(cancelTask)});this.message('Cancellation requested. Completed artifacts are retained.');}
      else if(a==='log'){const id=n.dataset.taskId||taskKey(this.task());if(!id)throw Error('No job log is available.');const result=await this.request(`/api/learning/${id}/log`);this.$('#bc-worker-log').textContent=result.text;this.$('#bc-worker-log').hidden=false;this.$('#bc-worker-log').scrollIntoView({behavior:'smooth',block:'center'});}
      else if(a==='live'){const path=this.inputs().model;if(!path)throw Error('Choose a trained model or import its result directory.');this.onFlight(await this.request('/api/learning/playback',{path}));this.mission.scrollIntoView({behavior:'smooth'});}
      else{const stage=a==='all'?this.$('#bc-start-at').value:a;const value=await this.request('/api/learning',{stage,run_all:a==='all',settings:this.settings,inputs:this.inputs()});for(const step of value.stages)this.selections[step]=taskKey(value);this.persistHistory();this.data.tasks=[value,...this.data.tasks.filter(t=>taskKey(t)!==taskKey(value))];this.pendingTask=null;this.message('Job submitted. Live status appears below the controls.');}
    }catch(error){if(cancelTask)this.cancelRequested.delete(cancelTask.id);if(launching)this.pendingTask={...this.pendingTask,state:'failed',error:error.message,elapsed_seconds:0};this.message(error.message,true);}finally{this.busy=false;await this.refresh();this.lock();this.renderMonitors();}}
  inputs(){return Object.fromEntries([...this.node.querySelectorAll('[data-artifact]')].map(n=>[n.dataset.artifact,n.value||this.data.artifacts.find(a=>a.kind===n.dataset.artifact)?.path||'']).filter(([,path])=>path));}
  persistHistory(){try{localStorage.setItem(historyKey,JSON.stringify(this.selections));}catch{} }
  task(stage=this.stage){
    const available=this.data.tasks.filter(t=>t.stages?.includes(stage));
    const selected=this.selections[stage];
    return selected===undefined?available[0]:available.find(t=>taskKey(t)===selected);
  }
  renderHistories(){
    for(const stage of stages){
      const available=this.data.tasks.filter(t=>t.stages?.includes(stage));
      if(this.selections[stage]===undefined&&available.length)this.selections[stage]=taskKey(available[0]);
      const select=this.$(`[data-history="${stage}"]`),selected=this.selections[stage]||'';
      select.replaceChildren(new Option('Configured settings', ''),...available.map(task=>new Option(
        `${new Date(task.created_at*1000).toLocaleString('en-US')} · ${task.source||'Dashboard'} · ${stageMonitor(task,stage).title}`,taskKey(task))));
      if(selected&&!available.some(t=>taskKey(t)===selected))select.append(new Option('Saved record unavailable',selected));
      select.value=selected;
      const task=this.task(stage),log=this.$(`[data-history-log="${stage}"]`);
      log.dataset.taskId=taskKey(task);
      const path=this.$(`[data-result-path="${stage}"]`);
      const artifact={optimize:'teacher',collect:'dataset',train:'model'}[stage];
      path.textContent=task?(task.artifacts?.[artifact]?.path||`${task.folder||task.directory}/${stage}`):
        selected?'The saved record could not be read. Check the history error or result directory.':'';
    }
    this.persistHistory();
  }
  activeTask(){return this.data.tasks.find(t=>!terminal.has(t.state));}
  monitorTask(){const task=this.pendingTask||this.activeTask()||this.task();return task&&this.cancelRequested.has(task.id)&&!terminal.has(task.state)?{...task,state:'cancelling'}:task;}
  message(message,error=false){this.$('#bc-message').textContent=message;this.$('#bc-message').classList.toggle('bc-error',error);}
  async refresh(){if(this.polling)return;this.polling=true;try{this.data=await this.request('/api/learning');for(const task of this.data.tasks)if(terminal.has(task.state))this.cancelRequested.delete(task.id);const gpuMax=this.data.gpu_limits?.partitions?.batch?.max_slices_per_job;if(gpuMax){this.$('[data-setting="gpu_slices"]').max=gpuMax;this.$('.ja-gpu-maximum').textContent=`/ ${gpuMax}`;}if(!this.defaults){this.defaults=this.data.settings;let saved={};try{saved=JSON.parse(localStorage.getItem(settingsKey)||localStorage.getItem('jwst-bc-workbench-v10')||'{}');}catch{}this.applySettings({...this.defaults,...saved});this.message('Choose a step. Existing results can be reused without running earlier steps.');}this.render();if(this.data.history_errors?.length)this.message('Some history could not be read: '+this.data.history_errors.join('; '),true);}catch(error){this.message(error.message,true);}finally{this.polling=false;}}
  lock(){
    const active=this.activeTask(),locked=this.busy||!!active||!this.defaults;
    const current=active?.stage||active?.gpu_preparation?.stage||active?.stages?.[0];
    this.node.querySelectorAll('[data-setting],[data-range],[data-scenario],[data-artifact],#bc-start-at').forEach(n=>n.disabled=locked);
    this.$('[data-setting="wall_minutes"]').disabled=locked||!this.settings.wall_time_override;
    this.$('.ja-gpu-default').hidden=!!this.settings.wall_time_override;
    this.node.querySelectorAll('.bc-launch,[data-action="all"],[data-action="live"]').forEach(n=>n.disabled=locked||!this.data.can_launch||this.isFlightActive());
    this.node.querySelectorAll('[data-action="cancel"]').forEach(n=>{
      n.disabled=this.busy||!active||active.owns_allocation===false||!active.job_id||active.state==='cancelling'||
        this.cancelRequested.has(active.id)||!!n.dataset.cancelStage&&n.dataset.cancelStage!==current;
    });
    this.node.querySelectorAll('[data-action="log"]').forEach(n=>n.disabled=this.busy||!n.dataset.taskId);
    this.$('[data-action="reset"]').disabled=locked;
  }

  renderMonitors(){
    const task=this.monitorTask(),current=task?.stage||task?.gpu_preparation?.stage||task?.stages?.[0];
    this.$('#bc-active-status').textContent=task?`${stageMonitor(task,current).title} · ${titles[stages.indexOf(current)]}${task.id?' · '+task.id:''}`:'';
    this.$('#bc-active-status').classList.toggle('bc-error',!!task?.error);
    for(const stage of stages){
      const stageTask=task?.stages?.includes(stage)&&!terminal.has(task.state)?task:this.task(stage);
      const view=stageMonitor(stageTask,stage),panel=this.panel(stage),monitor=panel.querySelector('.bc-job-monitor');
      monitor.dataset.state=view.state;monitor.querySelector('.bc-monitor-state').textContent=view.title;
      monitor.querySelector('.bc-monitor-lines').replaceChildren(...view.lines.map(line=>element('p','',line)));
      const seconds=Math.floor(view.elapsed||0),elapsed=monitor.querySelector('.bc-monitor-elapsed');
      elapsed.textContent=view.elapsed==null?'':`Job elapsed: ${Math.floor(seconds/3600).toString().padStart(2,'0')}:${Math.floor(seconds/60)%60<10?'0':''}${Math.floor(seconds/60)%60}:${(seconds%60).toString().padStart(2,'0')}`;
      const error=monitor.querySelector('.bc-monitor-error');error.hidden=!view.error;error.textContent=view.error||'';
      const details=monitor.querySelector('.bc-monitor-details');details.hidden=!view.details.length;
      details.querySelector('ul').replaceChildren(...view.details.map(line=>element('li','',line)));
      const log=monitor.querySelector('[data-monitor-log]');log.dataset.taskId=taskKey(stageTask);log.hidden=!stageTask?.id;
      const launch=panel.querySelector('.bc-launch');launch.textContent=current===stage&&view.state==='submitting'?'Submitting…':launch.dataset.label;
      this.$(`[data-step="${stage}"] .bc-step-state`).textContent=view.title;
      panel.querySelector('.bc-result-state').textContent=stageMonitor(this.task(stage),stage).title;
    }
    this.$('[data-action="all"]').textContent=this.pendingTask?.state==='submitting'?'Submitting…':'Run remaining steps →';
  }

  render(){
    this.renderHistories();
    let task=this.task('optimize');
    this.node.querySelectorAll('[data-artifact]').forEach(n=>{const old=n.value,kind=n.dataset.artifact,available=this.data.artifacts.filter(a=>a.kind===kind);n.replaceChildren(new Option(available.length?'Use latest: '+available[0].label:'No saved '+kind+' yet',''),...available.map(a=>new Option(a.label+' · '+a.path,a.path)));if([...n.options].some(o=>o.value===old))n.value=old;});
    const list=this.$('#bc-artifact-list');list.replaceChildren(...this.data.artifacts.map(a=>element('p','bc-path',a.kind.toUpperCase()+' · '+a.path)));
    this.renderMonitors();
    const trials=(task?.optimize_progress?.trials||[]).filter(t=>t.result),feasible=trials.filter(t=>t.result.feasible);
    const timed=!trials.length||trials.some(t=>Object.hasOwn(t.result,'evaluation_value'));
    let best=timed?Infinity:-Infinity;
    const search=trials.flatMap(t=>{
      const value=timed?t.result.evaluation_value:t.result.objective;
      if(t.result.feasible&&Number.isFinite(value))best=timed?Math.min(best,value):Math.max(best,value);
      return Number.isFinite(best)?[{x:t.index+1,y:best}]:[];
    });
    const caption=timed?'Evaluation value':'Historical Policy reward';
    this.$('#bc-chart-search').closest('article').querySelector('h4').textContent=caption;
    this.panel('optimize').querySelector('.bc-stat:last-child span').textContent=timed?'Best evaluation':'Historical reward';
    this.updateStats('optimize',[trials.length,feasible.length,Number.isFinite(best)?number(best,3):'—']);
    this.progress('optimize',trials.length,task?.optimize_progress?.settings.budget||task?.settings.trials||this.settings.trials,'sets');
    this.plot('search',[search],[caption]);
    this.renderRanking('optimize',trials.map(t=>({index:t.index,status:t.result.feasible?'Qualified':'Rejected',
      score:timed?t.result.evaluation_value:t.result.objective,policy:t.result.policy_reward})),task?.optimize_progress?.importance,timed);
    this.renderOptimization();this.renderTeacher();
    task=this.task('collect');
    const episodes=task?.collect_progress?.episodes||[],qualified=episodes.filter(e=>e.qualified&&e.completed);this.updateStats('collect',[episodes.length,qualified.length,qualified.reduce((n,e)=>n+e.samples,0).toLocaleString('en-US')]);this.progress('collect',episodes.length,task?.settings.episodes||this.settings.episodes,'episodes');
    const examples=this.panel('collect').querySelector('.bc-empty');
    examples.querySelector('h4').textContent=episodes.length?'Latest recorded episodes':'Your flight examples will appear here';
    examples.querySelector('p').textContent=episodes.length?episodes.slice(-5).map(e=>`Episode ${e.episode} · ${labels[e.scenario_family]||'Flight'} · ${e.samples.toLocaleString('en-US')} samples${e.recovery_perturbation?.enabled?` · ${e.recovery_perturbation.burst_count} bursts / ${e.recovery_perturbation.perturbed_steps} perturbed steps`:''} · ${e.qualified?'saved':'excluded: '+(e.rejection_reasons||['flight qualification']).join(', ')}`).join('\n'):'One shard per episode, paired before each control action. Unsafe or partial episodes remain saved and excluded from training.';
    const collection=task?.collection_progress;
    this.panel('collect').querySelector('.bc-quota').textContent=collection?.quotas?Object.entries(collection.quotas).map(([name,total])=>`${labels[name]}: ${collection.qualified[name]} / ${total} saved`).join(' · '):'Episodes are balanced across the teacher’s validated mission types.';
    const status=this.panel('collect').querySelector('.bc-collection-status');
    status.textContent=collection?.state==='calibrating'?`Measuring complete teacher maneuvers: ${(collection.families||[]).map(s=>labels[s]).join(' / ')}. Calibration budget: ${collection.episode_steps.toLocaleString('en-US')} steps.`:
      collection?.state==='running'?`Round ${collection.round} / 3 · ${collection.current_episode?'Episode '+collection.current_episode:'Preparing flights'} · Teacher base: ${collection.base_steps.toLocaleString('en-US')} steps · Actual maneuver steps are added automatically${collection.current_step!=null?' · Actual step '+collection.current_step+' · '+collection.current_phase:''}`:
      collection?`${collection.state==='completed'?'Collection complete':'Collection needs attention'} · Teacher base: ${collection.base_steps?.toLocaleString('en-US')||'—'} steps · ${collection.round||0} rounds.`:'Automatic budget and collection progress appear when a job starts.';
    if(collection?.last_rejections?.length)status.textContent+=' · Last exclusions: '+collection.last_rejections.map(e=>`${labels[e.scenario_family]||'Flight'}: ${(e.rejection_reasons||[]).join(', ')}`).join('; ')+'.';
    this.progress('collect',qualified.length,task?.settings.episodes||this.settings.episodes,'saved demonstrations');
    task=this.task('train');
    const automl=task?.automl_progress,train=automl?.current||task?.train_progress;
    this.updateStats('train',[train?`${train.epoch} / ${train.epochs}`:'—',train?number(train.best_validation_mse,6):'—',train?.best_epoch||'—']);
    if(automl)this.progress('train',automl.trials.filter(t=>['completed','pruned'].includes(t.state)).length,automl.settings.trials,'model trials');
    else this.progress('train',train?.epoch||0,train?.epochs||this.settings.epochs,'epochs');
    this.plot('loss',[(train?.history||[]).map(h=>({x:h.epoch,y:h.train_mse})),(train?.history||[]).map(h=>({x:h.epoch,y:h.validation.mse}))],['Training','Validation']);
    this.panel('train').querySelector('.bc-chart h4').textContent=automl?`${automl.state==='completed'?'Selected model':`Trial ${automl.active_trial||'—'}`} · action prediction error`:'Action prediction error';
    this.renderRanking('train',(automl?.trials||[]).map(t=>({index:t.index,status:t.state,score:t.validation_mse})),automl?.importance);
    this.renderTraining();this.renderAssessmentPlan();
    task=this.task('validate');
    const batches=this.$('#bc-validation-batch'),oldBatch=batches.value;
    const comparisons=[...(task?.validate_progress?[{key:'final',label:'Final assessment',comparison:task.validate_progress}]:[]),
      ...(task?.development_comparisons||[]).map(item=>({key:String(item.index),label:`Development · candidate ${item.index+1}`,comparison:item.comparison}))];
    batches.replaceChildren(...comparisons.map(item=>new Option(item.label,item.key)));
    if(comparisons.some(item=>item.key===oldBatch))batches.value=oldBatch;
    batches.hidden=comparisons.length<2;
    const result=comparisons.find(item=>item.key===batches.value)?.comparison;this.updateStats('validate',[result?.scenarios.length||'—',result?`${result.reports.bc.episodes.filter(e=>e.feasible).length} / ${result.scenarios.length}`:'—',result?`${result.reports.teacher.episodes.filter(e=>e.feasible).length} / ${result.scenarios.length}`:'—']);this.progress('validate',result?result.scenarios.length:0,result?.scenarios.length||this.settings.validation_episodes,'paired scenarios');this.renderMatrix(result);
    this.panel('validate').querySelector('.bc-result-heading h3').textContent=result?`Flight qualification · ${comparisons.find(item=>item.key===batches.value)?.label}`:'Flight qualification';
    const selection=result?.candidate_selection||task?.selection_progress;
    this.renderRanking('validate',(selection?.candidates||[]).map(t=>({index:t.index,status:t.index===selection.selected?'Selected':t.qualified?'Qualified':'Rejected',score:t.flight_comparison?t.flight_comparison.evaluation_value:t.objective})),{},(selection?.candidates||[]).some(t=>t.flight_comparison));
    for(const key of ['standoff_error_m','speed_mps','camera_pointing_error_deg'])this.plot(key,['teacher','bc'].map(p=>(result?.curves[p]||[]).filter(row=>Number.isFinite(row[key])).map(row=>({x:row.step,y:row[key]}))),['Teacher','BC']);
    this.lock();
  }
  updateStats(stage,values){this.panel(stage).querySelectorAll('.bc-stat strong').forEach((n,i)=>n.textContent=values[i]);}
  progress(stage,value,total,unit){const panel=this.panel(stage);panel.querySelector('.bc-progress span').style.width=`${Math.min(100,100*value/(total||1))}%`;panel.querySelector('.bc-progress-label').textContent=`${value} / ${total||'—'} ${unit}`;}
  plot(key,sets,names){this.charts[key].render(sets.map((data,i)=>({id:names[i],label:names[i],color:palette[i],data})));}
  renderOptimization(){
    const recorded=this.task('optimize')?.optimization_summary,catalog=this.data.search_catalog?.control?.[this.settings.scene]||{};
    const draft={status:'not_started',rows:Object.entries(catalog).map(([name,base])=>{
      const item={...base,...this.settings.parameter_space?.[name]};
      return {name,label:item.label,unit:item.unit,initial:item.value,range:[item.low,item.high],selected:null};
    })};
    const shown=recorded&&!recorded.error&&recorded.rows?.length?recorded:draft;
    this.renderParameters(this.$('#bc-parameters-optimize'),shown,'Selected parameter set',false);
  }
  renderTeacher(){
    const task=this.task('collect'),running=task&&!terminal.has(task.state)&&task.stages.includes('collect');
    const path=this.inputs().teacher,summary=running?task.collection_teacher_summary:this.data.teacher_summaries?.[path];
    this.renderParameters(this.$('#bc-parameters-collect'),summary,
      running?'Teacher used by this job':'Selected teacher for next collection',true);
    const recorded=this.$('.bc-recorded-teacher');
    recorded.hidden=!!running||!task?.collection_teacher_summary||!task?.collect_progress;
    if(!recorded.hidden)this.renderParameters(recorded.querySelector('section'),task.collection_teacher_summary,
      'Recorded teacher parameters',true);
    this.renderCollectionPlan(summary,running?task.settings.episodes:this.settings.episodes,!!path||!!running);
  }
  renderTraining(){
    const node=this.$('#bc-parameters-train'),catalog=this.data.search_catalog?.training||{};
    const draft={status:'not_started',rows:Object.entries(catalog).map(([name,item])=>({
      name,label:item.label,initial:item.value,choices:item.choices,
      range:item.kind==='float'?[item.low,item.high]:null,step:item.step,selected:null
    }))};
    const task=this.task('train'),summary=task?(task.training_summary||draft):(this.data.model_summaries?.[this.inputs().model]||draft);
    node.replaceChildren(element('h4','','Selected training configuration'));
    if(summary.error){node.append(element('p','bc-error','Model unavailable: '+summary.error));return;}
    const states={not_started:'Configured search · no trained model yet',
      training_pending:'Training running · no completed candidate yet',
      best_observed:'Best observed validation error · search running',
      training_selected:'Selected by validation error · flight selection pending',
      flight_selection_running:'Development flights running · provisional validation selection',
      flight_selected:'Selected by development flight · final validation pending',
      flight_validated:'Flight-selected model · final validation passed',
      final_validation_failed:'Flight-selected model · final validation failed',
      flight_selection_failed:'No candidate passed development flight qualification',
      saved_model:'Saved model configuration · flight status not recorded'};
    const status=element('p','bc-selection-state',states[summary.status]||summary.status);
    if(['final_validation_failed','flight_selection_failed'].includes(summary.status))status.classList.add('bc-error');
    node.append(status);
    if(summary.path)node.append(element('p','bc-muted bc-path',summary.path));
    node.append(element('p','bc-muted','Read only · all six parameters are searched. Selected values come from recorded results.'));
    this.renderParameterTable(node,summary.rows,{training:true});
    if(summary.trial!=null||Number.isFinite(summary.validation_mse)){
      const trial=summary.trial!=null?`Trial ${summary.trial+1}`:'Saved model';
      node.append(element('p','bc-muted',`${trial} · Validation MSE: ${number(summary.validation_mse,6)} · Best epoch: ${summary.best_epoch??'—'}`));
    }
  }
  renderParameters(node,summary,title,teacher){
    node.replaceChildren(element('h4','',title));
    if(!summary){node.append(element('p','bc-muted','Choose a qualified teacher source to view its saved parameters.'));return;}
    if(summary.error){node.append(element('p','bc-error','Teacher unavailable: '+summary.error));return;}
    const states={not_started:'Configured search · no measured result yet',searching:'Search running · no feasible candidate yet',
      feasible_unvalidated:'Best observed feasible candidate · validation pending',validated_teacher:'Validated teacher · ready for collection',
      validation_failed:'Held-out validation failed · unavailable for collection',no_feasible_teacher:'No feasible teacher · unavailable for collection',baseline_unqualified:'Baseline did not qualify · check coverage, quality and episode budget'};
    const status=element('p','bc-selection-state',states[summary.status]||summary.status);
    if(['validation_failed','no_feasible_teacher','baseline_unqualified'].includes(summary.status))status.classList.add('bc-error');node.append(status);
    if(summary.path)node.append(element('p','bc-muted bc-path',summary.path));
    if(teacher){
      node.append(element('p','bc-muted',`Read only · ${summary.scene||'Saved scene'} · ${(summary.scenarios||[]).map(s=>labels[s]||s).join(' / ')}`));
      node.append(element('p','bc-muted','These saved values define the teacher. Editing Step 1 does not change this artifact.'));
    }else{
      if(summary.path)node.append(element('p','bc-muted',`Saved run · ${summary.scene||'Scene unavailable'} · ${(summary.scenarios||[]).map(s=>labels[s]||s).join(' / ')}`));
      node.append(element('p','bc-muted',summary.best_trial!=null?`Set ${summary.best_trial+1} · one measured parameter set; not a proven global optimum.`:'Start values are the first set. Selection remains empty until a feasible flight is measured.'));
    }
    const format=v=>Number.isFinite(v)?String(Number(v.toPrecision(7))):'—';
    this.renderParameterTable(node,summary.rows,{teacher});
    const measured=summary.search_result,validation=summary.validation||{},candidate=validation.candidate;
    if(teacher){
      const label=Object.hasOwn(candidate||{},'evaluation_value')?'Held-out evaluation':'Historical reward';
      const value=Object.hasOwn(candidate||{},'evaluation_value')?candidate.evaluation_value:candidate?.objective;
      node.append(element('p','bc-muted',`${label}: ${number(value,3)} · ${candidate?.episode_count??'—'} episodes`));return;
    }
    const score=element('div','bc-result-scores');
    const timed=!measured||Object.hasOwn(measured,'evaluation_value');
    const scores=timed?[['Search evaluation',measured?.evaluation_value],['Worst category ratio',Math.max(...Object.values(measured?.category_ratios||{}))],
      ['Held-out evaluation',candidate?.evaluation_value],['Policy reward · auxiliary',measured?.policy_reward]]:
      [['Historical mean reward',measured?.objective],['Historical worst reward',measured?.worst_reward],
       ['Held-out mean reward',candidate?.objective],['Held-out baseline reward',validation.baseline?.objective]];
    scores.forEach(([label,value])=>{
      const cell=element('div');cell.append(element('span','bc-muted',label),element('strong','',number(value,2)));score.append(cell);
    });node.append(score);
    this.renderTimeComparison(node,measured);
    if(candidate?.time_comparison){node.append(element('h4','','Held-out time comparison'));this.renderTimeComparison(node,candidate);}
    if(measured||candidate){
      const checks=element('div','bc-table-wrap'),grid=element('table','bc-matrix'),head=element('thead'),r=element('tr');
      ['Flight constraint','Search','Held-out validation'].forEach(s=>r.append(element('th','',s)));head.append(r);grid.append(head);
      const rows=element('tbody');[...new Set([...Object.keys(measured?.constraints||{}),...Object.keys(candidate?.constraints||{})])].forEach(key=>{
        const row=element('tr');row.append(element('td','',key.replaceAll('_',' ')));
        for(const result of [measured,candidate]){const margin=result?.constraints?.[key];row.append(element('td','',Number.isFinite(margin)?`${margin<=0?'Pass':'Fail'} · ${format(margin)}`:'Pending'));}rows.append(row);
      });grid.append(rows);checks.append(grid);node.append(checks,element('p','bc-muted','Signed constraint margins: every value must be ≤ 0. Search and held-out validation use different initial-state seeds.'));
    }
  }
  renderParameterTable(node,rows=[],{teacher=false,training=false}={}){
    const wrap=element('div','bc-table-wrap'),table=element('table','bc-matrix bc-parameter-table');
    const head=element('thead'),header=element('tr');
    (teacher?['Parameter','Teacher value']:['Parameter','Initial value','Search range','Selected value'])
      .forEach(value=>header.append(element('th','',value)));
    head.append(header);table.append(head);const body=element('tbody');
    for(const item of rows){
      const scale=parameterScale(item.name),display=value=>
        Number.isFinite(value)?parameterText(item.name,value*scale):'—';
      const row=element('tr'),name=element('td');
      const metadata=item.name+(item.unit?' · '+(scale===1?item.unit:'deg/s'):'');
      name.append(element('span','',item.label),element('small','bc-muted',metadata));row.append(name);
      let range=item.choices?item.choices.map(display).join(', '):
        item.range?item.range.map(display).join(' – '):training?'Not recorded':'Not searched (saved run)';
      if(training&&item.step)range+=' · step '+parameterText(item.name,item.step);
      const values=teacher?[display(item.selected)]:[display(item.initial),range,display(item.selected)];
      values.forEach(value=>row.append(element('td','',value)));body.append(row);
    }
    table.append(body);wrap.append(table);node.append(wrap);
  }
  renderRanking(stage,entries,importance={},timed=false){
    const node=this.$(`#bc-ranking-${stage}`);node.replaceChildren();
    node.append(element('h4','',stage==='validate'?'Candidate flight comparison':'Candidate results'));
    if(!entries.length){node.append(element('p','bc-muted','Measured candidates will appear here after a run.'));return;}
    const table=element('table','bc-matrix'),head=element('thead'),row=element('tr');
    [stage==='optimize'?'Set':'Trial','Status',stage==='train'?'Validation MSE':timed?'Evaluation ↓':'Historical reward'].forEach(s=>row.append(element('th','',s)));head.append(row);table.append(head);
    const body=element('tbody');entries.slice(-12).forEach(item=>{const r=element('tr');[item.index+1,item.status,number(item.score,stage==='train'?6:2)].forEach(v=>r.append(element('td','',v)));body.append(r);});table.append(body);node.append(table);
    if(Object.keys(importance).length){node.append(element('h4','','Estimated parameter importance'));
      Object.entries(importance).slice(0,6).forEach(([name,value])=>{const bar=element('div','bc-importance');bar.append(element('span','',name),element('strong','',number(value*100,0)+'%'));const fill=element('i');fill.style.width=Math.max(0,Math.min(100,value*100))+'%';bar.append(fill);node.append(bar);});
      node.append(element('p','bc-muted','Search-based estimates, not proof that a parameter can be removed.'));
    }
  }
  renderSchedule(){
    const n=Number(this.settings.steps)||12000;
    this.$('.bc-schedule-note').textContent=`Hover / Abort: step ${Math.floor(n/2).toLocaleString('en-US')}. Combined: Hover at ${Math.floor(n*.3).toLocaleString('en-US')}, Abort at ${Math.floor(n*.7).toLocaleString('en-US')}.`;
  }
  addHelp(heading,title,content){
    // Reuse one accessible disclosure and viewport placement for static English explanations.
    const help=element('details','bc-help');
    const summary=element('summary','','?');summary.setAttribute('aria-label',title);summary.title=title;
    const body=element('div','bc-help-body');body.innerHTML=content;help.append(summary,body);
    help.addEventListener('toggle',()=>{
      if(!help.open)return;
      const bounds=heading.getBoundingClientRect();
      const below=innerHeight-bounds.bottom-16,above=bounds.top-16;
      const upwards=below<Math.min(body.scrollHeight,innerHeight*.65)&&above>below;
      body.style.top=upwards?'auto':'30px';body.style.bottom=upwards?'calc(100% + 8px)':'auto';
      body.style.maxHeight=Math.max(100,Math.min(innerHeight*.65,upwards?above:below))+'px';
    });
    heading.append(help);
  }
  addScenarioHelp(heading){
    // Explain the existing scheduler; scenario generation and flight rules remain in Python.
    this.addHelp(heading,'Mission scenario details',`<h4>Mission scenarios</h4>
      <p>N is the base step budget, including Approach and inspection. The base clock pauses from an accepted Hover or Abort until inspection resumes. Triggers use this base clock; actual maneuver steps are added, with cycle timeouts and a total cap of 3 × N (up to 864,000 steps).</p>
      <p><strong>Inspection:</strong> normal inspection with no scheduled Hover or Abort.</p>
      <p><strong>Hover / Continue:</strong> request Hover once at 0.5N. Brake and return to the captured hover point; automatically Continue inspection after a continuous stable hold (default 5 seconds).</p>
      <p><strong>Abort / Return:</strong> request Abort once at 0.5N. Retreat to the outer orbit, automatically request Return when retreat completes, then resume inspection after returning.</p>
      <p><strong>Combined:</strong> request Hover once at 0.3N, Continue after the stable hold, then request Abort once at 0.7N after inspection has resumed. Return follows retreat completion.</p>
      <p><strong>Example:</strong> at N = 10,000, separate Hover or Abort cases trigger at step 5,000; Combined uses Hover at 3,000 and Abort at 7,000. Requests wait for a legal phase and any required earlier maneuver to complete. Unexecuted or incomplete maneuvers fail qualification.</p>
      <p>Each selected scenario runs as a separate episode for every parameter set. All sets use the same cases. Selecting all four runs four flights per set; Combined checks their sequence, while the separate cases check each maneuver on its own.</p>`);
  }
  addEvaluationHelp(){
    const help=element('details','bc-help');
    help.innerHTML=`<summary aria-label="How parameter selection works" title="How parameter selection works">?</summary>
      <div class="bc-help-body"><h4>How the teacher is selected</h4>
      <p>Each set flies every selected scenario. Four selections mean four flights per set, not twelve. Initial states and planned trigger steps are frozen for all candidates.</p>
      <p>Triggers count base steps: Hover and Abort at 50%; Combined Hover at 30% and Abort at 70%. At 10,000 base steps these are 5,000 / 3,000 / 7,000. Actual maneuver steps are added automatically. Late commands wait for a legal phase; unexecuted or incomplete maneuvers fail qualification.</p>
      <p>Safety, distance, pointing, coverage and maneuver quality must all pass. Hover requires a continuous stable hold. A coverage failure means the task was not completed within the budget; it does not by itself mean unstable flight.</p>
      <p>Coverage angle is a planning parameter. Every set is assessed with the same frozen coverage angle, so a wider setting cannot win simply by enlarging the counted viewing region.</p>
      <p>The first set supplies the measured baseline. Ratio = candidate time / baseline time in the same case. Inspection uses first coverage-target time; Hover uses time to confirmed stable hold; Abort / Return uses command-to-return completion time. Combined averages those three ratios. Repeated cases are averaged within each category.</p>
      <p><strong>Evaluation = 0.5 × worst category ratio + 0.5 × mean category ratio. Lower is better.</strong></p>
      <p>Example: A has ratios 0.80 / 1.40 / 0.70: evaluation 1.183. B has 0.90 / 1.10 / 0.90: evaluation 1.033. Both qualify; B is selected because its slowest category regresses less. Below 1 is faster than the baseline. Values at 0.001 resolution are compared by error, then normalized control effort.</p>
      <p>Policy reward is auxiliary and does not choose the teacher. Missing baseline times stop comparison. A selected teacher is exported only after qualification on new seeds.</p></div>`;
    this.panel('optimize').querySelector('.bc-result-heading h3').after(help);
  }
  renderTimeComparison(node,result){
    if(!result?.time_comparison)return;
    const metrics={coverage_seconds:'Coverage target',hover_seconds:'Stable Hover',abort_return_seconds:'Abort / Return'};
    const wrap=element('div','bc-table-wrap'),table=element('table','bc-matrix'),head=element('thead'),heading=element('tr');
    ['Scenario / metric','Baseline · s','Candidate · s','Ratio','Quality','Coverage','Schedule'].forEach(text=>heading.append(element('th','',text)));
    head.append(heading);table.append(head);const body=element('tbody');
    for(const item of result.time_comparison){
      const row=element('tr');row.append(element('td','',`${labels[item.family]||item.family} · ${metrics[item.metric]||item.metric}`));
      [number(item.baseline_seconds),number(item.candidate_seconds),number(item.ratio,3),
        item.quality_pass?'Pass':'Fail',Number.isFinite(item.coverage)?number(item.coverage*100,1)+'%':'—',
        item.schedule_complete?'Complete':'Incomplete'].forEach(text=>row.append(element('td','',text)));body.append(row);
    }
    table.append(body);wrap.append(table);node.append(wrap);
    if(!result.feasible)node.append(element('p','bc-error','Rejected: check quality, coverage, schedule and the constraint results below. Missing times are not assigned a fabricated ratio.'));
  }
  renderCollectionPlan(summary,count,hasTeacher){
    const node=this.$('#bc-collection-plan'),status=node.querySelector('.bc-plan-source');
    const body=node.querySelector('tbody'),foot=node.querySelector('tfoot');body.replaceChildren();foot.replaceChildren();
    const families=hasTeacher?summary?.collection_families:Object.keys(labels);
    const available=families?.length&&Number.isInteger(count)&&count>=4&&count<=100&&count%4===0;
    status.classList.toggle('bc-error',!!summary?.error);
    status.textContent=summary?.error?'Teacher unavailable: '+summary.error:
      !available?'Scenario allocation unavailable.':hasTeacher?'Selected teacher scenarios':'Preview · all four scenarios';
    if(!available||summary?.error)return;
    families.forEach((family,index)=>{
      const episodes=Math.floor(count/families.length)+(index<count%families.length?1:0);
      const row=element('tr');row.append(element('td','',labels[family]||family),element('td','',String(episodes)));body.append(row);
    });
    const total=element('tr');total.append(element('th','','Total episodes'),element('th','',String(count)));foot.append(total);
  }
  renderAssessmentPlan(){
    const node=this.$('#bc-assessment-plan');if(!node)return;
    const inputs=this.inputs(),model=inputs.model,teacher=inputs.teacher;
    let plan=model?this.data.assessment_plans?.[model]:null;
    let description='Saved model scenarios';
    if(!plan&&teacher){plan=this.data.teacher_summaries?.[teacher]?.assessment_plan;description='Teacher preview · model not selected or lineage not recorded';}
    if(!plan){plan=this.data.assessment_preview;description='Preview · all four scenarios. Select a model to use its saved scenarios.';}
    const status=node.querySelector('.bc-plan-source'),body=node.querySelector('tbody'),foot=node.querySelector('tfoot');
    body.replaceChildren();foot.replaceChildren();status.classList.toggle('bc-error',!!plan?.error);
    const count=this.settings.validation_episodes,allocation=plan?.allocations?.[String(count)];
    status.textContent=plan?.error?'Saved scenarios unavailable: '+plan.error:
      allocation?description:'Scenario allocation unavailable for this episode count.';
    if(!allocation)return;
    for(const family of plan.families){
      const row=element('tr');row.append(element('td','',labels[family]||family),element('td','',String(allocation[family])));body.append(row);
    }
    const total=element('tr');total.append(element('th','','Total per policy'),element('th','',String(count)));foot.append(total);
  }
  renderMatrix(result){
    const limits=result?.limits||{};
    const rows=[['Safety violations','safety','0'],
      ['Unique coverage','unique_coverage_fraction',`> ${(limits.minimum_coverage??.95)*100}%`],
      ['Standoff MAE','standoff_mae_m',`≤ ${number(limits.maximum_standoff_mae_m??1,2)} m`],
      ['Pointing error (95th percentile)','p95_pointing_error_deg',`≤ ${number(limits.maximum_pointing_p95_deg??2,2)}°`],
      ['Hover / Continue','hover_continue','All requested cycles complete'],
      ['Abort / Return','abort_return','All requested cycles complete'],
      ['Translation effort','translation_effort_ns','Compare · N·s']];
    const details=[['Abort response','abort_response_time_s',`≤ ${number(limits.maximum_abort_seconds??180,2)} s`],
      ['Hover settle time','hover_settle',`≤ ${number(limits.maximum_hover_settle_seconds??120,2)} s`],
      ['Hover terminal hold','hover_hold',`≥ ${number(limits.hover_hold_seconds??5,2)} s`]];
    const valueFor=(episodes,key)=>{
      if(!episodes.length)return '—';
      const group=key.startsWith('hover_')?'hover_continue':key==='abort_response_time_s'?'abort_return':null;
      if(['hover_continue','abort_return'].includes(key)){
        const states=episodes.map(episode=>episode.maneuver_outcomes?.[key]?.status||'unknown');
        if(states.includes('fail'))return 'Fail';
        if(states.includes('unknown'))return 'Not recorded';
        return states.includes('pass')?'Pass':'N/A';
      }
      if(group&&episodes.every(episode=>episode.maneuver_outcomes?.[group]?.status==='not_applicable'))return 'N/A';
      const raw=key==='hover_settle'||key==='hover_hold'?
        episodes.flatMap(episode=>(episode.hover_segments||[]).map(segment=>key==='hover_settle'?segment.settle_s:segment.stable_s)):
        episodes.map(episode=>key==='translation_effort_ns'?episode.translation_impulse_ns:
          key==='unique_coverage_fraction'?(episode.qualification_coverage??episode.summary?.[key]):
          key in (episode.constraints||{})?episode.constraints[key]:episode.summary?.[key]);
      if(key==='hover_settle'&&raw.some(value=>value==null))return 'Not settled';
      const values=raw.filter(value=>typeof value==='number'&&Number.isFinite(value));
      if(!values.length||key==='translation_effort_ns'&&values.length!==episodes.length)return 'Not recorded';
      const value=key==='translation_effort_ns'?values.reduce((sum,value)=>sum+value,0):
        ['unique_coverage_fraction','hover_hold'].includes(key)?Math.min(...values):Math.max(...values);
      const suffix=key==='unique_coverage_fraction'?'%':key==='translation_effort_ns'?' N·s':group?' s':'';
      return number(key==='unique_coverage_fraction'?value*100:value,key==='safety'?0:2)+suffix;
    };
    for(const [selector,metrics] of [['#bc-flight-metrics tbody',rows],['#bc-maneuver-details tbody',details]]){
      const body=this.$(selector);body.replaceChildren();
      for(const [label,key,criterion] of metrics){
        const row=element('tr');row.dataset.metric=key;
        const heading=element('td','',label);
        if(key==='p95_pointing_error_deg')heading.title='95th percentile of control-step pointing errors; largest episode value.';
        row.append(heading);
        for(const policy of ['teacher','bc']){
          const value=valueFor(result?.reports?.[policy]?.episodes||[],key);
          row.append(element('td',value==='Pass'?'bc-pass':value==='Fail'?'bc-error':'',value));
        }
        row.append(element('td','bc-muted',criterion));body.append(row);
      }
    }
  }
}
