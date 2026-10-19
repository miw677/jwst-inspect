// BC workflow presentation and requests. Physical rules, qualification and training remain in Python.
import {TelemetryChart} from './charts.js';
import {deliveryDetails} from './handoff_view.js';

const stages=['optimize','collect','train','dagger','validate'];
const titles=['Optimize parameters','Collect demonstrations','Train model','Improve with DAgger','Validate flight'];
const descriptions=['Search and qualify a Scripted teacher','Collect varied flights with a fixed teacher',
  'Train one model or search configurations','Collect teacher labels on BC flights, then retrain','Select by flight, then test on unseen seeds'];
const labels={nominal:'Inspection',hover:'Hover / Continue',abort_return:'Abort / Return',combined:'Combined'};
const terminal=new Set(['completed','failed','cancelled','interrupted','rejected']);
const palette=['#91cd21','#65a9ff','#e4ae65'];
const settingsKey='jwst-bc-workbench-v14';
const draftKey='jwst-bc-sources-v1';
const historyKey='jwst-bc-stage-history-v1';
const taskKey=task=>task?.history_id||task?.id||'';
const element=(tag,cls,text)=>{const n=document.createElement(tag);n.className=cls||'';if(text!==undefined)n.textContent=text;return n;};
const number=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
// Store angular limits in rad/s; show the same deg/s units as the shared flight controls.
const parameterScale=name=>name==='angular_velocity_limit_radps'?180/Math.PI:1;
const roundedParameters=new Set(['max_thrust_n','max_torque_nm','velocity_limit_mps','angular_velocity_limit_radps']);
const parameterText=(name,value)=>Number.isFinite(value)?
  (roundedParameters.has(name)?value.toFixed(2):String(Number(value.toPrecision(7)))):'—';
const modelLabel=artifact=>artifact.kind==='model'
  ?`${artifact.label} · ${{train:'Training',dagger:'DAgger',validate:'Flight selection',legacy:'Saved model'}[artifact.source_kind]||'Saved model'} · ${{qualified:'Flight qualified',failed:'Flight validation failed',unvalidated:'Not flight validated'}[artifact.validation_status]||'Validation unknown'}`
  :artifact.label;
const daggerSamples=progress=>(progress?.round_results||[]).reduce((total,round)=>total+(round.new_samples||0),0);
const episodeSettings={collect:'episodes',dagger:'dagger_episodes',validate:'validation_episodes'};
const episodePlanIds={collect:'bc-collection-plan',dagger:'bc-dagger-plan',validate:'bc-assessment-plan'};

// Migrate only the next-run form. Saved task requests always retain their original backend and identity.
export function newLearningDraft(defaults,saved={}){
  return {...defaults,...saved,flight_backend:'gpu_batch',u2_handoff:false,continue_from:'',continue_from_sha256:''};
}

// Show the backend's committed progress without guessing which checkpoint its loader can recover.
export function recoveryLines(recovery){
  if(!recovery)return ['Saved progress is not available for this record.'];
  const lines=[];
  if(recovery.completed_stages?.length)lines.push('Completed steps: '+recovery.completed_stages.map(
    stage=>titles[stages.indexOf(stage)]||stage).join(', '));
  if(recovery.stage)lines.push('Resume step: '+(titles[stages.indexOf(recovery.stage)]||recovery.stage));
  if(recovery.cases?.total)lines.push(`Committed flight cases: ${recovery.cases.completed} / ${recovery.cases.total}`);
  for(const saved of recovery.training||[]){
    const label=[saved.round!=null?`DAgger round ${saved.round}`:'',saved.trial!=null?`Trial ${saved.trial+1}`:'']
      .filter(Boolean).join(' · ')||'Training';
    const point=saved.saved_epoch!=null?`Saved epoch ${saved.saved_epoch}`:'No completed epoch saved';
    const current=saved.current_epoch!=null?` · Last reported epoch ${saved.current_epoch}`:'';
    const selected=saved.selected==='previous'?' · Previous valid checkpoint':saved.selected==='initialization'?' · Saved initialization':'';
    const time=saved.saved_at?` · ${new Date(saved.saved_at*1000).toLocaleString('en-US')}`:'';
    lines.push(`${label} · ${point}${current}${selected}${time}`);
  }
  if(recovery.restart_scope)lines.push(recovery.restart_scope);
  if(recovery.reason)lines.push(recovery.reason);
  return lines;
}

// Snap presentation values to the backend's permitted totals; scenario sampling stays in Python.
export function episodeCountValue(value,plan,previousPlan=null){
  const allowed=Object.keys(plan?.allocations||{}).map(Number).sort((a,b)=>a-b);
  if(!allowed.length)return null;
  let requested=Number.isFinite(value)?value:plan.default;
  if(previousPlan?.scenario_count&&previousPlan.scenario_count!==plan.scenario_count)
    requested=requested/previousPlan.scenario_count*plan.scenario_count;
  return allowed.reduce((best,total)=>Math.abs(total-requested)<Math.abs(best-requested)?total:best,allowed[0]);
}

// One presentation model for the stage cards and button-side monitors; all counts come from receipts.
export function stageMonitor(task,stage) {
  const current=task?.stage||task?.gpu_preparation?.stage||task?.stages?.[0];
  const done=task?.completed_stages?.includes(stage);
  const state=done?'completed':current===stage?task.state:
    task?.stages?.includes(stage)&&!terminal.has(task.state)?'waiting':'not_started';
  const names={not_started:'Not started',waiting:'Waiting for earlier steps',submitting:'Submitting…',
    queued:'Queued',starting:'Starting worker',preparing:'Preparing GPU resources',measuring:'Measuring GPU resources',running:'Running',
    cancelling:'Stopping…',cancelled:'Stopped',completed:'Completed',failed:'Failed',rejected:'Rejected',
    interrupted:'Interrupted',submission_unknown:'Submission needs checking'};
  const view={state,title:names[state]||state,lines:[],details:[],elapsed:null,error:null};
  if(current!==stage)return view;
  view.elapsed=task.elapsed_seconds??Math.max(0,Date.now()/1000-task.created_at);
  view.error=task.error||null;
  if(['submitting','queued','starting','preparing','measuring','cancelling','submission_unknown'].includes(state)) {
    view.lines=[{submitting:'Sending the job request.',queued:'Waiting for the allocated worker to start.',
      starting:'Loading this step in the allocated worker.',preparing:'Preparing resources for this step.',measuring:'Measuring the workload before this step starts.',
      cancelling:'Finishing checkpoint-safe work before the job stops. Committed progress is retained.',
      submission_unknown:'Check the job log before submitting again.'}[state]];
    return view;
  }
  const options=task.settings||{},flight=task.flight_activity;
  if(stage==='optimize') {
    const trials=task.optimize_progress?.trials||[];
    view.lines.push(`Parameter sets completed: ${trials.filter(t=>t.result).length} / ${options.trials??'—'}`);
    const pending=trials.filter(t=>!t.result);
    if(pending.length>1)view.lines.push(`Parameter sets running: ${pending.map(t=>t.index+1).join(', ')}`);
    if(flight?.label)view.lines.push(flight.label.startsWith('Parameter set ')?`${flight.label} / ${options.trials??'—'}`:flight.label);
  } else if(stage==='collect') {
    const saved=(task.collect_progress?.episodes||[]).filter(e=>e.qualified&&e.completed).length;
    view.lines.push(`Demonstrations saved: ${saved} / ${options.episodes??'—'}`);
    if(task.collection_progress?.state==='calibrating')view.lines.push('Measuring maneuver duration');
    else if(task.collection_progress?.round>1)view.lines.push('Collecting replacements for excluded demonstrations');
  } else if(stage==='train') {
    const search=task.automl_progress,finished=(search?.trials||[]).filter(t=>['completed','pruned','failed'].includes(t.state));
    if(options.training_automl!==false)view.lines.push(`Training trials completed: ${finished.length} / ${options.training_trials??'—'}`);
    else view.lines.push('Single training configuration');
    const active=search?.running_trials||[];
    const trainingLine=t=>`Trial ${t.index+1} · ${t.progress?`Epoch ${t.progress.epoch} / ${t.progress.epochs}`:'Starting'}`;
    if(active.length>1){view.lines.push(`${terminal.has(state)?'Last recorded trials':'Active trials'}: ${active.length}`);view.details=active.map(trainingLine);}
    else {
      const progress=active[0]?.progress||search?.current||task.train_progress;
      if(active.length)view.lines.push(trainingLine(active[0]));
      else if(progress)view.lines.push(`Epoch ${progress.epoch} / ${progress.epochs}`);
      if(Number.isFinite(progress?.best_validation_mse))view.lines.push(`Best validation loss: ${number(progress.best_validation_mse,6)}`);
      if(progress?.training_data_device)view.lines.push(`Training data: ${progress.training_data_device==='cuda'?'GPU resident':'CPU staging'} · Training: ${progress.device||'—'}`);
    }
  } else if(stage==='dagger') {
    const progress=task.dagger_progress;
    view.lines.push(`DAgger round: ${progress?.round??0} / ${progress?.rounds??options.dagger_rounds??'—'}`);
    if(progress?.phase)view.lines.push({collecting:'Collecting teacher labels on BC states',training:'Retraining on aggregated examples',completed:'Refined model saved'}[progress.phase]||progress.phase);
    if(progress)view.lines.push(`Teacher-labelled samples: ${daggerSamples(progress).toLocaleString('en-US')}`);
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
      return `${c.policy?({bc:'BC',teacher:'Teacher',original_bc:'Original BC'}[c.policy]||c.policy)+' · ':''}${labels[c.scenario]||c.scenario} · ${clock}`;
    };
    if(active.length>1){view.lines.push(`${terminal.has(state)?'Last recorded flights':'Active flights'}: ${active.length}`);view.details=active.map(caseLine);}
    else if(active.length)view.lines.push(caseLine(active[0]));
  }
  if(view.error)view.lines.push('Saved results are retained. Open the log for details.');
  return view;
}

export class BCWorkbench {
  constructor(root,{request,onFlight,isFlightActive,getHandoff,setHandoff}) {
    this.root=root;this.request=request;this.onFlight=onFlight;this.isFlightActive=isFlightActive;
    this.getHandoff=getHandoff;this.setHandoff=setHandoff;
    this.stage='optimize';this.enabled=false;this.busy=false;this.polling=false;this.pendingTask=null;
    this.cancelRequested=new Set();
    this.data={tasks:[],artifacts:[],can_launch:false};this.selections={};this.settings={};this.charts={};
    this.episodePlans={};this.episodeSources={};this.episodeAdjustments={};
    this.drafts={initialization:{mode:'scratch',model:'',path:''},artifacts:{}};
    this.recoveryChecks=new Map();this.recoveryChecking=new Set();this.historyFilters={};
    try{this.selections=JSON.parse(localStorage.getItem(historyKey)||'{}');}catch{}
    try{const saved=JSON.parse(localStorage.getItem(draftKey)||'{}');
      this.drafts={initialization:{...this.drafts.initialization,...saved.initialization},artifacts:saved.artifacts||{}};}catch{}
    this.node=element('section','bc-workbench');this.node.id='bc-workbench';this.node.hidden=true;
    root.querySelector('.ja-content').prepend(this.node);
    this.mission=root.querySelector('#ja-mission');this.missionAnchor=document.createComment('Shared flight workspace');
    this.mission.before(this.missionAnchor);
    this.flightHistory=root.querySelector('.ja-history');this.historyAnchor=document.createComment('Shared flight history');
    this.flightHistory.before(this.historyAnchor);
    this.navigation=[...root.querySelectorAll('.ja-nav-items button')];
    this.navigationLabels=this.navigation.map(n=>n.textContent);
    this.extraNavigation=element('button','','Validation');this.extraNavigation.type='button';
    this.extraNavigation.hidden=true;this.navigation.at(-1).after(this.extraNavigation);
    this.navigation.push(this.extraNavigation);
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
        <p>Five independent steps. DAgger is optional. Reuse saved results or run the remaining pipeline.</p></div>
        <span class="bc-badge">AUTOML · GROUND TRUTH</span></header>
      <div class="bc-toolbar"><div class="bc-pipeline"><label>Start at <select id="bc-start-at" aria-label="Pipeline starting step"></select></label>
          <label class="bc-check"><input type="checkbox" data-setting="dagger_enabled"> Include DAgger</label>
          <button class="bc-primary" data-action="all">Run remaining steps →</button>
          <button class="bc-secondary bc-cancel" data-action="cancel" disabled>Stop and keep progress</button></div>
          <div id="bc-active-status" role="status" aria-live="polite"></div></div>
      <div class="bc-execution"><span id="bc-execution-label">GPU batch flights · CUDA training</span>
        <label class="bc-field">Environments per batch<input type="number" min="1" max="256" data-setting="batch_environments"></label>
      </div>
      <details class="bc-artifacts"><summary>Advanced execution and checkpoints</summary><div class="bc-fields">
        <label class="bc-field">Training data<select data-setting="training_data_device"><option value="auto">Automatic</option><option value="cpu">CPU staging</option><option value="cuda">GPU resident</option></select></label>
        <label class="bc-field">Save every N completed epochs<input type="number" min="1" max="100" data-setting="checkpoint_every"></label>
      </div></details>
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
      panel.innerHTML=`<div class="bc-stage-layout"><div class="bc-configuration"><div class="bc-card-head"><h3>${titles[i]}</h3></div><p class="bc-muted">${descriptions[i]}.</p><div class="bc-fields"></div><button class="bc-primary bc-launch" data-action="${stage}">${titles[i]} →</button><p class="bc-job-note">Saves a new result. Previous results stay available.</p></div><div class="bc-results"><div class="bc-result-heading"><h3>${['Search performance','Demonstration dataset','Learning curves','DAgger progress','Flight qualification'][i]}</h3><span class="bc-result-state">Not started</span></div><div class="bc-stat-grid"></div><div class="bc-progress"><span></span></div><div class="bc-progress-label">Waiting for a run</div><div class="bc-result-body"></div></div></div>`;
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
      const resume=element('button','bc-secondary','Resume saved run');resume.dataset.action='resume';
      resume.dataset.resumeStage=stage;resume.disabled=true;
      const filter=element('label','bc-check');const check=document.createElement('input');
      check.type='checkbox';check.dataset.recoverableStage=stage;filter.append(check,document.createTextNode('Recoverable only'));
      history.append(element('span','bc-muted','History'),select,filter,log,resume);
      const results=panel.querySelector('.bc-results');results.prepend(history);
      const saved=element('p','bc-muted bc-path');saved.dataset.resultPath=stage;history.after(saved);
      const recovery=element('details','bc-recovery');recovery.dataset.recoveryStage=stage;
      recovery.append(element('summary','','Saved progress'),element('div','bc-recovery-lines'));
      const recheck=element('button','bc-link','Check saved progress');recheck.dataset.action='recovery-check';
      recheck.dataset.resumeStage=stage;recovery.append(recheck);
      saved.after(recovery);
      const delivery=element('div','bc-muted');delivery.dataset.deliveryPackages=stage;saved.after(delivery);
      const launch=panel.querySelector('.bc-launch');launch.dataset.label=launch.textContent;
      const cancel=element('button','bc-secondary bc-cancel','Stop and keep progress');
      cancel.dataset.action='cancel';cancel.dataset.cancelStage=stage;cancel.disabled=true;launch.after(cancel);
      const monitor=element('section','bc-job-monitor');monitor.setAttribute('aria-label',`${titles[i]} job progress`);
      monitor.innerHTML='<strong class="bc-monitor-state" role="status" aria-live="polite">Not started</strong><div class="bc-monitor-lines"></div><p class="bc-monitor-elapsed"></p><p class="bc-monitor-error" role="alert" hidden></p><details class="bc-monitor-details" hidden><summary>Details</summary><ul></ul></details><button class="bc-link" data-action="log" data-monitor-log disabled>View log</button>';
      cancel.after(monitor);
    });
    this.addSelect('optimize','scene','Run scene',[['jwst','JWST · Group 1'],['roman','Roman · Group 1'],['solar','Solar · Group 1'],['simple','Simple']]);
    const dynamics=element('label','bc-solar-dynamics');dynamics.hidden=true;
    dynamics.innerHTML='<input type="checkbox" data-setting="solar_dynamics"> <span id="bc-solar-dynamics-label">Solar orbital dynamics</span>';
    this.fields('optimize').append(dynamics);
    const scenarioSection=element('div','bc-scenario-settings'),scenarioHeading=element('div','bc-scenario-heading');
    const scenarioTitle=element('span','','Mission scenarios');scenarioTitle.id='bc-scenarios-title';
    scenarioHeading.append(scenarioTitle);this.addScenarioHelp(scenarioHeading);
    const scenarios=element('fieldset','bc-scenarios');scenarios.setAttribute('aria-labelledby',scenarioTitle.id);
    Object.entries(labels).forEach(([value,label])=>{const n=element('label','bc-scenario');const c=document.createElement('input');c.type='checkbox';c.dataset.scenario=value;c.checked=true;n.append(c,document.createTextNode(label));scenarios.append(n);});
    scenarioSection.append(scenarioHeading,scenarios);this.fields('optimize').append(scenarioSection);
    this.fields('optimize').append(element('p','bc-muted','Each selected scenario is one independent flight per parameter set. All sets reuse the same initial states and schedule.'));
    const teacherValidation=element('p','bc-muted');teacherValidation.id='bc-teacher-validation-plan';
    this.fields('optimize').append(teacherValidation);
    this.addSlider('optimize','trials','Parameter sets to test',1,500,1,'sets');
    this.addSlider('optimize','search_batch_size','Parameter batch size',1,8,1,'sets');
    const searchNote=element('p','bc-muted','1 proposes one parameter set at a time; its flights still use GPU batching. 2–8 proposes several sets together.');
    const searchAdvanced=element('details','bc-artifacts');searchAdvanced.append(element('summary','','Advanced search'),
      this.$('[data-setting="search_batch_size"]').closest('label'),searchNote);this.fields('optimize').append(searchAdvanced);
    this.fields('optimize').append(element('div','bc-inherit-card','One set contains every searched parameter and flies all selected scenarios. One set tests the starting values; larger totals compare AutoML proposals.'));
    this.addSlider('optimize','steps','Steps per episode',6000,24000,1000,'steps');
    this.fields('optimize').append(element('p','bc-muted','Base steps per episode. Actual maneuver steps are added automatically.'));
    this.fields('optimize').append(element('p','bc-muted bc-schedule-note'));
    this.addNumber('optimize','seed','Experiment seed');
    this.addArtifact('collect','teacher','Teacher source');
    this.fields('collect').append(element('div','bc-inherit-card','Inherits the teacher’s scene, validated scenarios and saved parameters. Episodes are balanced across those scenarios.'));
    this.addSlider('collect','episodes','Demonstration episodes',3,100,1,'episodes');
    const collectionTable=element('section','bc-scenario-plan');collectionTable.id='bc-collection-plan';
    collectionTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.addHelp(collectionTable.querySelector('.bc-scenario-heading'),'Demonstration scenario details',
      '<h4>Demonstration maneuvers</h4><p>Inspection: no maneuvers.</p><p>Hover: 1–3 cycles.</p><p>Abort / Return: 1–2 cycles.</p><p>Combined: 1–2 of each in varied order.</p>');
    this.fields('collect').append(collectionTable);
    this.addArtifact('train','dataset','Dataset source');
    this.addCheck('train','training_automl','Search training configurations with AutoML');
    this.addSlider('train','training_trials','Training trials',1,100,1,'models');
    this.addSlider('train','shortlist','Candidates for flight selection',1,10,1,'models');
    this.addSlider('train','epochs','Maximum epochs',1,500,1,'epochs');
    const trainingNote=element('div','bc-inherit-card');trainingNote.id='bc-training-mode-note';this.fields('train').append(trainingNote);
    const initialization=element('details','bc-artifacts');initialization.id='bc-initialization';
    initialization.innerHTML='<summary>Advanced single-model initialization</summary><p class="bc-muted" id="bc-initialization-note">Creates a new single-model experiment. To continue an interrupted AutoML search, select its History record and use Resume.</p><label class="bc-field">Start model<select data-initialization="mode"><option value="scratch">Train from scratch</option><option value="model">Use a saved model</option><option value="path">Use an existing model path</option></select></label><label class="bc-field" data-initialization-field="model" hidden>Saved model<select data-initialization="model"></select></label><label class="bc-field" data-initialization-field="path" hidden>Model directory or policy file<input type="text" data-initialization="path" placeholder="Existing model path"></label>';
    this.fields('train').append(initialization);
    this.addArtifact('dagger','model','Starting BC model');
    this.addCheck('dagger','dagger_enabled','Include DAgger in remaining steps');
    this.addSlider('dagger','dagger_rounds','DAgger rounds',1,10,1,'rounds');
    this.addSlider('dagger','dagger_episodes','Episodes per round',1,100,1,'episodes');
    this.addSlider('dagger','dagger_epochs','Maximum epochs per round',1,500,1,'epochs');
    this.fields('dagger').append(element('div','bc-inherit-card','Uses the selected model’s teacher and dataset. Each round collects teacher labels on states visited by BC and retrains on the combined examples. Start this step directly to run DAgger even when the pipeline switch is off.'));
    const daggerTable=element('section','bc-scenario-plan');daggerTable.id='bc-dagger-plan';
    daggerTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation per round</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes per round</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.fields('dagger').append(daggerTable);
    this.addArtifact('validate','model','BC model source');
    this.addSlider('validate','validation_episodes','Assessment episodes',1,100,1,'per policy / batch');
    const allocationTable=element('section','bc-scenario-plan');allocationTable.id='bc-assessment-plan';
    allocationTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes per policy</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.addHelp(allocationTable.querySelector('.bc-scenario-heading'),'Flight assessment details',
      '<h4>Flight assessment</h4><p>Each candidate and the teacher fly the same scenarios. The selected model then runs a separate final test on new seeds. Counts are per policy, per batch.</p>');
    this.fields('validate').append(allocationTable);
    const pipelinePlan=element('p','bc-muted');pipelinePlan.id='bc-pipeline-plan';
    this.$('.bc-toolbar').after(pipelinePlan);
    const live=element('button','bc-secondary');live.dataset.action='live';live.textContent='Open BC live flight ↗';this.fields('validate').append(live);
    const handoff=element('label','bc-check');handoff.innerHTML='<input type="checkbox" id="bc-u2-handoff"> Export U2 during live flight';
    this.fields('validate').append(handoff);
    const compatibility=element('details','bc-artifacts');compatibility.id='bc-cpu-compatibility';
    compatibility.innerHTML='<summary>Advanced CPU compatibility check</summary><p class="bc-muted">Check the selected saved model on CPU physics in a separate job.</p><button class="bc-secondary" data-action="compatibility">Check selected model on CPU</button><p class="bc-muted" id="bc-compatibility-status">Not checked</p><button class="bc-link" data-action="compatibility-result" hidden>View compatibility result</button>';
    this.panel('validate').querySelector('.bc-result-body').append(compatibility);
    const allocation=this.root.querySelector('#ja-gpu-resources').cloneNode(true);allocation.removeAttribute('id');
    allocation.querySelectorAll('[id]').forEach(n=>n.removeAttribute('id'));
    allocation.querySelector('.ja-gpu-default').textContent='Default: automatic';
    this.$('.bc-toolbar').after(allocation);
    this.stats('optimize',[['Completed sets','0'],['Feasible candidates','—'],['Best evaluation','—']]);
    this.stats('collect',[['Recorded episodes','0'],['Saved demonstrations','0'],['Training samples','0']]);
    this.stats('train',[['Epoch','—'],['Validation loss','—'],['Best epoch','—']]);
    this.stats('dagger',[['Round','—'],['Phase','—'],['Labelled samples','—']]);
    this.stats('validate',[['Paired scenarios','—'],['BC qualified','—'],['Teacher qualified','—']]);
    this.addChart('optimize','search','Evaluation value','Qualified candidates only · lower is better · baseline = 1.00','set');
    this.addEvaluationHelp();
    this.addChart('train','loss','Action prediction error','Training / Validation · lower is better','epoch',1e-8);
    for(const stage of ['optimize','train','validate']){
      const results=element('div','bc-ranking');results.id=`bc-ranking-${stage}`;
      this.panel(stage).querySelector('.bc-result-body').append(results);
    }
    const quotas=element('div','bc-quota');this.panel('collect').querySelector('.bc-results').append(quotas);
    this.panel('dagger').querySelector('.bc-result-body').innerHTML='<div class="bc-dagger-status bc-inherit-card">DAgger results appear after a round starts.</div><p class="bc-dagger-model bc-path"></p><p class="bc-muted">A refined model still needs Stage 5 flight validation.</p>';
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
    this.flightNotice=element('p','bc-muted');slot.append(this.flightNotice);
    this.returnToFlight=element('button','bc-secondary');this.returnToFlight.type='button';slot.append(this.returnToFlight);
    this.returnToFlight.addEventListener('click',()=>this.root.querySelector(`[data-policy="${this.otherFlightPolicy}"]`)?.click());
    this.renderMatrix(null);
  }

  $(selector){return this.node.querySelector(selector);}
  panel(stage){return this.$(`[data-stage="${stage}"]`);}
  fields(stage){return this.panel(stage).querySelector('.bc-fields');}
  addNumber(stage,key,label){const n=element('label','bc-field',label);const input=document.createElement('input');input.type='number';input.dataset.setting=key;n.append(input);this.fields(stage).append(n);}
  addSelect(stage,key,label,choices){const n=element('label','bc-field',label);const input=document.createElement('select');input.dataset.setting=key;choices.forEach(([v,l])=>input.append(new Option(l,v)));n.append(input);this.fields(stage).append(n);}
  addArtifact(stage,kind,label){const n=element('label','bc-field',label);const select=document.createElement('select');select.dataset.artifact=kind;select.dataset.artifactStage=stage;select.append(new Option('Use latest available result',''));n.append(select);this.fields(stage).append(n);}
  addCheck(stage,key,label){const n=element('label','bc-check');const input=document.createElement('input');input.type='checkbox';input.dataset.setting=key;n.append(input,document.createTextNode(label));this.fields(stage).append(n);}
  addSlider(stage,key,label,min,max,step,unit,log=false) {
    const n=element('label','bc-field bc-slider');n.innerHTML=`<span>${label}</span><span class="bc-number-wrap"><input type="number" aria-label="${label} value" data-setting="${key}" step="${log?'any':step}" min="${log?10**min:min}" max="${log?10**max:max}"><small>${unit}</small></span><input type="range" aria-label="${label}" data-range="${key}" min="${min}" max="${max}" step="${step}" data-log="${log}">`;
    this.fields(stage).append(n);
  }
  stats(stage,items){const container=this.panel(stage).querySelector('.bc-stat-grid');items.forEach(([label,value])=>{const n=element('div','bc-stat');n.append(element('span','',label),element('strong','',value));container.append(n);});}
  addChart(stage,key,title,subtitle,xUnit,minimumHigh=1,parent=null){const card=element('article','bc-chart');card.append(element('h4','',title),element('p','bc-muted',subtitle));const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.id='bc-chart-'+key;svg.setAttribute('role','img');svg.setAttribute('aria-label',title);card.append(svg);(parent||this.panel(stage).querySelector('.bc-result-body')).append(card);this.charts[key]=new TelemetryChart(svg,'bc',{xUnit,minimumHigh,emptyLabel:'No recorded results yet'});this.charts[key].render([]);}

  setPolicy(policy,flight=null) {
    const enabled=policy==='bc',matches=flight?.config?.controller==='bc';
    this.mission.hidden=enabled&&!matches;
    for(const id of ['ja-imaging','ja-recording'])this.root.querySelector('#'+id).hidden=enabled&&!matches;
    this.flightNotice.hidden=matches;
    const other=flight&&!matches?flight.config.controller:null;
    this.otherFlightPolicy=other;this.returnToFlight.hidden=!other;
    this.flightNotice.textContent=other?`The selected ${other.toUpperCase()} flight is shown in its own workspace. Its records are not BC results.`:'No saved BC flight selected. Choose a saved run or open a BC live flight.';
    this.returnToFlight.textContent=other?`Return to ${other.toUpperCase()} flight`:'';
    for(const id of ['ja-play','ja-abort','ja-hover'])this.root.querySelector('#'+id).closest('.ja-section-actions').hidden=enabled&&!matches;
    this.root.querySelector('.ja-close-session').hidden=enabled&&!matches;
    if(enabled===this.enabled)return;this.enabled=enabled;this.node.hidden=!enabled;
    this.root.classList.toggle('ja-bc-mode',enabled);
    this.extraNavigation.hidden=!enabled;
    this.navigation.forEach((n,i)=>n.textContent=enabled?['Optimize','Demonstrations','Training','DAgger','Validation'][i]:(this.navigationLabels[i]||''));
    this.root.querySelector('.ja-sidebar-title').textContent=enabled?'Learning configuration':'Run configuration';
    this.mission.querySelector('h2').textContent=enabled?'BC flight':'Inspection workspace';
    if(enabled){this.$('#bc-live-slot').append(this.flightHistory,this.mission);this.selectStage(this.stage);this.refresh();}
    else {this.historyAnchor.after(this.flightHistory);this.missionAnchor.after(this.mission);delete this.root.dataset.bcStage;}
  }
  selectStage(stage){if(!stages.includes(stage))return;this.stage=stage;this.root.dataset.bcStage=stage;this.node.querySelectorAll('[data-stage]').forEach(n=>n.hidden=n.dataset.stage!==stage);this.node.querySelectorAll('[data-step]').forEach(n=>{n.setAttribute('aria-current',n.dataset.step===stage?'step':'false');});this.navigation.forEach((n,i)=>n.dataset.bcActive=String(stages[i]===stage));this.$('#bc-start-at').value=stage;this.renderPipelinePlan();this.lock();this.renderMonitors();void this.verifyRecovery(stage);}
  persist(){try{localStorage.setItem(settingsKey,JSON.stringify(newLearningDraft({},this.settings)));
    localStorage.setItem(draftKey,JSON.stringify(this.drafts));}catch{} }
  formSettings(){return this.activeTask()?.settings||this.settings;}
  renderSettings(){
    // Running requests are read-only; keep the user's next-run draft and history selections intact.
    const settings=this.formSettings();
    const gpuDraft=settings.flight_backend==='gpu_batch';
    this.$('.bc-solar-dynamics').hidden=settings.scene!=='solar'||(gpuDraft&&!settings.solar_dynamics);
    this.$('#bc-solar-dynamics-label').textContent=gpuDraft&&settings.solar_dynamics
      ?'Saved Solar dynamics is unsupported for GPU batch flights. Uncheck to start a new run.'
      :'Solar orbital dynamics';
    this.node.querySelectorAll('[data-setting]').forEach(n=>{
      const value=settings[n.dataset.setting];
      if(n.type==='checkbox')n.checked=!!value;else n.value=value??'';
    });
    this.node.querySelectorAll('[data-range]').forEach(n=>{
      const value=settings[n.dataset.range];n.value=n.dataset.log==='true'?Math.log10(value):value;
    });
    this.node.querySelectorAll('[data-scenario]').forEach(n=>n.checked=settings.scenarios?.includes(n.dataset.scenario));
    const execution=this.$('#bc-execution-label');
    if(execution)execution.textContent=settings.flight_backend==='process'
      ?'CPU physics flights · recorded job settings':'GPU batch flights · CUDA training';
  }
  applySettings(settings){
    this.settings={training_automl:true,dagger_enabled:false,dagger_rounds:1,dagger_episodes:4,
      dagger_epochs:100,...newLearningDraft({},structuredClone(settings))};
    this.episodePlans={};this.episodeSources={};this.episodeAdjustments={};
    this.settings.parameter_space={};this.settings.training_space={};this.settings.patience=15;
    this.settings.collection_rounds=3;delete this.settings.startup_trials;
    this.renderSettings();
    this.renderOptimization();this.renderTraining();this.renderInitialization();this.renderSchedule();this.renderEpisodePlans();this.lock();
  }
  input(event){
    const n=event.target;
    if(n.id==='bc-u2-handoff'){this.setHandoff(n.checked);return;}
    if(n.dataset.initialization){
      this.drafts.initialization[n.dataset.initialization]=n.value;
      this.persist();this.renderInitialization();this.lock();return;
    }
    if(n.dataset.range){
      const value=n.dataset.log==='true'?10**Number(n.value):Number(n.value);
      this.settings[n.dataset.range]=Number(value.toPrecision(6));
      this.$(`[data-setting="${n.dataset.range}"]`).value=this.settings[n.dataset.range];
    }else if(n.dataset.setting){
      this.settings[n.dataset.setting]=n.type==='checkbox'?n.checked:n.type==='number'?Number(n.value):n.value;
      this.node.querySelectorAll(`[data-setting="${n.dataset.setting}"]`).forEach(other=>{
        if(other!==n){if(other.type==='checkbox')other.checked=!!this.settings[n.dataset.setting];else other.value=this.settings[n.dataset.setting];}
      });
      const r=this.$(`[data-range="${n.dataset.setting}"]`);
      if(r)r.value=r.dataset.log==='true'?Math.log10(Number(n.value)):n.value;
    }else if(n.dataset.scenario){
      this.settings.scenarios=[...this.node.querySelectorAll('[data-scenario]:checked')].map(n=>n.dataset.scenario);
    }else return;
    if(n.dataset.setting==='scene'){
      if(this.settings.scene!=='solar')this.settings.solar_dynamics=false;
      this.settings.parameter_space={};this.renderOptimization();
    }
    if(['scene','solar_dynamics'].includes(n.dataset.setting))this.renderSettings();
    const key=n.dataset.setting||n.dataset.range;
    if(n.dataset.scenario||Object.values(episodeSettings).includes(key)){
      this.episodeAdjustments[key]='';
      this.renderEpisodePlans(n.type==='number'?key:null);this.lock();
    }
    this.persist();
    if(['wall_time_override','training_automl','dagger_enabled'].includes(n.dataset.setting)){this.renderTraining();this.renderInitialization();this.lock();}
    if(key==='trials')this.render();
    if(n.dataset.setting==='steps'||n.dataset.range==='steps')this.renderSchedule();
    if(['dagger_rounds','dagger_enabled','dagger_epochs','epochs'].includes(key))this.renderPipelinePlan();
  }
  change(event){
    const n=event.target;
    if(n.dataset.history){this.selections[n.dataset.history]=n.value;this.persistHistory();this.$('#bc-worker-log').hidden=true;this.render();void this.verifyRecovery(n.dataset.history);}
    if(n.dataset.recoverableStage){
      const stage=n.dataset.recoverableStage;this.historyFilters[stage]=n.checked;
      if(n.checked&&!this.recovery(this.task(stage))?.available){
        const task=this.data.tasks.find(t=>t.stages?.includes(stage)&&this.recovery(t)?.available);
        this.selections[stage]=taskKey(task);
      }
      this.render();void this.verifyRecovery(stage);
    }
    if(n.id==='bc-start-at')this.selectStage(n.value);
    if(n.dataset.artifact==='teacher')this.renderTeacher();
    if(n.dataset.artifact==='model')this.renderTraining();
    if(n.dataset.artifact||Object.values(episodeSettings).includes(n.dataset.setting)){
      if(n.dataset.artifact&&this.drafts)this.drafts.artifacts[n.dataset.artifactStage+':'+n.dataset.artifact]=n.value;
      this.renderEpisodePlans();this.persist();this.lock();
      if(n.dataset.artifact==='model')this.renderCompatibility();
    }
  }
  async click(event){const n=event.target.closest('button');if(!n||n.disabled)return;if(n.dataset.step){this.selectStage(n.dataset.step);return;}const a=n.dataset.action;if(!a)return;
    if(a==='reset'){this.drafts={initialization:{mode:'scratch',model:'',path:''},artifacts:{}};this.applySettings(this.defaults);this.persist();this.message('Learning settings restored. Saved results are unchanged.');return;}
    if(a==='export'){const settings={...newLearningDraft({},this.settings),...this.continuationSettings(this.stage)};const blob=new Blob([JSON.stringify(settings,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='bc_workflow_settings.json';link.click();URL.revokeObjectURL(url);return;}
    if(a==='compatibility-result'){this.selections.validate=n.dataset.taskId;this.persistHistory();this.render();return;}
    if(a==='recovery-check'){void this.verifyRecovery(n.dataset.resumeStage,true);return;}
    const launching=stages.includes(a)||a==='all',cancelTask=a==='cancel'?this.activeTask():null;
    if(launching){const stage=a==='all'?this.$('#bc-start-at').value:a;
      const planned=a==='all'?stages.slice(stages.indexOf(stage)).filter(step=>step!=='dagger'||this.settings.dagger_enabled||stage==='dagger'):[stage];
      this.pendingTask={state:'submitting',stage,stages:planned,created_at:Date.now()/1000};}
    if(cancelTask)this.cancelRequested.add(cancelTask.id);
    this.busy=true;this.lock();this.renderMonitors();try{
      if(a==='import'){await this.request('/api/learning/import',{kind:this.$('#bc-import-kind').value,path:this.$('#bc-import-path').value.trim()});this.message('Result imported. It is available in the source selectors.');}
      else if(a==='cancel'){if(!cancelTask)throw Error('No active learning job.');await this.request('/api/learning/cancel',{id:taskKey(cancelTask)});this.message('Stop requested. Committed progress is retained; unfinished work may be repeated on Resume.');}
      else if(a==='resume'){
        const task=this.task(n.dataset.resumeStage);if(!task)throw Error('Choose a saved run.');
        const value=await this.request('/api/learning/resume',{id:taskKey(task)});
        for(const stage of value.stages)this.selections[stage]=taskKey(value);
        this.persistHistory();this.message('Resuming saved work with its original settings.');
      }
      else if(a==='compatibility'){
        const model=this.inputs('validate').model;if(!model)throw Error('Choose a saved model first.');
        const settings=Object.fromEntries(['gpu_slices','wall_minutes','wall_time_override','validation_episodes']
          .filter(key=>this.settings[key]!==undefined).map(key=>[key,this.settings[key]]));
        const value=await this.request('/api/learning/compatibility',{inputs:{model},settings});
        this.data.tasks=[value,...this.data.tasks.filter(t=>taskKey(t)!==taskKey(value))];
        this.message('CPU compatibility check submitted. Its result is saved separately.');
      }
      else if(a==='log'){const id=n.dataset.taskId||taskKey(this.task());if(!id)throw Error('No job log is available.');const result=await this.request(`/api/learning/${id}/log`);this.$('#bc-worker-log').textContent=result.text;this.$('#bc-worker-log').hidden=false;this.$('#bc-worker-log').scrollIntoView({behavior:'smooth',block:'center'});}
      else if(a==='live'){const path=this.inputs('validate').model;if(!path)throw Error('Choose a trained model or import its result directory.');this.onFlight(await this.request('/api/learning/playback',{path,u2_handoff:this.getHandoff()}));this.mission.scrollIntoView({behavior:'smooth'});}
      else{const stage=a==='all'?this.$('#bc-start-at').value:a;
        const pipeline=a==='all'||stage==='optimize'?this.pipelinePlan(stage,a==='all'):null;
        if(pipeline?.error)throw Error(pipeline.error);
        const settings={...newLearningDraft({},pipeline?.settings||this.settings),...this.continuationSettings(stage,true)};
        const value=await this.request('/api/learning',{stage,run_all:a==='all',
          settings,inputs:this.inputs(stage)});
        for(const step of value.stages)this.selections[step]=taskKey(value);
        this.persistHistory();this.data.tasks=[value,...this.data.tasks.filter(t=>taskKey(t)!==taskKey(value))];
        if(stage==='train'&&this.settings.training_automl===false){
          this.drafts.initialization={mode:'scratch',model:'',path:''};this.renderInitialization();this.persist();
        }
        this.pendingTask=null;this.message('Job submitted. Live status appears below the controls.');}
    }catch(error){if(cancelTask)this.cancelRequested.delete(cancelTask.id);if(launching)this.pendingTask={...this.pendingTask,state:'failed',error:error.message,elapsed_seconds:0};this.message(error.message,true);}finally{this.busy=false;await this.refresh();this.lock();this.renderMonitors();}}
  inputs(stage=this.stage){
    if(stage==='optimize')return {};
    const modelStage=stage==='dagger'?'dagger':'validate';
    const inputs=Object.fromEntries([...this.node.querySelectorAll('[data-artifact]')]
      .filter(n=>n.dataset.artifact!=='model'||n.dataset.artifactStage===modelStage)
      .map(n=>[n.dataset.artifact,n.value||this.data.artifacts.find(a=>a.kind===n.dataset.artifact)?.path||''])
      .filter(([,path])=>path));
    // A model's recorded teacher takes precedence over an unrelated collection picker.
    if(stage==='dagger'||stage==='validate'&&this.data.assessment_plans?.[inputs.model]?.teacher_path)
      return inputs.model?{model:inputs.model}:{};
    if(stage==='validate')delete inputs.dataset;
    return inputs;
  }
  continuationSettings(stage,required=false){
    const draft=this.drafts?.initialization||{},mode=draft.mode;
    const path=stage==='train'&&this.settings.training_automl===false&&['model','path'].includes(mode)
      ?String(draft[mode]||'').trim():'';
    if(required&&stage==='train'&&this.settings.training_automl===false&&['model','path'].includes(mode)&&!path)
      throw Error('Choose the model used to initialize this new experiment, or select Train from scratch.');
    return {continue_from:path,continue_from_sha256:''};
  }
  renderInitialization(){
    const draft=this.drafts?.initialization;if(!draft)return;
    const automatic=this.formSettings().training_automl!==false;
    const models=this.data.artifacts.filter(a=>a.kind==='model'),select=this.$('[data-initialization="model"]');
    select.replaceChildren(new Option('Choose a saved model',''),...models.map(a=>new Option(modelLabel(a)+' · '+a.path,a.path)));
    if(draft.model&&!models.some(a=>a.path===draft.model))select.append(new Option('Saved model unavailable · '+draft.model,draft.model));
    this.node.querySelectorAll('[data-initialization]').forEach(n=>n.value=draft[n.dataset.initialization]||'');
    this.node.querySelectorAll('[data-initialization-field]').forEach(n=>n.hidden=n.dataset.initializationField!==draft.mode);
    this.$('#bc-initialization-note').textContent=automatic
      ?'AutoML starts a new search. To continue a saved search, select its History record and use Resume. Turn off AutoML to initialize a new single-model experiment.'
      :'Creates a new experiment with a fresh optimizer. Model compatibility is checked before submission. Use History → Resume to continue an existing task.';
  }
  renderCompatibility(){
    const model=this.inputs('validate').model,node=this.$('#bc-compatibility-status');
    if(!node)return;
    const task=this.data.tasks.find(task=>task.purpose==='cpu_compatibility'&&
      (task.inputs?.model?.path||task.inputs?.model)===model);
    node.textContent=!model?'Choose a saved model.':task
      ?`${stageMonitor(task,'validate').title} · ${new Date(task.created_at*1000).toLocaleString('en-US')}`:'Not checked';
    const button=this.$('[data-action="compatibility-result"]');button.hidden=!task;button.dataset.taskId=taskKey(task);
  }
  persistHistory(){try{localStorage.setItem(historyKey,JSON.stringify(this.selections));}catch{} }
  recovery(task){
    if(!task)return null;
    const checked=this.recoveryChecks?.get(taskKey(task));
    return checked?.state===task.state&&checked.signature===JSON.stringify(task.recovery)?checked.result:task.recovery;
  }
  async verifyRecovery(stage,force=false){
    const task=this.task(stage),id=taskKey(task),recovery=this.recovery(task);
    if(!task||(!force&&(!recovery?.available||recovery.verified))||this.recoveryChecking?.has(id))return;
    this.recoveryChecking.add(id);this.lock();
    try{
      const result=await this.request('/api/learning/recovery',{id});
      this.recoveryChecks.set(id,{state:task.state,signature:JSON.stringify(task.recovery),result});
    }catch(error){
      this.recoveryChecks.set(id,{state:task.state,signature:JSON.stringify(task.recovery),
        result:{...recovery,available:false,verified:true,reason:error.message}});
    }finally{this.recoveryChecking.delete(id);this.renderHistories();this.lock();}
  }
  task(stage=this.stage){
    const available=this.data.tasks.filter(t=>t.stages?.includes(stage));
    const selected=this.selections[stage];
    return selected===undefined?available.find(t=>t.purpose!=='cpu_compatibility'):available.find(t=>taskKey(t)===selected);
  }
  renderHistories(){
    for(const stage of stages){
      const available=this.data.tasks.filter(t=>t.stages?.includes(stage)&&
        (!this.historyFilters[stage]||this.recovery(t)?.available));
      if(this.selections[stage]===undefined&&available.length)this.selections[stage]=taskKey(
        available.find(t=>t.purpose!=='cpu_compatibility'));
      const select=this.$(`[data-history="${stage}"]`),selected=this.selections[stage]||'';
      select.replaceChildren(new Option('Configured settings', ''),...available.map(task=>new Option(
        `${new Date(task.created_at*1000).toLocaleString('en-US')} · ${task.purpose==='cpu_compatibility'?'CPU compatibility':task.source||'Dashboard'} · ${stageMonitor(task,stage).title}${this.recovery(task)?.available?' · Recoverable':''}`,taskKey(task))));
      if(selected&&!available.some(t=>taskKey(t)===selected))select.append(new Option(
        this.task(stage)?'Selected record · not recoverable':'Saved record unavailable',selected));
      select.value=selected;
      const task=this.task(stage),log=this.$(`[data-history-log="${stage}"]`);
      log.dataset.taskId=taskKey(task);
      const recovery=this.$(`[data-recovery-stage="${stage}"]`);recovery.hidden=!task;
      recovery.querySelector('.bc-recovery-lines').replaceChildren(...recoveryLines(this.recovery(task))
        .map(line=>element('p','bc-muted',line)));
      recovery.querySelector('summary').textContent=this.recoveryChecking.has(taskKey(task))?'Checking saved progress…':'Saved progress';
      if(task&&terminal.has(task.state)&&task.state!=='completed')recovery.open=true;
      const path=this.$(`[data-result-path="${stage}"]`);
      const artifact={optimize:'teacher',collect:'dataset',train:'model',dagger:'model',validate:'model'}[stage];
      path.textContent=task?(task.stage_artifacts?.[stage]?.[artifact]?.path||task.artifacts?.[artifact]?.path||`${task.folder||task.directory}/${stage}`):
        selected?'The saved record could not be read. Check the history error or result directory.':'';
      const deliveryContainer=this.$(`[data-delivery-packages="${stage}"]`);
      const delivery=deliveryDetails(task?.handoff_packages,{stage,taskState:task?.state,
        open:deliveryContainer.querySelector('.ja-delivery-packages')?.open||false});
      deliveryContainer.replaceChildren(...(delivery?[delivery]:[]));
    }
    this.persistHistory();
  }
  activeTask(){return this.data.tasks?.find(t=>!terminal.has(t.state));}
  refreshHandoffControl(){
    // Both workspaces edit one choice; learning history and model metadata cannot silently change it.
    const field=this.$('#bc-u2-handoff');field.checked=this.getHandoff();
    field.disabled=this.busy||!!this.activeTask()||this.isFlightActive()||
      this.root.querySelector('#ja-u2-handoff').disabled;
  }
  monitorTask(){const task=this.pendingTask||this.activeTask()||this.task();return task&&this.cancelRequested.has(task.id)&&!terminal.has(task.state)?{...task,state:'cancelling'}:task;}
  message(message,error=false){this.$('#bc-message').textContent=message;this.$('#bc-message').classList.toggle('bc-error',error);}
  async refresh(){
    if(this.polling)return;this.polling=true;
    try{
      this.data=await this.request('/api/learning');
      for(const task of this.data.tasks)if(terminal.has(task.state))this.cancelRequested.delete(task.id);
      const gpuMax=this.data.gpu_limits?.partitions?.batch?.max_slices_per_job;
      if(gpuMax){this.$('[data-setting="gpu_slices"]').max=gpuMax;this.$('.ja-gpu-maximum').textContent=`/ ${gpuMax}`;}
      if(!this.defaults){
        this.defaults=this.data.settings;let saved={};
        try{saved=JSON.parse(localStorage.getItem(settingsKey)||'{}');}catch{}
        this.applySettings(newLearningDraft(this.defaults,saved));
        this.message('Choose a step, or select a saved task in History to continue.');
      }
      this.render();void this.verifyRecovery(this.stage);
      if(this.data.history_errors?.length)this.message('Some history could not be read: '+this.data.history_errors.join('; '),true);
    }catch(error){this.message(error.message,true);}finally{this.polling=false;}
  }
  lock(){
    const active=this.activeTask(),settings=this.formSettings(),locked=this.busy||!!active||!this.defaults;
    this.node.querySelectorAll('[data-action="resume"]').forEach(n=>{
      const task=this.task(n.dataset.resumeStage);
      const recovery=this.recovery(task);
      n.disabled=locked||!this.data.can_launch||this.isFlightActive()||!recovery?.available||this.recoveryChecking?.has(taskKey(task));
      n.title=recovery?.reason||'Continue this task with its saved settings and latest valid checkpoint.';
    });
    this.node.querySelectorAll('[data-action="recovery-check"]').forEach(n=>n.disabled=this.busy||
      !!active||!this.task(n.dataset.resumeStage)||this.recoveryChecking?.has(taskKey(this.task(n.dataset.resumeStage))));
    const current=active?.stage||active?.gpu_preparation?.stage||active?.stages?.[0];
    this.node.querySelectorAll('[data-setting],[data-range],[data-scenario],[data-artifact],#bc-start-at').forEach(n=>n.disabled=locked);
    this.node.querySelectorAll('[data-initialization]').forEach(n=>n.disabled=locked||settings.training_automl!==false);
    for(const key of ['training_trials','shortlist'])this.node.querySelectorAll(`[data-setting="${key}"],[data-range="${key}"]`).forEach(n=>n.disabled=locked||settings.training_automl===false);
    this.$('[data-setting="wall_minutes"]').disabled=locked||!settings.wall_time_override;
    this.$('.ja-gpu-default').hidden=!!settings.wall_time_override;
    this.node.querySelectorAll('.bc-launch,[data-action="all"],[data-action="live"]').forEach(n=>n.disabled=locked||!this.data.can_launch||this.isFlightActive());
    const compatibility=this.$('[data-action="compatibility"]');
    if(compatibility)compatibility.disabled=locked||!this.data.can_launch||this.isFlightActive()||!this.inputs('validate').model;
    for(const [stage,key] of Object.entries(episodeSettings)){
      const source=this.episodeSources?.[stage],plan=source?.plan;
      const available=!!plan?.allocations?.[String(this.settings[key])];
      this.node.querySelectorAll(`[data-setting="${key}"],[data-range="${key}"]`)
        .forEach(n=>n.disabled=locked||!!source?.error||!plan);
      const launch=this.$(`[data-action="${stage}"]`);
      if(launch)launch.disabled=launch.disabled||!source?.ready||!available||!!source?.error;
    }
    const pipelineButton=this.$('[data-action="all"]');
    pipelineButton.disabled=pipelineButton.disabled||!!this.pipelinePlan().error;
    const optimizeButton=this.$('[data-action="optimize"]');
    optimizeButton.disabled=optimizeButton.disabled||!!this.pipelinePlan('optimize',false).error;
    this.node.querySelectorAll('[data-action="cancel"]').forEach(n=>{
      n.disabled=this.busy||!active||active.owns_allocation===false||!active.job_id||active.state==='cancelling'||
        this.cancelRequested.has(active.id)||!!n.dataset.cancelStage&&n.dataset.cancelStage!==current;
    });
    this.node.querySelectorAll('[data-action="log"]').forEach(n=>n.disabled=this.busy||!n.dataset.taskId);
    this.$('[data-action="reset"]').disabled=locked;
    this.refreshHandoffControl();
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
    this.renderSettings();this.renderSchedule();
    this.renderHistories();
    let task=this.task('optimize');
    this.node.querySelectorAll('[data-artifact]').forEach(n=>{
      const old=n.value||this.drafts?.artifacts[n.dataset.artifactStage+':'+n.dataset.artifact]||'',kind=n.dataset.artifact,
        available=this.data.artifacts.filter(a=>a.kind===kind);
      n.replaceChildren(new Option(available.length?'Use latest: '+modelLabel(available[0]):'No saved '+kind+' yet',''),
        ...available.map(a=>new Option(modelLabel(a)+' · '+a.path,a.path)));
      if(old&&!available.some(a=>a.path===old))n.append(new Option('Saved '+kind+' unavailable · '+old,old));
      n.value=old;
    });
    this.renderInitialization();this.renderCompatibility();
    this.renderEpisodePlans();
    const list=this.$('#bc-artifact-list');list.replaceChildren(...this.data.artifacts.map(a=>element('p','bc-path',a.kind.toUpperCase()+' · '+modelLabel(a)+' · '+a.path)));
    this.renderMonitors();
    const trials=(task?.optimize_progress?.trials||[]).filter(t=>t.result),feasible=trials.filter(t=>t.result.feasible);
    const timed=!trials.length||trials.some(t=>Object.hasOwn(t.result,'evaluation_value'));
    let best=timed?Infinity:-Infinity;
    const search=trials.flatMap(t=>{
      const value=timed?t.result.evaluation_value:t.result.objective;
      if(t.result.feasible&&Number.isFinite(value))best=timed?Math.min(best,value):Math.max(best,value);
      return Number.isFinite(best)?[{x:t.index+1,y:best}]:[];
    });
    const scored=trials.some(t=>t.result.family_scores);
    const caption=scored?'Teacher score':timed?'Evaluation value':'Historical Policy reward';
    this.$('#bc-chart-search').closest('article').querySelector('h4').textContent=caption;
    this.panel('optimize').querySelector('.bc-stat:last-child span').textContent=scored?'Best score':timed?'Best evaluation':'Historical reward';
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
    this.plot('loss',[(train?.history||[]).map(h=>({x:h.epoch,y:h.train_mse})),(train?.history||[]).map(h=>({x:h.epoch,y:h.validation.scaled_mse??h.validation.mse}))],['Training','Validation']);
    this.panel('train').querySelector('.bc-chart h4').textContent=automl?`${automl.state==='completed'?'Selected model':`Trial ${automl.active_trial||'—'}`} · action prediction error`:'Action prediction error';
    this.renderRanking('train',(automl?.trials||[]).map(t=>({index:t.index,status:t.state==='completed'&&t.feedback_gate==='failed'?'Gate failed':t.state,score:t.validation_mse})),automl?.importance);
    this.renderTraining();
    task=this.task('dagger');
    const dagger=task?.dagger_progress,round=dagger?.round??0,total=dagger?.rounds??task?.settings.dagger_rounds??this.settings.dagger_rounds;
    const phase={collecting:'Collecting',training:'Training',completed:'Completed'}[dagger?.phase]||'—';
    this.updateStats('dagger',[dagger?`${round} / ${total}`:'—',phase,dagger?daggerSamples(dagger).toLocaleString('en-US'):'—']);
    this.progress('dagger',dagger?.state==='completed'?total:Math.max(0,round-1),total,'rounds');
    this.panel('dagger').querySelector('.bc-dagger-status').textContent=dagger?
      `Round ${round} / ${total} · ${phase}${dagger.error?' · '+dagger.error:''}`:'DAgger results appear after a round starts.';
    const refined=task?.stage_artifacts?.dagger?.model||task?.dagger_result?.model||dagger?.model;
    this.panel('dagger').querySelector('.bc-dagger-model').textContent=refined?.path?`Saved model: ${refined.path}`:'';
    task=this.task('validate');
    const batches=this.$('#bc-validation-batch'),oldBatch=batches.value;
    const compatibility=task?.purpose==='cpu_compatibility';
    const comparisons=[...(task?.validate_progress?[{key:'final',label:compatibility?'CPU compatibility':'Final assessment',comparison:task.validate_progress}]:[]),
      ...(task?.development_comparisons||[]).map(item=>({key:String(item.index),label:`Development · candidate ${item.index+1}`,comparison:item.comparison}))];
    batches.replaceChildren(...comparisons.map(item=>new Option(item.label,item.key)));
    if(comparisons.some(item=>item.key===oldBatch))batches.value=oldBatch;
    batches.hidden=comparisons.length<2;
    const result=comparisons.find(item=>item.key===batches.value)?.comparison;this.updateStats('validate',[result?.scenarios.length||'—',result?`${result.reports.bc.episodes.filter(e=>e.feasible).length} / ${result.scenarios.length}`:'—',result?`${result.reports.teacher.episodes.filter(e=>e.feasible).length} / ${result.scenarios.length}`:'—']);this.progress('validate',result?result.scenarios.length:0,result?.scenarios.length||this.settings.validation_episodes,'paired scenarios');this.renderMatrix(result);
    const resultTitle=compatibility?'CPU compatibility check':'Flight qualification';
    this.panel('validate').querySelector('.bc-result-heading h3').textContent=result
      ?`${resultTitle} · ${comparisons.find(item=>item.key===batches.value)?.label}`:resultTitle;
    const selection=result?.candidate_selection||task?.selection_progress;
    this.renderRanking('validate',(selection?.candidates||[]).map(t=>({index:t.index,status:t.index===selection.selected?'Selected':t.qualified?'Qualified':'Rejected',score:t.flight_comparison?t.flight_comparison.evaluation_value:t.objective})),{},(selection?.candidates||[]).some(t=>t.flight_comparison));
    this.$('#bc-ranking-validate').hidden=compatibility;
    const policies=result?.reports?.original_bc?['teacher','bc','original_bc']:['teacher','bc'];
    const names=result?.reports?.original_bc?['Teacher','Refined BC','Original BC']:['Teacher','BC'];
    for(const key of ['standoff_error_m','speed_mps','camera_pointing_error_deg']){
      this.plot(key,policies.map(p=>(result?.curves[p]||[]).filter(row=>Number.isFinite(row[key])).map(row=>({x:row.step,y:row[key]}))),names);
      const unit={standoff_error_m:'m',speed_mps:'m/s',camera_pointing_error_deg:'deg'}[key];
      this.charts[key].svg.closest('.bc-chart').querySelector('p').textContent=`${names.join(' / ')} · ${unit} · first recorded episode`;
    }
    this.lock();
  }
  updateStats(stage,values){this.panel(stage).querySelectorAll('.bc-stat strong').forEach((n,i)=>n.textContent=values[i]);}
  progress(stage,value,total,unit){const panel=this.panel(stage);panel.querySelector('.bc-progress span').style.width=`${Math.min(100,100*value/(total||1))}%`;panel.querySelector('.bc-progress-label').textContent=`${value} / ${total||'—'} ${unit}`;}
  plot(key,sets,names){this.charts[key].render(sets.map((data,i)=>({id:names[i],label:names[i],color:palette[i],data})));}
  renderOptimization(){
    const settings=this.formSettings();
    const recorded=this.task('optimize')?.optimization_summary,catalog=this.data.search_catalog?.control?.[settings.scene]||{};
    const draft={status:'not_started',rows:Object.entries(catalog).map(([name,base])=>{
      const item={...base,...settings.parameter_space?.[name]};
      return {name,label:item.label,unit:item.unit,initial:item.value,range:[item.low,item.high],selected:null};
    })};
    const shown=recorded&&!recorded.error&&recorded.rows?.length?recorded:draft;
    this.renderParameters(this.$('#bc-parameters-optimize'),shown,'Selected parameter set',false);
  }
  renderTeacher(){
    const task=this.task('collect'),running=task&&!terminal.has(task.state)&&task.stages.includes('collect');
    const path=this.inputs('collect').teacher,summary=running?task.collection_teacher_summary:this.data.teacher_summaries?.[path];
    this.renderParameters(this.$('#bc-parameters-collect'),summary,
      running?'Teacher used by this job':'Selected teacher for next collection',true);
    const recorded=this.$('.bc-recorded-teacher');
    recorded.hidden=!!running||!task?.collection_teacher_summary||!task?.collect_progress;
    if(!recorded.hidden)this.renderParameters(recorded.querySelector('section'),task.collection_teacher_summary,
      'Recorded teacher parameters',true);
  }
  renderTraining(){
    const node=this.$('#bc-parameters-train'),catalog=this.data.search_catalog?.training||{};
    const automatic=this.formSettings().training_automl!==false;
    this.$('#bc-training-mode-note').textContent=automatic
      ?'AutoML searches MLP size, learning rate, batch size and weight decay. Each model uses the same data split and must pass the feedback-sensitivity gate.'
      :'Trains one model using the initial parameter values below and the selected maximum epochs. Flight validation remains a separate step.';
    const draft={status:'not_started',rows:Object.entries(catalog).map(([name,item])=>({
      name,label:item.label,initial:item.value,choices:automatic?item.choices:[item.value],
      range:automatic&&item.kind==='float'?[item.low,item.high]:null,step:automatic?item.step:null,selected:null
    }))};
    const task=this.task('train'),summary=task?(task.training_summary||draft):(this.data.model_summaries?.[this.inputs('validate').model]||draft);
    node.replaceChildren(element('h4','','Selected training configuration'));
    if(summary.error){node.append(element('p','bc-error','Model unavailable: '+summary.error));return;}
    const states={not_started:automatic?'Configured search · no trained model yet':'Single configuration · no trained model yet',
      training_pending:'Training running · no completed candidate yet',
      best_observed:'Best observed validation error · search running',
      training_selected:'Selected by validation error · flight selection pending',
      flight_selection_running:'Development flights running · provisional validation selection',
      flight_selected:'Selected by development flight · final validation pending',
      flight_validated:'Flight-selected model · final validation passed',
      final_validation_failed:'Flight-selected model · final validation failed',
      flight_selection_failed:'No candidate passed development flight qualification',
      training_gate_failed:'No candidate passed the feedback-sensitivity gate',
      saved_model:'Saved model configuration · flight status not recorded'};
    const status=element('p','bc-selection-state',states[summary.status]||summary.status);
    if(['final_validation_failed','flight_selection_failed','training_gate_failed'].includes(summary.status))status.classList.add('bc-error');
    node.append(status);
    if(summary.path)node.append(element('p','bc-muted bc-path',summary.path));
    if(summary.continuation_parent?.path)node.append(element('p','bc-muted bc-path',
      'Initialized from: '+summary.continuation_parent.path));
    const dataset=task?.inputs?.dataset?.path||summary.lineage?.dataset?.path;
    if(dataset)node.append(element('p','bc-muted bc-path','Dataset: '+dataset));
    node.append(element('p','bc-muted',summary!==draft?'Read only · values and ranges come from this saved training result.':automatic
      ?'Read only · all five parameters are searched. Selected values come from recorded results.'
      :'Read only · one model uses the initial values shown below. Saved values come from recorded results.'));
    const fixed=summary===draft?!automatic:task?.settings.training_automl===false;
    this.renderParameterTable(node,summary.rows,{training:true,fixed});
    if(summary.trial!=null||Number.isFinite(summary.validation_mse)){
      const trial=summary.trial!=null?`Trial ${summary.trial+1}`:'Saved model';
      node.append(element('p','bc-muted',`${trial} · Validation loss: ${number(summary.validation_mse,6)} · Best epoch: ${summary.best_epoch??'—'}`));
    }
    if(summary.relabelled_rows){node.append(element('p','bc-muted',`Teacher-relabelled copies: ${summary.relabelled_rows.train} train / ${summary.relabelled_rows.validation} validation · Recorded-row validation loss: ${number(summary.validation_recorded_mse,6)}`));}
    if(summary.feedback_gate){const gate=summary.feedback_gate;const line=element('p',gate.failed?'bc-error':'bc-muted',
      `Feedback-sensitivity gate: ${gate.status}${gate.failures?.length?' · '+gate.failures.slice(0,3).join('; '):''}${gate.skipped_probes?.length?` · ${gate.skipped_probes.length} probes not evaluated`:''}`);node.append(line);}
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
    const families=Object.values(measured?.family_scores||{}),mean=values=>values.length?values.reduce((a,b)=>a+b,0)/values.length:NaN;
    const scores=measured?.family_scores?[['Search score',measured.evaluation_value],['Worst category score',Math.max(...families.map(f=>f.score))],
      ['Mean time ratio',mean(families.map(f=>f.time_ratio))],['Mean impulse ratio',mean(families.map(f=>f.impulse_ratio))],
      ['Held-out score',candidate?.evaluation_value],['Policy reward · auxiliary',measured.policy_reward]]:
      timed?[['Search evaluation',measured?.evaluation_value],['Worst category ratio',Math.max(...Object.values(measured?.category_ratios||{}))],
      ['Held-out evaluation',candidate?.evaluation_value],['Policy reward · auxiliary',measured?.policy_reward]]:
      [['Historical mean reward',measured?.objective],['Historical worst reward',measured?.worst_reward],
       ['Held-out mean reward',candidate?.objective],['Held-out baseline reward',validation.baseline?.objective]];
    scores.forEach(([label,value])=>{
      const cell=element('div');cell.append(element('span','bc-muted',label),element('strong','',number(value,2)));score.append(cell);
    });node.append(score);
    this.renderTimeComparison(node,measured);this.renderTeacherCost(node,measured);
    if(candidate?.time_comparison){node.append(element('h4','','Held-out time comparison'));this.renderTimeComparison(node,candidate);this.renderTeacherCost(node,candidate);}
    if(measured||candidate){
      const checks=element('div','bc-table-wrap'),grid=element('table','bc-matrix'),head=element('thead'),r=element('tr');
      ['Flight constraint','Search','Held-out validation'].forEach(s=>r.append(element('th','',s)));head.append(r);grid.append(head);
      const rows=element('tbody');[...new Set([...Object.keys(measured?.constraints||{}),...Object.keys(candidate?.constraints||{})])].forEach(key=>{
        const row=element('tr');row.append(element('td','',key.replaceAll('_',' ')));
        for(const result of [measured,candidate]){const margin=result?.constraints?.[key];row.append(element('td','',Number.isFinite(margin)?`${margin<=0?'Pass':'Fail'} · ${format(margin)}`:'Pending'));}rows.append(row);
      });grid.append(rows);checks.append(grid);node.append(checks,element('p','bc-muted','Signed constraint margins: every value must be ≤ 0. Search and held-out validation use different initial-state seeds.'));
    }
  }
  renderParameterTable(node,rows=[],{teacher=false,training=false,fixed=false}={}){
    const wrap=element('div','bc-table-wrap'),table=element('table','bc-matrix bc-parameter-table');
    const head=element('thead'),header=element('tr');
    (teacher?['Parameter','Teacher value']:['Parameter','Initial value',fixed?'Fixed value':'Search range','Selected value'])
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
    [stage==='optimize'?'Set':'Trial','Status',stage==='train'?'Validation loss':timed?'Evaluation ↓':'Historical reward'].forEach(s=>row.append(element('th','',s)));head.append(row);table.append(head);
    const body=element('tbody');entries.slice(-12).forEach(item=>{const r=element('tr');[item.index+1,item.status,number(item.score,stage==='train'?6:2)].forEach(v=>r.append(element('td','',v)));body.append(r);});table.append(body);node.append(table);
    if(Object.keys(importance).length){node.append(element('h4','','Estimated parameter importance'));
      Object.entries(importance).slice(0,6).forEach(([name,value])=>{const bar=element('div','bc-importance');bar.append(element('span','',name),element('strong','',number(value*100,0)+'%'));const fill=element('i');fill.style.width=Math.max(0,Math.min(100,value*100))+'%';bar.append(fill);node.append(bar);});
      node.append(element('p','bc-muted','Search-based estimates, not proof that a parameter can be removed.'));
    }
  }
  renderSchedule(){
    const n=Number(this.formSettings().steps)||12000;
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
      <p>Every case must pass: no safety violation, coverage above 95%, standoff error (MAE) ≤ 1 m, pointing error (95th percentile) ≤ 2.5° and maneuvers within their time limits. Searched speeds stay below the sampled speed limit: inspection at most 80%, approach and abort at most 90%; each teacher flight's measured peak speed and angular rate must also stay under 95% of their limits. Hover requires a continuous stable hold. A coverage failure means the task was not completed within the budget; it does not by itself mean unstable flight.</p>
      <p>Coverage angle is a planning parameter. Every set is assessed with the same frozen coverage angle, so a wider setting cannot win simply by enlarging the counted viewing region.</p>
      <p>The first set supplies the measured baseline. Time ratio T = candidate time / baseline time in the same case. Inspection uses first coverage-target time; Hover uses time to confirmed stable hold; Abort / Return uses command-to-return completion time. Combined averages those three ratios.</p>
      <p>Impulse ratio I = candidate / baseline estimated impulse up to task completion: the later of reaching coverage and finishing the last scheduled maneuver. Impulse = translation impulse + attitude impulse ÷ lever arm (JWST/Roman/Solar 0.89 m, the mean of the published valves; Simple 0.1 m). It is an estimate for ranking, not measured propellant.</p>
      <p><strong>Each category: S = 0.5 × T + 0.5 × I, averaged over its cases. Score = mean of the category scores. Lower is better; the baseline is 1.</strong> Only this mean ranks the sets; one category may be worse than the baseline when others gain more.</p>
      <p>Search flights end once the task is complete; held-out validation flies the full budget. Values at 0.001 resolution are compared by error, then impulse ratio.</p>
      <p>Policy reward is auxiliary and does not choose the teacher. Missing baseline times or impulses stop comparison. The top five search sets fly the held-out cases; the lowest validated qualifying score becomes the teacher.</p></div>`;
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
  renderTeacherCost(node,result){
    if(!result?.impulse_comparison)return;
    const table=(columns,rows)=>{
      const wrap=element('div','bc-table-wrap'),grid=element('table','bc-matrix'),head=element('thead'),heading=element('tr');
      columns.forEach(text=>heading.append(element('th','',text)));head.append(heading);grid.append(head);
      const body=element('tbody');rows.forEach(cells=>{const row=element('tr');cells.forEach(text=>row.append(element('td','',text)));body.append(row);});
      grid.append(body);wrap.append(grid);return wrap;
    };
    node.append(table(['Category','Time ratio T','Impulse ratio I','Score S'],Object.entries(result.family_scores||{})
      .map(([family,item])=>[labels[family]||family,number(item.time_ratio,3),number(item.impulse_ratio,3),number(item.score,3)])));
    node.append(table(['Scenario','Baseline completion · s','Candidate completion · s','Baseline impulse · N·s','Candidate impulse · N·s','Ratio'],
      result.impulse_comparison.map(item=>[`${labels[item.family]||item.family} · seed ${item.seed}`,number(item.baseline_completion_seconds),
        number(item.candidate_completion_seconds),number(item.baseline_impulse_ns),number(item.candidate_impulse_ns),number(item.ratio,3)])));
    node.append(element('p','bc-muted',`Estimated impulse up to task completion = translation + attitude ÷ ${number(result.attitude_lever_arm_m,2)} m; a ranking estimate, not measured propellant.`));
  }
  scenarioSource(start){
    // Resolve one saved lineage for an individual stage or the first step of a pipeline.
    const active=this.activeTask(),settings=this.formSettings();
    const inputs=active?Object.fromEntries(Object.entries(active.inputs||{}).map(([kind,ref])=>
      [kind,typeof ref==='string'?ref:ref.path])):this.inputs(start);
    if(start==='optimize'){
      const families=Object.keys(labels).filter(family=>settings.scenarios?.includes(family));
      const plans=this.data.scenario_previews?.[families.join(',')];
      return {plans,ready:!!plans,description:'Step 1 scenarios',
        error:families.length&&!plans?'Scenario limits unavailable.':!families.length?'Select at least one mission scenario.':null};
    }
    if(start==='collect'){
      const path=inputs.teacher,summary=this.data.teacher_summaries?.[path];
      return {plans:summary&&{collect:summary.collection_plan,dagger:summary.dagger_plan,validate:summary.assessment_plan},
        ready:!!path,description:'Selected teacher scenarios',path,
        error:!path?'Select a saved teacher to start collection.':summary?.error||(!summary?'Selected teacher unavailable.':null)};
    }
    if(start==='train'){
      const path=inputs.dataset,plans=this.data.dataset_plans?.[path];
      return {plans,ready:!!path,description:'Selected dataset scenarios',path,
        error:!path?'Select a saved dataset to start training.':plans?.error||(!plans?'Selected dataset scenarios unavailable.':null)};
    }
    const path=inputs.model,dagger=this.data.dagger_plans?.[path],validate=this.data.assessment_plans?.[path];
    const plan=start==='dagger'?dagger:validate;
    return {plans:{dagger,validate},ready:!!path,description:'Selected model scenarios',path,
      error:!path?'Select a saved model to start this step.':plan?.error||(!plan?'Selected model scenarios unavailable.':null)};
  }
  episodeSource(stage){
    const active=this.activeTask();
    if(active){
      const source=this.scenarioSource(active.stages?.[0]||active.stage);
      return {...source,plan:source.plans?.[stage],description:'Running job · '+source.description};
    }
    const source=this.scenarioSource(stage);
    if(source.path)return {...source,plan:source.plans?.[stage]};
    // Downstream previews follow an available upstream source; a missing model never borrows its unrelated picker.
    for(const earlier of stage==='collect'?['optimize']:['train','collect','optimize']){
      const preview=this.scenarioSource(earlier);
      if(preview.path||earlier==='optimize')return {...preview,ready:false,plan:preview.plans?.[stage],
        description:'Preview · '+preview.description,requirement:source.error};
    }
    return source;
  }
  renderEpisodePlans(editingKey=null){
    // Update both inputs together from server plans and retain flights per scenario when source counts change.
    const active=this.activeTask(),settings=this.formSettings();
    for(const [stage,key] of Object.entries(episodeSettings)){
      const source=this.episodeSource(stage),plan=source.plan,previous=this.episodePlans[stage];
      this.episodeSources[stage]=source;
      const field=this.$(`[data-setting="${key}"]`),range=this.$(`[data-range="${key}"]`);
      if(plan&&!source.error){
        const old=settings[key];
        if(!active&&editingKey!==key){
          const value=episodeCountValue(old,plan,previous);
          this.settings[key]=value;field.value=value;range.value=value;
          if(old!==value)this.episodeAdjustments[key]=`Adjusted ${old??'saved count'} → ${value} for ${plan.scenario_count} scenarios.`;
        }
        for(const input of [field,range]){
          input.min=plan.min;input.max=plan.max;input.step=plan.step;
        }
        field.value=settings[key];range.value=settings[key];
        if(!active)this.episodePlans[stage]=plan;
      }
      this.renderEpisodePlan(stage,source);
      if(stage!=='dagger'&&!this.task(stage))
        this.progress(stage,0,this.settings[key],stage==='collect'?'saved demonstrations':'paired scenarios');
    }
    this.renderPipelinePlan();
  }
  renderEpisodePlan(stage,source){
    const key=episodeSettings[stage],count=this.formSettings()[key],plan=source.plan;
    const node=this.$('#'+episodePlanIds[stage]),status=node.querySelector('.bc-plan-source');
    const body=node.querySelector('tbody'),foot=node.querySelector('tfoot');body.replaceChildren();foot.replaceChildren();
    const allocation=plan?.allocations?.[String(count)];
    const invalid=source.error||(!allocation?'Choose a permitted episode count.':null);
    status.classList.toggle('bc-error',!!invalid);
    status.textContent=invalid||(source.description+(source.requirement?' · '+source.requirement:''));
    if(!plan||source.error)return;
    const suffix=stage==='dagger'?' per round':stage==='validate'?' per policy / batch':'';
    const range=`Range ${plan.min}–${plan.max} · step ${plan.step}.`;
    status.textContent+=' · '+range;
    if(!allocation)return;
    status.textContent+=` ${plan.scenario_count} scenarios · ${allocation[plan.families[0]]} flights each · Total ${count}${suffix}.`;
    if(stage==='collect')status.textContent+=' At least 3 flights are needed for the training, validation and test split.';
    if(!this.activeTask()&&this.episodeAdjustments[key])status.textContent+=' '+this.episodeAdjustments[key];
    for(const family of plan.families){
      const row=element('tr');row.append(element('td','',labels[family]||family),
        element('td','',String(allocation[family])));body.append(row);
    }
    const total=element('tr');total.append(element('th','','Total'+suffix),element('th','',String(count)));foot.append(total);
  }
  pipelinePlan(start=this.$('#bc-start-at')?.value||this.stage,remaining=true){
    // Optimize's held-out flights and a fresh pipeline both follow their starting scenario source.
    const source=this.scenarioSource(start),settings={...this.settings};
    const selected=remaining?stages.slice(stages.indexOf(start)):start==='optimize'?['validate']:[start];
    const steps=selected.filter(stage=>stage!=='dagger'||settings.dagger_enabled||start==='dagger');
    const counts=[];
    if(source.error)return {settings,error:source.error,source,counts};
    for(const stage of steps){
      const key=episodeSettings[stage];if(!key)continue;
      const plan=source.plans?.[stage];
      if(plan?.error||!plan)return {settings,error:plan?.error||'Scenario limits unavailable for '+titles[stages.indexOf(stage)]+'.',source,counts};
      const count=episodeCountValue(settings[key],plan,this.episodePlans?.[stage]);
      settings[key]=count;
      const each=plan.allocations[String(count)][plan.families[0]];
      counts.push({stage,count,each,scenarios:plan.scenario_count});
    }
    return {settings,source,counts,error:null};
  }
  renderPipelinePlan(){
    const node=this.$('#bc-pipeline-plan');if(!node)return;
    const active=this.activeTask();
    if(active){
      const settings=this.formSettings(),teacherNode=this.$('#bc-teacher-validation-plan');
      node.classList.toggle('bc-error',false);
      node.textContent='Running job · '+(active.stages||[]).map(stage=>titles[stages.indexOf(stage)]).join(' → ');
      if(active.stages?.includes('dagger'))node.textContent+=
        ` · ${settings.dagger_rounds} DAgger rounds · ${settings.dagger_episodes} flights per round · up to ${settings.dagger_epochs} epochs each.`;
      if(teacherNode)teacherNode.textContent=active.stages?.includes('optimize')
        ?`Teacher validation · ${settings.validation_episodes} flights per policy · held-out seeds.`:'';
      return;
    }
    const teacher=this.pipelinePlan('optimize',false),teacherNode=this.$('#bc-teacher-validation-plan');
    if(teacherNode){
      teacherNode.classList.toggle('bc-error',!!teacher.error);
      const count=teacher.counts[0];
      teacherNode.textContent=teacher.error?'Teacher validation: '+teacher.error:
        `Teacher validation · ${count.scenarios} scenarios × ${count.each} flights = ${count.count} per policy · held-out seeds.`;
    }
    const plan=this.pipelinePlan();node.classList.toggle('bc-error',!!plan.error);
    node.textContent=plan.error?'Run remaining steps: '+plan.error:
      'Run remaining steps · '+plan.source.description+' · '+plan.counts.map(({stage,count,each,scenarios})=>
        `${stage==='collect'?'Collection':stage==='dagger'?'DAgger':'Assessment'}: ${scenarios} scenarios × ${each} flights = ${count}${stage==='dagger'?' per round':stage==='validate'?' per policy / batch':''}`).join(' · ');
    if(!plan.error&&plan.counts.some(({stage})=>stage==='dagger'))node.textContent+=
      ` · ${this.settings.dagger_rounds} DAgger rounds · up to ${this.settings.dagger_epochs} epochs each.`;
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
    const policies=result?.reports?.original_bc?['teacher','bc','original_bc']:['teacher','bc'];
    const names=result?.reports?.original_bc?['Teacher','Refined BC','Original BC']:['Teacher','BC'];
    for(const [selector,metrics] of [['#bc-flight-metrics tbody',rows],['#bc-maneuver-details tbody',details]]){
      const body=this.$(selector);body.replaceChildren();
      const header=this.$(selector.replace('tbody','thead tr'));
      const label=selector.startsWith('#bc-flight-metrics')?'Flight metric':'Maneuver metric';
      header.replaceChildren(...[label,...names,'Criterion'].map(value=>element('th','',value)));
      for(const [label,key,criterion] of metrics){
        const row=element('tr');row.dataset.metric=key;
        const heading=element('td','',label);
        if(key==='p95_pointing_error_deg')heading.title='95th percentile of control-step pointing errors; largest episode value.';
        row.append(heading);
        for(const policy of policies){
          const value=valueFor(result?.reports?.[policy]?.episodes||[],key);
          row.append(element('td',value==='Pass'?'bc-pass':value==='Fail'?'bc-error':'',value));
        }
        row.append(element('td','bc-muted',criterion));body.append(row);
      }
    }
  }
}
