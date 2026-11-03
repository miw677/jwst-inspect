// BC workflow presentation and requests. Physical rules, qualification and training remain in Python.
import {TelemetryChart} from './charts.js';
import {inspectionStatus} from './gate_view.js';
import {deliveryDetails} from './handoff_view.js';
import {chartSeries,envelope,freshRegionVisit,regionColors,regionHistorySeries,regionLabel,regionNames,simTime}
  from './telemetry.js';

const stages=['optimize','collect','train','dagger','validate'];
const titles=['Optimize parameters','Collect demonstrations','Train model','Improve with DAgger','Validate flight'];
const descriptions=['Search and qualify a Scripted teacher','Collect varied flights with a fixed teacher',
  'Train one model or search configurations','Collect teacher labels on BC flights, then retrain','Select by flight, then test on unseen seeds'];
// Stage 1 offers the server's scenario_families; hover, abort_return and combined only label saved four-family records.
const labels={nominal:'Inspection',maneuvers:'Hover / Abort',viewpoint:'Viewpoints',
  hover:'Hover / Continue',abort_return:'Abort / Return',combined:'Combined'};
const scenarioHints={nominal:'Whole vehicle · no commands',
  maneuvers:'Step 1: early Continue, then Abort · later: 1–2 of each',viewpoint:'Viewpoint goals · then back to Total'};
const caseFamily=name=>String(name).replace(/_\d+$/,'');
// Stage 5 impulse gap per paired case: a policy's translation impulse to task completion over the teacher's on the
// same case, minus 1 (0 = equal). Cases without both recorded impulses are left out.
const impulseGaps=(episodes,teacher)=>episodes.flatMap(episode=>{
  const paired=teacher.find(t=>t.scenario===episode.scenario&&t.seed===episode.seed);
  const gap=episode.task_completion?.translation_impulse_ns/paired?.task_completion?.translation_impulse_ns-1;
  const {scenario,seed}=episode;
  return Number.isFinite(gap)?[{scenario,seed,family:caseFamily(scenario),gap}]:[];});
// Qualified (feasible) episodes per scenario family.
const qualifiedByFamily=(episodes,families)=>Object.fromEntries(families.map(family=>
  [family,episodes.filter(e=>e.feasible&&caseFamily(e.scenario)===family).length]));
// Model checks are separate saved tasks on one published model; none becomes the main training result.
const checkPurposes={cpu_compatibility:'CPU compatibility check',region_static:'Region check',region_dynamic:'Region command check'};
const regionChecks=['region_static','region_dynamic'];
const taskModel=task=>task?.inputs?.model?.path||task?.inputs?.model;
// Capability and command-family names come from the server (overview capability_labels, command_family_labels).
const capabilityStates={passed:'Passed',failed:'Not passed',not_checked:'Not checked'};
// How help text shows each published default acceptance limit (overview acceptance_limits).
const limitHelpTexts={minimum_coverage:value=>`${value*100}%`,maximum_standoff_mae_m:value=>`${value} m`,
  maximum_pointing_p95_deg:value=>`${value}°`,hover_hold_seconds:value=>`${value} seconds`};
const flowNames={total_then_region:'Total → region',region_hover_continue:'Region · Hover → Continue',
  region_abort_return:'Region · Abort → Return',completion_to_neighbour:'Completion Hover → next region'};
// Recorded jsonl events drawn as letters on the Stage 5 charts; any *_failed_event is drawn as ×.
const eventMarks={hover_completed_event:'H',hover_inspect_completed_event:'C',abort_completed_event:'A',
  return_completed_event:'R',viewpoint_completed_event:'V',viewpoint_timeout_event:'V!',
  viewpoint_superseded_event:'V→',hover_superseded_event:'H→'};
const terminal=new Set(['completed','failed','cancelled','interrupted','rejected']);
const palette=['#91cd21','#65a9ff'];
// Live flight is a sixth view, not a pipeline step: it has no Start-at option, history, resume or monitor.
const views=[...stages,'live'];
const liveTitle='Live flight',liveDescription='Watch a teacher or BC model fly one seed';
// Stage 5 results show the teacher and the BC model only; original_bc is still flown and saved, and the job
// monitor counts its cases while a DAgger assessment runs.
const tracePolicies=['teacher','bc'],traceNames={teacher:'Teacher',bc:'BC'};
const policyColor=policy=>palette[tracePolicies.indexOf(policy)];
const settingsKey='jwst-bc-workbench-v15';
const draftKey='jwst-bc-sources-v1';
const historyKey='jwst-bc-stage-history-v1';
const taskKey=task=>task?.history_id||task?.id||'';
const element=(tag,cls,text)=>{const n=document.createElement(tag);n.className=cls||'';if(text!==undefined)n.textContent=text;return n;};
const number=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
// Large default runs: tables longer than tableRows fold the rest behind "Show all" (expandedTables keeps the choice
// across the 4 s redraw), and Stage 5 offers a seed list instead of buttons above seedButtons paired seeds.
const tableRows=12,seedButtons=24;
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

// Step 6's next-flight choices. 8-region recording starts on, as live_flight_config's default does wherever the
// model's scene has component regions.
export function liveDefaults(){
  return {policy:'bc',model:'',seed:'',custom:'',steps:'',region_history:true,inspection_mode:'total_nbv',
    segment_regions:[...regionNames]};
}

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

// Snap presentation values to the backend's permitted totals; scenario sampling stays in Python. A changed
// source keeps the flights per family-weight unit: step is the plan's weight sum.
export function episodeCountValue(value,plan,previousPlan=null){
  const allowed=Object.keys(plan?.allocations||{}).map(Number).sort((a,b)=>a-b);
  if(!allowed.length)return null;
  let requested=Number.isFinite(value)?value:plan.default;
  if(previousPlan?.step&&previousPlan.step!==plan.step)requested=requested/previousPlan.step*plan.step;
  return allowed.reduce((best,total)=>Math.abs(total-requested)<Math.abs(best-requested)?total:best,allowed[0]);
}

// One per-family text of a Python allocation for the plan tables and the pipeline line.
export function allocationText(plan,count){
  const allocation=plan?.allocations?.[String(count)];if(!allocation)return '';
  const mixed=plan.variants?.[String(count)]?.viewpoint_mixed;
  return plan.families.map(family=>`${labels[family]||family} ${allocation[family]}${
    family==='viewpoint'&&mixed?` (${mixed} mixed)`:''}`).join(' · ');
}

// Model records say passed/failed/not_checked; a comparison records true/false/null for the families it flew.
// labels is the server's capability_labels in its capability order, or its command_family_labels for the states of
// the BC command families (maneuver_support.families).
export function capabilityTags(capabilities,labels){
  const state=value=>value===true||value==='passed'?'passed':value===false||value==='failed'?'failed':'not_checked';
  return Object.entries(labels||{}).map(([key,label])=>({key,label,state:state(capabilities?.[key])}));
}

// One table per region-check receipt (p5_region_checks): regions (static) or flows (dynamic) by policy and seed.
// A receipt row is one case holding each policy's judgement; bc is null where the teacher failed and BC was not flown.
export function regionCheckTable(purpose,receipt){
  const cases=receipt?.cases||[],dynamic=purpose==='region_dynamic',name=row=>dynamic?row.flow:row.regions?.[0];
  const seeds=[...new Set(cases.map(c=>c.seed))].sort((a,b)=>a-b);
  const names=dynamic?[...new Set(cases.map(name))]:regionNames.filter(region=>cases.some(c=>name(c)===region));
  const cell=(row,policy)=>{const result=row?.[policy];
    return result?.passed===true?`Pass${Number.isFinite(result.coverage)?` · ${(result.coverage*100).toFixed(1)}%`:''}`:
      result?.passed===false?`Fail${result.failed_checks?.length?` · ${result.failed_checks.join(', ')}`:''}`:
      row?.status==='teacher_failed'?'Not flown · teacher failed':'Not flown';};
  return {scope:`${names.length} ${dynamic?'flows':'regions'} × ${seeds.length} seed${seeds.length===1?'':'s'}`,
    verdict:receipt?.qualified===true?'Passed':receipt?.qualified===false?'Not passed':'Pending',
    columns:[dynamic?'Flow':'Region',...tracePolicies.flatMap(policy=>seeds.map(seed=>`${traceNames[policy]} · ${seed}`))],
    rows:names.map(item=>[dynamic?flowNames[item]||item:regionLabel(item),...tracePolicies.flatMap(policy=>
      seeds.map(seed=>cell(cases.find(c=>name(c)===item&&c.seed===seed),policy)))])};
}

// A plain read-only table; every cell is assigned with textContent. Rows for which shown(index) is false are hidden.
function matrixTable(columns,rows,cellClass=()=>'',shown=()=>true){
  const wrap=element('div','bc-table-wrap'),grid=element('table','bc-matrix'),head=element('thead'),heading=element('tr');
  columns.forEach(text=>heading.append(element('th','',text)));head.append(heading);grid.append(head);
  const body=element('tbody');rows.forEach((cells,index)=>{const row=element('tr');row.hidden=!shown(index);
    cells.forEach(text=>row.append(element('td',cellClass(text),text)));body.append(row);});
  grid.append(body);wrap.append(grid);return wrap;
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
    else view.lines.push(regionChecks.includes(task.purpose)?'Preparing region check flights':'Preparing paired flight assessment');
  }
  if(flight) {
    const counted=stage!=='validate'?'Scenarios':regionChecks.includes(task.purpose)?'Region flights':'Paired cases';
    if(stage!=='collect')view.lines.push(`${counted} completed: ${flight.completed} / ${flight.total}`);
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

// A recorded assessment scheduled these commands only when a case carries one (viewpoints: ['viewpoint']).
export function scheduledManeuvers(result,kinds=['hover','abort']){
  return (result?.scenarios||[]).some(c=>(c.commands||[]).some(command=>kinds.includes(command.command)));
}

// Display aggregates of one recorded comparison; every value is read from the saved assessment. With several
// families each tile also gets a per-family note.
export function validationView(result){
  const blank={verdict:null,scope:'',tiles:['—','—','—'],notes:['','','']};
  if(!result)return blank;
  const cases=result.scenarios||[],count=cases.length,families=[...new Set(cases.map(c=>caseFamily(c.name)))];
  const teacher=result.reports?.teacher?.episodes||[],bc=result.reports?.bc?.episodes||[];
  // Every family's timed rows count; a row skipped for an interrupted request carries no ratio.
  const rows=(result.flight_comparison?.time_comparison||[]).filter(row=>Number.isFinite(row.ratio));
  const ratios=rows.map(row=>({family:row.family??caseFamily(row.scenario),value:row.ratio}));
  const gaps=rows.map(row=>Math.abs(row.candidate_seconds-row.baseline_seconds)).filter(Number.isFinite);
  const impulse=impulseGaps(bc,teacher).map(item=>({family:item.family,value:item.gap}));
  const qualified=qualifiedByFamily(bc,families);
  const signed=value=>(value>0?'+':'')+value.toFixed(2);
  const span=(items,text)=>items.length?text(Math.min(...items.map(i=>i.value)),Math.max(...items.map(i=>i.value))):'—';
  const ratioText=(low,high)=>low===high?low.toFixed(4):`${low.toFixed(4)}–${high.toFixed(4)}`;
  const impulseText=(low,high)=>low===high?`${signed(low*100)} %`:`${signed(low*100)}…${signed(high*100)} %`;
  const perFamily=text=>families.length<2?'':families.map(family=>{const shown=text(family);
    return shown?`${labels[family]||family} ${shown}`:'';}).filter(Boolean).join(' · ');
  const familySpan=(items,text)=>family=>{const own=items.filter(item=>item.family===family);return own.length?span(own,text):'';};
  // Only a recorded backend is named; older comparisons did not record it.
  const backend={gpu_batch:'GPU batch',process:'CPU physics'}[result.flight_backend];
  const scope=[`${count} paired seed${count===1?'':'s'}`,families.map(family=>labels[family]||family).join(', '),
    scheduledManeuvers(result)?'Hover / Abort scheduled':'no Hover or Abort scheduled',
    scheduledManeuvers(result,['viewpoint'])?'viewpoint goals scheduled':'',backend,
    `teacher qualified ${teacher.filter(e=>e.feasible).length} / ${count}`,
    gaps.length?`largest time gap ${Math.max(...gaps).toFixed(1)} s`:''].filter(Boolean).join(' · ');
  return {verdict:result.qualified===true?'Qualified':result.qualified===false?'Rejected':null,scope,tiles:[
    `${bc.filter(e=>e.feasible).length} / ${count}`,span(ratios,ratioText),span(impulse,impulseText)],notes:[
    perFamily(family=>`${qualified[family]} / ${cases.filter(c=>caseFamily(c.name)===family).length}`),
    perFamily(familySpan(ratios,ratioText)),perFamily(familySpan(impulse,impulseText))]};
}

// The recorded stage 5 comparison that published a model: its paired seeds, case budget and reference numbers.
export function modelAssessment(tasks,path){
  if(!path)return null;
  return (tasks||[]).filter(task=>!checkPurposes[task.purpose]).map(task=>task.validate_progress)
    .find(comparison=>comparison?.model?.path===path)||null;
}

// ---- DAgger effect: Stage 5 flies the model DAgger started from (original_bc) and the refined BC on the same paired
// cases as the teacher. Gaps are % differences from the teacher per case; a row skipped for an interrupted request
// has no gap. Round flights inside DAgger use new seeds each round, so they are not paired and are not used here.
export function daggerEffect(comparison){
  const reports=comparison?.reports,dagger=comparison?.dagger_comparison;
  if(!dagger||!reports?.original_bc||!reports?.bc||!reports?.teacher)return null;
  const cases=comparison.scenarios||[],index=new Map(cases.map((c,i)=>[`${c.name}|${c.seed}`,i+1]));
  const teacher=reports.teacher.episodes||[],families=[...new Set(cases.map(c=>caseFamily(c.name)))];
  const worst=values=>values.length?Math.max(...values):null;
  const side=(policy,flights)=>{
    const episodes=reports[policy].episodes||[];
    const time=(flights?.time_comparison||[]).filter(row=>Number.isFinite(row.ratio)).map(row=>({
      x:index.get(`${row.scenario}|${row.seed}`),y:100*(row.ratio-1),family:row.family??caseFamily(row.scenario),
      metric:row.metric,seed:row.seed})).filter(point=>Number.isFinite(point.x));
    const impulse=impulseGaps(episodes,teacher).map(item=>({x:index.get(`${item.scenario}|${item.seed}`),
      y:100*item.gap,family:item.family,seed:item.seed})).filter(point=>Number.isFinite(point.x));
    return {time,impulse,qualified:episodes.filter(e=>e.feasible).length,families:qualifiedByFamily(episodes,families),
      pointing:worst(episodes.map(e=>e.constraints?.pointing).filter(Number.isFinite)),
      standoff:worst(episodes.map(e=>e.constraints?.standoff).filter(Number.isFinite)),
      speed:worst(episodes.map(e=>e.peak_limit_fractions?.speed).filter(Number.isFinite)),
      angular:worst(episodes.map(e=>e.peak_limit_fractions?.angular_rate).filter(Number.isFinite))};
  };
  // groups: each family's case numbers; assessment cases interleave families, so the charts band them by family.
  return {cases:cases.length,families,
    familyCases:Object.fromEntries(families.map(family=>[family,cases.filter(c=>caseFamily(c.name)===family).length])),
    groups:families.map(family=>({family,cases:cases.flatMap((c,i)=>caseFamily(c.name)===family?[i+1]:[])})),
    before:side('original_bc',dagger.before),after:side('bc',dagger.after)};
}
// Table rows [metric, before, after, change, better]; better is true / false, or null when unchanged or missing.
// Gaps compare by magnitude (closer to the teacher is better); margins and peaks are better when lower.
export function daggerEffectRows(effect){
  if(!effect)return [];
  const mean=points=>points.length?points.reduce((sum,point)=>sum+Math.abs(point.y),0)/points.length:null;
  const largest=points=>points.length?points.reduce((top,point)=>Math.abs(point.y)>Math.abs(top.y)?point:top).y:null;
  const percent=value=>Number.isFinite(value)?`${value>0?'+':''}${value.toFixed(2)} %`:'—';
  const margin=value=>Number.isFinite(value)?value.toFixed(3):'—';
  const share=value=>Number.isFinite(value)?`${(100*value).toFixed(0)} %`:'—';
  const row=(label,before,after,text,{higher=false,magnitude=false,unit=value=>value.toFixed(2)}={})=>{
    const b=magnitude?Math.abs(before):before,a=magnitude?Math.abs(after):after;
    const comparable=Number.isFinite(b)&&Number.isFinite(a),delta=comparable?unit(Math.abs(a-b)):null;
    // A difference below the shown precision is no change (and is neither better nor worse).
    const same=comparable&&(delta===unit(0)||text(before)===text(after));
    const better=!comparable||same?null:higher?a>b:a<b;
    return [label,text(before),text(after),!comparable?'—':same?'no change':`${a>b?'+':'-'}${delta}`,better];
  };
  const pct=' %',rows=[
    row('Qualified seeds',effect.before.qualified,effect.after.qualified,value=>`${value} / ${effect.cases}`,
      {higher:true,unit:value=>String(value)}),
    row('Mean time gap to teacher',mean(effect.before.time),mean(effect.after.time),
      value=>Number.isFinite(value)?`${value.toFixed(2)} %`:'—',{unit:value=>value.toFixed(2)+pct}),
    row('Largest time gap',largest(effect.before.time),largest(effect.after.time),percent,
      {magnitude:true,unit:value=>value.toFixed(2)+pct}),
    row('Mean impulse gap to teacher',mean(effect.before.impulse),mean(effect.after.impulse),
      value=>Number.isFinite(value)?`${value.toFixed(2)} %`:'—',{unit:value=>value.toFixed(2)+pct}),
    row('Largest impulse gap',largest(effect.before.impulse),largest(effect.after.impulse),percent,
      {magnitude:true,unit:value=>value.toFixed(2)+pct}),
    row('Worst pointing margin',effect.before.pointing,effect.after.pointing,margin,{unit:value=>value.toFixed(3)}),
    row('Worst standoff margin',effect.before.standoff,effect.after.standoff,margin,{unit:value=>value.toFixed(3)}),
    row('Peak speed (of limit)',effect.before.speed,effect.after.speed,share,{unit:value=>(100*value).toFixed(0)+pct}),
    row('Peak angular rate (of limit)',effect.before.angular,effect.after.angular,share,
      {unit:value=>(100*value).toFixed(0)+pct})];
  if(effect.families.length>1)for(const family of effect.families)rows.push(row(`Qualified · ${labels[family]||family}`,
    effect.before.families[family],effect.after.families[family],value=>`${value} / ${effect.familyCases[family]}`,
    {higher:true,unit:value=>String(value)}));
  return rows;
}
// A small paired dot chart: per case, the before (hollow) and after (filled) gap to the teacher (dashed 0 line).
// groups ({family,cases}) order the x axis: each case gets one equal slot and several families get labelled bands.
function renderGapChart(svg,before,after,color,groups){
  const frame={left:46,right:531,top:14,bottom:157},node=(tag,attributes,text)=>{
    const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [key,value] of Object.entries(attributes))n.setAttribute(key,value);
    if(text!==undefined)n.textContent=text;return n;};
  svg.setAttribute('viewBox','0 0 550 190');svg.replaceChildren();
  const points=[...before,...after];
  if(!points.length){
    svg.append(node('text',{x:288,y:90,fill:'#a0a8af','text-anchor':'middle','font-size':11},'No paired cases recorded'));
    return;
  }
  const bands=groups?.length?groups:[{cases:Array.from({length:Math.max(...points.map(point=>point.x))},(_,i)=>i+1)}];
  const slots=new Map(bands.flatMap(band=>band.cases).map((value,slot)=>[value,slot]));
  const width=(frame.right-frame.left)/slots.size,unit=Math.min(4,width/5);   // offsets shrink with dense cases
  // The axis spans the 95th percentile of |gap| so one far case cannot flatten the rest; cases beyond it are drawn
  // as triangles on the edge (their tooltip keeps the recorded value) and counted in the corner.
  const sizes=points.map(point=>Math.abs(point.y)).sort((a,b)=>a-b);
  const typical=sizes[Math.min(sizes.length-1,Math.floor(.95*(sizes.length-1)))];
  const reach=1.15*Math.max(.05,sizes.at(-1)<=2*typical?sizes.at(-1):1.5*typical);
  const x=value=>frame.left+(slots.get(value)+.5)*width;
  const y=value=>frame.top+(reach-value)/(2*reach)*(frame.bottom-frame.top);
  for(const value of [reach,reach/2,0,-reach/2,-reach]){
    svg.append(node('line',{x1:frame.left,x2:frame.right,y1:y(value),y2:y(value),stroke:value===0?'#6d767e':'#2b3035',
      ...(value===0?{'stroke-dasharray':'4 4','data-baseline':0}:{})}));
    svg.append(node('text',{x:38,y:y(value)+4,fill:'#a0a8af','text-anchor':'end','font-size':10},
      `${value>0?'+':''}${Number(value.toPrecision(2))}`));
  }
  if(bands.length<2){
    const first=bands[0].cases[0],last=bands[0].cases.at(-1);
    for(const [value,anchor,at] of [[first,'start',frame.left],[last,'end',frame.right]])
      svg.append(node('text',{x:at,y:181,fill:'#a0a8af','text-anchor':anchor,'font-size':10},`case ${value}`));
  }else{
    let start=0;
    bands.forEach((band,index)=>{
      if(index)svg.append(node('line',{x1:frame.left+start*width,x2:frame.left+start*width,y1:frame.top,y2:frame.bottom,
        stroke:'#3a4148','stroke-dasharray':'2 4','data-band':band.family}));
      svg.append(node('text',{x:frame.left+(start+band.cases.length/2)*width,y:181,fill:'#a0a8af','text-anchor':'middle',
        'font-size':10},`${labels[band.family]||band.family} · ${band.cases.length} case${band.cases.length===1?'':'s'}`));
      start+=band.cases.length;});
  }
  // Several timed metrics of one case (maneuvers) sit side by side; before and after are offset slightly.
  const metrics=['coverage_seconds','hover_seconds','abort_return_seconds','viewpoint_seconds'];
  const edge=.94*reach;let clipped=0;     // off-scale marks sit just inside the frame
  const draw=(list,filled)=>list.filter(point=>slots.has(point.x)).forEach(point=>{
    const slot=metrics.indexOf(point.metric),shift=(slot>0?(slot-1.5)*unit:0)+(filled?unit/2:-unit/2);
    const cx=x(point.x)+shift,off=Math.abs(point.y)>reach,size=Math.min(filled?3.2:3.6,width/3);
    const paint={fill:filled?color:'none',stroke:filled?color:'#9aa3ab','stroke-width':1.4,'data-gap':point.y};
    if(off)clipped++;
    // An off-scale case points out of the frame at the axis edge.
    const cy=y(Math.sign(point.y)*edge),tip=Math.sign(point.y)>0?-1:1;
    const dot=off?node('path',{d:`M${cx-size} ${cy-tip*size} L${cx+size} ${cy-tip*size} L${cx} ${cy+tip*size*1.4} Z`,
      'data-off-scale':point.y,...paint}):node('circle',{cx,cy:y(point.y),r:size,...paint});
    dot.append(node('title',{},`Case ${point.x} · ${labels[point.family]||point.family} · seed ${point.seed}${
      point.metric?` · ${point.metric.replace('_seconds','')}`:''} · ${filled?'after':'before'} DAgger ${
      point.y>0?'+':''}${point.y.toFixed(2)} %`));
    svg.append(dot);});
  draw(before,false);draw(after,true);
  if(clipped)svg.append(node('text',{x:frame.right-3,y:frame.top+10,fill:'#a0a8af','text-anchor':'end','font-size':9},
    `${clipped} off scale (▲▼, value in tooltip)`));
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
    this.recoveryChecks=new Map();this.recoveryChecking=new Set();this.historyFilters={};this.expandedTables=new Set();
    // Live choices stay in memory: they are not workflow settings and never enter saved drafts.
    this.live=liveDefaults();this.liveRunIds=new Set();
    this.traces=new Map();this.traceSeed=0;this.traceKey=null;this.traceSignature='';this.validation={};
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
    this.liveNavigation=element('button','',liveTitle);this.liveNavigation.type='button';
    this.liveNavigation.hidden=true;this.extraNavigation.after(this.liveNavigation);
    this.navigation.push(this.liveNavigation);
    this.navigation.forEach((button,i)=>button.addEventListener('click',()=>{
      if(this.enabled){this.selectStage(views[i]);this.node.scrollIntoView({behavior:'smooth'});}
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
        <p>Five independent steps and a live view. DAgger is optional. Reuse saved results or run the remaining pipeline.</p></div>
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
    const liveStep=element('button','bc-step');liveStep.type='button';liveStep.dataset.step='live';
    liveStep.innerHTML=`<span class="bc-step-number">06</span><span><strong>${liveTitle}</strong><small>${liveDescription}</small></span><span class="bc-step-state">Ready</span>`;
    nav.append(liveStep);
    const livePanel=element('section','bc-panel');livePanel.dataset.stage='live';livePanel.hidden=true;
    livePanel.innerHTML=`<div class="bc-stage-layout"><div class="bc-configuration"><div class="bc-card-head"><h3>${liveTitle}</h3></div><p class="bc-muted">${liveDescription}.</p><div class="bc-fields"></div><button class="bc-primary bc-launch" data-action="live">Start live flight →</button><p class="bc-job-note">Each live flight is saved as a flight run. Stage 5 results are unchanged.</p></div><div class="bc-results"><div class="bc-result-heading"><h3>Stage 5 reference</h3><span class="bc-result-state" id="bc-live-state">Ready</span></div><div class="bc-stat-grid"></div><p class="bc-muted" id="bc-live-note"></p><div class="bc-result-body"></div></div></div>`;
    panels.append(livePanel);
    this.addSelect('optimize','scene','Run scene',[['jwst','JWST · Group 1'],['roman','Roman · Group 1'],['solar','Solar · Group 1'],['simple','Simple']]);
    const dynamics=element('label','bc-solar-dynamics');dynamics.hidden=true;
    dynamics.innerHTML='<input type="checkbox" data-setting="solar_dynamics"> <span id="bc-solar-dynamics-label">Solar orbital dynamics</span>';
    this.fields('optimize').append(dynamics);
    const scenarioSection=element('div','bc-scenario-settings'),scenarioHeading=element('div','bc-scenario-heading');
    const scenarioTitle=element('span','','Mission scenarios');scenarioTitle.id='bc-scenarios-title';
    scenarioHeading.append(scenarioTitle);this.addScenarioHelp(scenarioHeading);
    // The chips arrive with the overview's scenario_families (renderScenarioChoices).
    const scenarios=element('fieldset','bc-scenarios');scenarios.setAttribute('aria-labelledby',scenarioTitle.id);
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
    this.addSlider('optimize','steps','Steps per episode',1000,24000,1000,'steps');
    this.fields('optimize').append(element('p','bc-muted','Base steps per episode. Actual maneuver steps are added automatically.'));
    this.addNumber('optimize','seed','Experiment seed');
    this.addArtifact('collect','teacher','Teacher source');
    this.fields('collect').append(element('div','bc-inherit-card','Inherits the teacher’s scene, validated scenarios and saved parameters. Episodes are split across those scenarios by the teacher’s plan.'));
    this.addSlider('collect','episodes','Demonstration episodes',3,256,1,'episodes');
    const collectionTable=element('section','bc-scenario-plan');collectionTable.id='bc-collection-plan';
    collectionTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.addHelp(collectionTable.querySelector('.bc-scenario-heading'),'Demonstration scenario details',
      '<h4>Demonstration scenarios</h4><p>Inspection: whole-vehicle inspection with no commands.</p><p>Hover / Abort: 1–2 Hover and 1–2 Abort per case in random order and times, including an Abort during a Hover, an outer-orbit stay before Return and a Continue before the brake has settled.</p><p>Viewpoints: 3–6 viewpoint goals, at most one far, an optional final Hover, then Total inspection until the budget ends. Mixed cases insert 1–2 goals into a Total inspection that must still reach 95%.</p><p>The table shows the exact split from the teacher’s plan.</p>');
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
    this.addSlider('dagger','dagger_episodes','Episodes per round',1,256,1,'episodes');
    this.addSlider('dagger','dagger_epochs','Maximum epochs per round',1,500,1,'epochs');
    this.fields('dagger').append(element('div','bc-inherit-card','Uses the selected model’s teacher and dataset. Each round collects teacher labels on states visited by BC and retrains on the combined examples. Start this step directly to run DAgger even when the pipeline switch is off.'));
    const daggerTable=element('section','bc-scenario-plan');daggerTable.id='bc-dagger-plan';
    daggerTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation per round</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes per round</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.fields('dagger').append(daggerTable);
    this.addArtifact('validate','model','BC model source');
    this.addSlider('validate','validation_episodes','Assessment episodes',1,256,1,'per policy / batch');
    const allocationTable=element('section','bc-scenario-plan');allocationTable.id='bc-assessment-plan';
    allocationTable.innerHTML='<div class="bc-scenario-heading"><h4>Scenario allocation</h4></div><p class="bc-muted bc-plan-source"></p><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Scenario</th><th>Episodes per policy</th></tr></thead><tbody></tbody><tfoot></tfoot></table></div>';
    this.addHelp(allocationTable.querySelector('.bc-scenario-heading'),'Flight assessment details',
      '<h4>Flight assessment</h4><p>Each candidate and the teacher fly the same scenarios. The selected model then runs a separate final test on new seeds. Counts are per policy, per batch.</p>');
    this.fields('validate').append(allocationTable);
    const pipelinePlan=element('p','bc-muted');pipelinePlan.id='bc-pipeline-plan';
    this.$('.bc-toolbar').after(pipelinePlan);
    const watch=element('button','bc-secondary');watch.dataset.action='watch-live';watch.textContent='Watch a seed live →';
    this.fields('validate').append(watch);
    this.buildLiveFields();
    const compatibility=element('details','bc-artifacts');compatibility.id='bc-cpu-compatibility';
    compatibility.innerHTML='<summary>Advanced CPU compatibility check</summary><p class="bc-muted">Check the selected saved model on CPU physics in a separate job.</p><button class="bc-secondary" data-action="compatibility">Check selected model on CPU</button><p class="bc-muted" data-check-status="cpu_compatibility">Not checked</p><button class="bc-link" data-action="check-result" data-check-result="cpu_compatibility" hidden>View compatibility result</button>';
    // Region checks fly ordinary Live configurations on CPU physics: teacher first, then BC where the teacher passed.
    const regionCheck=element('details','bc-artifacts');regionCheck.id='bc-region-check';
    regionCheck.innerHTML='<summary>Region checks on CPU physics</summary><p class="bc-muted">Region check: teacher and model inspect each component region from takeoff. Region command check: four in-flight command flows.</p><button class="bc-secondary" data-action="region-check" data-purpose="region_static">Check regions</button><p class="bc-muted" data-check-status="region_static">Not checked</p><button class="bc-link" data-action="check-result" data-check-result="region_static" hidden>View region check</button><button class="bc-secondary" data-action="region-check" data-purpose="region_dynamic">Check region commands</button><p class="bc-muted" data-check-status="region_dynamic">Not checked</p><button class="bc-link" data-action="check-result" data-check-result="region_dynamic" hidden>View region command check</button>';
    this.panel('validate').querySelector('.bc-result-body').append(compatibility,regionCheck);
    const allocation=this.root.querySelector('#ja-gpu-resources').cloneNode(true);allocation.removeAttribute('id');
    allocation.querySelectorAll('[id]').forEach(n=>n.removeAttribute('id'));
    allocation.querySelector('.ja-gpu-default').textContent='Default: automatic';
    this.$('.bc-toolbar').after(allocation);
    this.stats('optimize',[['Completed sets','0'],['Feasible candidates','—'],['Best evaluation','—']]);
    this.stats('collect',[['Recorded episodes','0'],['Saved demonstrations','0'],['Training samples','0']]);
    this.stats('train',[['Epoch','—'],['Validation loss','—'],['Best epoch','—']]);
    this.stats('dagger',[['Round','—'],['Phase','—'],['Labelled samples','—']]);
    this.stats('validate',[['BC qualified seeds','—'],['Time ratio BC / teacher','—'],['Impulse vs teacher','—']]);
    const verdict=element('span','bc-verdict');verdict.id='bc-validation-verdict';verdict.hidden=true;
    this.panel('validate').querySelector('.bc-result-heading h3').after(verdict);
    const scope=element('p','bc-muted bc-validation-scope');scope.id='bc-validation-scope';
    this.panel('validate').querySelector('.bc-result-heading').after(scope);
    const capabilities=element('div','bc-capabilities');capabilities.id='bc-capabilities';capabilities.hidden=true;
    scope.after(capabilities);
    this.stats('live',[['Stage 5 · teacher','—'],['Stage 5 · BC','—'],['Seed','—']]);
    this.addChart('optimize','search','Evaluation value','Qualified candidates only · lower is better · baseline = 1.00','set');
    this.addEvaluationHelp();
    this.addChart('train','loss','Action prediction error','Training / Validation · lower is better','epoch',1e-8);
    for(const stage of ['optimize','train','validate']){
      const results=element('div','bc-ranking');results.id=`bc-ranking-${stage}`;
      this.panel(stage).querySelector('.bc-result-body').append(results);
    }
    const quotas=element('div','bc-quota');this.panel('collect').querySelector('.bc-results').append(quotas);
    this.panel('dagger').querySelector('.bc-result-body').innerHTML='<div class="bc-dagger-status bc-inherit-card">DAgger results appear after a round starts.</div><p class="bc-dagger-model bc-path"></p><p class="bc-muted">A refined model still needs Stage 5 flight validation.</p>'+
      '<section class="bc-dagger-effect" id="bc-dagger-effect"><h4>DAgger effect on the same seeds</h4><p class="bc-muted" id="bc-dagger-effect-note"></p>'+
      '<div class="bc-table-wrap"><table class="bc-matrix bc-effect-matrix" id="bc-dagger-effect-table"><thead><tr><th>Metric</th><th>Before DAgger</th><th>After DAgger</th><th>Change</th></tr></thead><tbody></tbody></table></div>'+
      '<div class="bc-effect-charts"><article class="bc-chart"><h4>Time gap to teacher</h4><p class="bc-muted">% per case · ○ before · ● after · dashed: teacher</p><svg id="bc-chart-dagger_time" role="img" aria-label="Time gap to teacher"></svg></article>'+
      '<article class="bc-chart"><h4>Impulse gap to teacher</h4><p class="bc-muted">% per case · ○ before · ● after · dashed: teacher</p><svg id="bc-chart-dagger_impulse" role="img" aria-label="Impulse gap to teacher"></svg></article></div></section>'+
      '<details class="bc-dagger-rounds" id="bc-dagger-rounds"><summary>Rounds</summary><div class="bc-table-wrap"><table class="bc-matrix"><thead><tr><th>Round</th><th>BC flights qualified</th><th>New samples</th><th>Training samples</th><th>Validation error</th></tr></thead><tbody></tbody></table></div>'+
      '<p class="bc-muted">Round 1 is flown by the starting model, each later round by the previous round’s model, on new seeds: the rounds are not paired with each other or with the teacher.</p></details>';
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
    // Stage 5 order: per-seed curves, BC-minus-teacher differences, then the recorded flight checks.
    const traces=element('section','bc-validation-traces');traces.id='bc-validation-traces';traces.hidden=true;
    traces.innerHTML='<div class="bc-seed-row"><span class="bc-muted">Seed</span><div class="bc-seed-picker" id="bc-seed-picker" role="group" aria-label="Paired seed"></div><button class="bc-secondary" type="button" data-action="watch-seed" id="bc-watch-seed">Watch seed live →</button></div><p class="bc-muted" id="bc-trace-status" role="status"></p>';
    this.addChart('validate','validation_coverage','Coverage over time','Teacher / BC · %','s',1,traces,'coverage');
    this.addChart('validate','validation_effort','Cumulative translation effort','Teacher / BC · N·s','s',1,traces);
    // Viewpoint curves come from traces v2 and appear only for a seed whose case flew viewpoint goals.
    const viewpoint=element('div','bc-validation-viewpoint');viewpoint.id='bc-validation-viewpoint';viewpoint.hidden=true;
    traces.append(viewpoint);
    this.addChart('validate','validation_viewpoint_arc','Arc to viewpoint goal','Teacher / BC · m','s',1,viewpoint);
    this.addChart('validate','validation_viewpoint_attitude','Viewpoint attitude error','Teacher / BC · deg','s',1,viewpoint);
    const checks=element('section','bc-validation-checks');checks.id='bc-flight-checks';checks.append(element('h4','','Flight checks'));
    const table=element('div','bc-table-wrap');table.innerHTML='<table class="bc-matrix bc-flight-matrix" id="bc-flight-metrics"><thead><tr><th>Flight metric</th><th>Teacher</th><th>BC</th><th>Criterion</th></tr></thead><tbody></tbody></table><p class="bc-muted">Lowest episode coverage; worst episode distance and pointing errors. Translation impulse sums all assessment episodes and has no acceptance threshold.</p>';
    checks.append(table);
    const details=element('details','bc-maneuver-details');details.id='bc-maneuver-details';
    details.innerHTML='<summary>Maneuver details</summary><p class="bc-muted">Recorded maneuver timing and stable hold; the same acceptance limits still apply.</p><div class="bc-table-wrap"><table class="bc-matrix bc-flight-matrix"><thead><tr><th>Maneuver metric</th><th>Teacher</th><th>BC</th><th>Criterion</th></tr></thead><tbody></tbody></table></div>';
    checks.append(details);
    const compare=element('div','bc-comparisons');compare.id='bc-comparisons';
    for(const [key,title,unit] of [['standoff_error_m','Standoff error','m'],['speed_mps','Relative speed','m/s'],['camera_pointing_error_deg','Camera pointing error','deg']])this.addChart('validate',key,title,`BC − teacher · ${unit}`,'s',1e-9,compare);
    const regionResults=element('section','bc-region-results');regionResults.id='bc-region-results';regionResults.hidden=true;
    // Like stages 1-4, every result sits in the right column's result body, ahead of the CPU check and ranking.
    this.panel('validate').querySelector('.bc-result-body').prepend(traces,compare,checks,regionResults);
    const slot=element('div','bc-live-slot');slot.id='bc-live-slot';this.panel('live').append(slot);
    this.flightNotice=element('p','bc-muted');slot.append(this.flightNotice);
    // Step 6 keeps six charts on screen; they fill from the selected or running flight's recorded telemetry.
    const liveCharts=element('div','bc-live-charts');liveCharts.id='bc-live-charts';this.panel('live').append(liveCharts);
    for(const [key,title,subtitle,kind] of [['live_coverage','Total coverage','Recorded unique coverage · %','coverage'],
      ['live_inspection','Regional inspection','Since Start · each selected region from 0 % · %','coverage'],
      ['live_standoff','Standoff error','m','bc'],['live_pointing','Camera pointing error','deg','bc'],
      ['live_effort','Cumulative translation effort','N·s · this flight','bc'],
      ['live_speed','Relative speed','m/s · dashed line: speed limit','bc']]){
      this.addChart('live',key,title,subtitle,'s',1,liveCharts,kind);this.charts[key].emptyLabel='Waiting for flight telemetry';
    }
    // The left card switches between total coverage and the eight-region coverage a flight records with Record
    // 8-region coverage; the right card charts the latest regional inspection.
    const coverageCard=this.charts.live_coverage.svg.closest('.bc-chart');
    const views=element('div','ja-segment bc-live-coverage-views');views.setAttribute('aria-label','Coverage view');
    for(const [view,label] of [['total','Total'],['regions','8 regions']]){
      const button=element('button','',label);button.type='button';button.dataset.action='live-coverage-view';
      button.dataset.liveView=view;button.setAttribute('aria-pressed',String(view==='total'));views.append(button);
    }
    coverageCard.insertBefore(views,this.charts.live_coverage.svg);
    for(const [card,name] of [[coverageCard,'history'],[this.charts.live_inspection.svg.closest('.bc-chart'),'inspection']]){
      const legend=element('div','ja-region-legend');legend.id=`bc-live-${name}-legend`;legend.hidden=true;
      const note=element('p','bc-muted');note.id=`bc-live-${name}-note`;card.append(legend,note);
    }
    this.returnToFlight=element('button','bc-secondary');this.returnToFlight.type='button';slot.append(this.returnToFlight);
    this.returnToFlight.addEventListener('click',()=>this.root.querySelector(`[data-policy="${this.otherFlightPolicy}"]`)?.click());
    this.renderMatrix(null);
  }

  // The Step 6 card lives in the sidebar (liveCard); both containers answer the workbench's queries.
  $(selector){return this.node.querySelector(selector)||this.liveCard?.querySelector(selector)||null;}
  $$(selector){return [...this.node.querySelectorAll(selector),...(this.liveCard?.querySelectorAll(selector)||[])];}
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
  stats(stage,items){const container=this.panel(stage).querySelector('.bc-stat-grid');items.forEach(([label,value])=>{const n=element('div','bc-stat');n.append(element('span','',label),element('strong','',value),element('small','',''));container.append(n);});}
  statLabels(stage,names){this.panel(stage).querySelectorAll('.bc-stat>span').forEach((n,i)=>n.textContent=names[i]);}
  addChart(stage,key,title,subtitle,xUnit,minimumHigh=1,parent=null,kind='bc'){const card=element('article','bc-chart');card.append(element('h4','',title),element('p','bc-muted',subtitle));const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.id='bc-chart-'+key;svg.setAttribute('role','img');svg.setAttribute('aria-label',title);card.append(svg);(parent||this.panel(stage).querySelector('.bc-result-body')).append(card);this.charts[key]=new TelemetryChart(svg,kind,{xUnit,minimumHigh,emptyLabel:'No recorded results yet'});this.charts[key].render([]);}
  chartCaption(key,text){this.charts[key].svg.closest('.bc-chart').querySelector('p').textContent=text;}

  setPolicy(policy,flight=null) {
    const enabled=policy==='bc',matches=this.ownsFlight(flight);
    this.mission.hidden=enabled&&!matches;
    for(const id of ['ja-imaging','ja-recording'])this.root.querySelector('#'+id).hidden=enabled&&!matches;
    this.flightNotice.hidden=matches;
    const other=flight&&!matches?flight.config.controller:null;
    this.otherFlightPolicy=other;this.returnToFlight.hidden=!other;
    this.flightNotice.textContent=other?`The selected ${other.toUpperCase()} flight is shown in its own workspace. Its records are not BC results.`:'No saved BC flight selected. Choose a saved run or start a live flight.';
    this.returnToFlight.textContent=other?`Return to ${other.toUpperCase()} flight`:'';
    for(const id of ['ja-play','ja-abort','ja-hover'])this.root.querySelector('#'+id).closest('.ja-section-actions').hidden=enabled&&!matches;
    // BC flights start from the Step 6 card; the shared Pause / Stop buttons appear only while one flies (the
    // section's action status line stays visible for lifecycle and close-session messages).
    for(const id of ['ja-play','ja-stop'])this.root.querySelector('#'+id).hidden=enabled&&!this.isFlightActive();
    this.root.querySelector('.ja-close-session').hidden=enabled&&!matches;
    if(enabled)this.mission.querySelector('h2').textContent=matches?traceNames[this.flightPolicy(flight)]+' flight':'BC flight';
    // The shared poll calls this every second, so the Step 6 region commands follow the selected flight's status.
    this.liveFlight=flight;this.renderLiveCommands(flight);
    // app.js has just locked or unlocked every sidebar field (refreshControls); the card's own rules apply again.
    if(this.liveCard&&this.enabled)this.lock();
    if(enabled===this.enabled)return;this.enabled=enabled;this.node.hidden=!enabled;
    this.root.classList.toggle('ja-bc-mode',enabled);
    this.extraNavigation.hidden=!enabled;if(this.liveNavigation)this.liveNavigation.hidden=!enabled;
    this.navigation.forEach((n,i)=>n.textContent=enabled?['Optimize','Demonstrations','Training','DAgger','Validation',liveTitle][i]:(this.navigationLabels[i]||''));
    this.root.querySelector('.ja-sidebar-title').textContent=enabled?'Learning configuration':'Run configuration';
    this.mission.querySelector('h2').textContent=enabled?'BC flight':'Inspection workspace';
    if(enabled){this.$('#bc-live-slot').append(this.flightHistory,this.mission);this.selectStage(this.stage);this.refresh();}
    else {this.historyAnchor.after(this.flightHistory);this.missionAnchor.after(this.mission);delete this.root.dataset.bcStage;}
  }
  selectStage(stage){
    if(!views.includes(stage))return;this.stage=stage;this.root.dataset.bcStage=stage;
    this.node.querySelectorAll('[data-stage]').forEach(n=>n.hidden=n.dataset.stage!==stage);
    this.node.querySelectorAll('[data-step]').forEach(n=>{n.setAttribute('aria-current',n.dataset.step===stage?'step':'false');});
    this.navigation.forEach((n,i)=>n.dataset.bcActive=String(views[i]===stage));
    if(stages.includes(stage))this.$('#bc-start-at').value=stage;   // the live view never changes the pipeline start
    this.renderPipelinePlan();this.lock();this.renderMonitors();
    if(stage==='live')this.renderLive();else void this.verifyRecovery(stage);
    if(stage==='validate')void this.ensureTraces();
  }
  persist(){try{localStorage.setItem(settingsKey,JSON.stringify(newLearningDraft({},this.settings)));
    localStorage.setItem(draftKey,JSON.stringify(this.drafts));}catch{} }
  formSettings(){return this.activeTask()?.settings||this.settings;}
  // Families the scene can fly (server scene_scenarios): viewpoint goals need the scene's exported viewpoint table.
  sceneScenarios(scene){return this.data.scene_scenarios?.[scene]||this.data.scenario_families||[];}
  fitScenarios(){this.settings.scenarios=(this.settings.scenarios||[]).filter(f=>this.sceneScenarios(this.settings.scene).includes(f));}
  renderScenarioChoices(){
    // One chip per server scenario family, in Python's SCENARIO_FAMILIES order; the selection is the scenarios setting.
    const families=this.data.scenario_families||[],node=this.$('.bc-scenarios');
    if(!node||node.dataset.families===families.join(','))return;
    node.dataset.families=families.join(',');
    node.replaceChildren(...families.map(family=>{
      const chip=element('label','bc-scenario'),box=document.createElement('input'),text=element('span');
      box.type='checkbox';box.dataset.scenario=family;
      text.append(element('strong','',labels[family]||family),element('small','',scenarioHints[family]||''));
      chip.append(box,text);return chip;
    }));
  }
  renderSettings(){
    // Running requests are read-only; keep the user's next-run draft and history selections intact.
    this.renderScenarioChoices();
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
  applyRanges(){
    // The addSlider bounds only stand in until the first overview: each integer setting the server publishes
    // (INTEGER_RANGES, overview integer_ranges) then takes its bounds, except the episode counts, which follow their
    // plan (renderEpisodePlans).
    for(const [key,[low,high]] of Object.entries(this.data.integer_ranges||{})){
      if(Object.values(episodeSettings).includes(key))continue;
      this.node.querySelectorAll(`[data-setting="${key}"],[data-range="${key}"]`).forEach(n=>{n.min=low;n.max=high;});
    }
  }
  applySettings(settings,restored={}){
    // Defaults come only from the server's SETTINGS; the page keeps no fallback copy. Its counts are set for every
    // scenario family, so the first plan render rescales them per weight unit like a changed source (the server's
    // rule for an omitted count). A restored draft's counts were already fitted to their source and only snap.
    this.settings=newLearningDraft({},structuredClone(settings));
    const full=this.data.scenario_previews?.[(this.data.scenario_families||[]).join(',')]||{};
    this.episodePlans=Object.fromEntries(Object.entries(episodeSettings).filter(([,key])=>restored?.[key]===undefined)
      .map(([stage])=>[stage,full[stage]]));this.episodeSources={};this.episodeAdjustments={};
    // The server fixes patience, collection rounds and startup trials, so the form never sends them.
    this.settings.parameter_space={};this.settings.training_space={};
    for(const key of ['patience','collection_rounds','startup_trials'])delete this.settings[key];
    this.fitScenarios();
    this.renderSettings();
    this.renderOptimization();this.renderTraining();this.renderInitialization();this.renderEpisodePlans();this.lock();
  }
  input(event){
    const n=event.target;
    if(n.id==='bc-u2-handoff'){this.setHandoff(n.checked);return;}
    if(n.dataset.live==='region_history'&&this.isFlightActive()){void this.sendRegionHistory(n.checked);return;}
    if(n.dataset.live){this.live[n.dataset.live]=n.type==='checkbox'?n.checked:n.value;
      if(n.type!=='number')this.renderLive();this.lock();return;}
    if(n.dataset.liveRegion){
      this.live.segment_regions=this.$$('[data-live-region]:checked').map(box=>box.dataset.liveRegion);
      this.renderLive();this.renderLiveCommands(this.liveFlight);this.lock();return;
    }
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
      this.fitScenarios();this.settings.parameter_space={};this.renderOptimization();
    }
    if(['scene','solar_dynamics'].includes(n.dataset.setting))this.renderSettings();
    const key=n.dataset.setting||n.dataset.range;
    if(n.dataset.scenario||n.dataset.setting==='scene'||Object.values(episodeSettings).includes(key)){
      this.episodeAdjustments[key]='';
      this.renderEpisodePlans(n.type==='number'?key:null);this.lock();
    }
    this.persist();
    if(['wall_time_override','training_automl','dagger_enabled'].includes(n.dataset.setting)){this.renderTraining();this.renderInitialization();this.lock();}
    if(key==='trials')this.render();
    if(['dagger_rounds','dagger_enabled','dagger_epochs','epochs'].includes(key))this.renderPipelinePlan();
  }
  change(event){
    const n=event.target;
    if(n.id==='bc-seed-select'){this.traceSeed=Number(n.value);this.renderValidationTraces();return;}
    if(n.dataset.live==='region_history'&&this.isFlightActive())return;     // input() sent the flight command
    if(n.dataset.live){
      this.live[n.dataset.live]=n.type==='checkbox'?n.checked:n.value;
      if(n.dataset.live==='model')Object.assign(this.live,{seed:'',custom:'',steps:''});
      this.renderLive();this.lock();return;
    }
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
      if(n.dataset.artifact==='model')this.renderChecks();
    }
  }
  async click(event){const n=event.target.closest('button');if(!n||n.disabled)return;if(n.dataset.step){this.selectStage(n.dataset.step);return;}const a=n.dataset.action;if(!a)return;
    if(a==='reset'){this.drafts={initialization:{mode:'scratch',model:'',path:''},artifacts:{}};this.applySettings(this.defaults);this.persist();this.message('Learning settings restored. Saved results are unchanged.');return;}
    if(a==='export'){const settings={...newLearningDraft({},this.settings),...this.continuationSettings(this.stage)};const blob=new Blob([JSON.stringify(settings,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='bc_workflow_settings.json';link.click();URL.revokeObjectURL(url);return;}
    if(a==='check-result'){this.selections.validate=n.dataset.taskId;this.persistHistory();this.render();return;}
    if(a==='recovery-check'){void this.verifyRecovery(n.dataset.resumeStage,true);return;}
    // Display-only actions and in-flight commands return here; anything falling through below submits a learning job.
    if(a==='seed'){this.traceSeed=Number(n.dataset.seed);this.renderValidationTraces();return;}
    if(a==='rows'){const open=this.expandedTables??=new Set();
      if(!open.delete(n.dataset.rows))open.add(n.dataset.rows);this.render();return;}
    if(a==='watch-seed'||a==='watch-live'){this.watchLive();return;}
    if(a==='live-region'||a==='live-total'){void this.sendInspectionTask(a==='live-region'?'segment_total_nbv':'total_nbv');return;}
    if(a==='live-coverage-view'){this.liveCoverageView=n.dataset.liveView;this.renderLiveTelemetry(this.liveRows,this.liveRowsFlight);return;}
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
      else if(a==='compatibility'||a==='region-check'){
        const model=this.inputs('validate').model;if(!model)throw Error('Choose a saved model first.');
        // Region checks fly fixed seeds and steps, so only the job resources are sent with them.
        const region=a==='region-check',purpose=region?n.dataset.purpose:'cpu_compatibility';
        const settings=Object.fromEntries(['gpu_slices','wall_minutes','wall_time_override',...(region?[]:['validation_episodes'])]
          .filter(key=>this.settings[key]!==undefined).map(key=>[key,this.settings[key]]));
        const value=await this.request(region?'/api/learning/region-check':'/api/learning/compatibility',
          region?{inputs:{model},purpose,settings}:{inputs:{model},settings});
        this.data.tasks=[value,...this.data.tasks.filter(t=>taskKey(t)!==taskKey(value))];
        this.message(`${checkPurposes[purpose]} submitted. Its result is saved separately.`);
      }
      else if(a==='log'){const id=n.dataset.taskId||taskKey(this.task());if(!id)throw Error('No job log is available.');const result=await this.request(`/api/learning/${id}/log`);this.$('#bc-worker-log').textContent=result.text;this.$('#bc-worker-log').hidden=false;this.$('#bc-worker-log').scrollIntoView({behavior:'smooth',block:'center'});}
      else if(a==='live'){const value=await this.request('/api/learning/playback',this.liveRequest());(this.liveRunIds??=new Set()).add(value.id);this.onFlight(value);this.mission.scrollIntoView({behavior:'smooth'});}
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
    // Only the kinds the server's stage_inputs names for this step; an unchosen picker sends the latest result.
    const kinds=this.data.stage_inputs?.[stage]||[],modelStage=stage==='dagger'?'dagger':'validate';
    return Object.fromEntries([...this.node.querySelectorAll('[data-artifact]')]
      .filter(n=>kinds.includes(n.dataset.artifact)&&(n.dataset.artifact!=='model'||n.dataset.artifactStage===modelStage))
      .map(n=>[n.dataset.artifact,n.value||this.data.artifacts.find(a=>a.kind===n.dataset.artifact)?.path||''])
      .filter(([,path])=>path));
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
  // The newest task of one check purpose for a model; recorded=true skips tasks whose region receipt is not written yet.
  modelCheck(purpose,model,recorded=false){
    return (this.data.tasks||[]).find(task=>task.purpose===purpose&&taskModel(task)===model&&(!recorded||task.region_check));
  }
  // A model's region-check receipt: the one its model record names, else its newest recorded task (an imported
  // model records no validations).
  modelReceipt(purpose,model){
    return this.data.model_summaries?.[model]?.model_checks?.[purpose]?.receipt||this.modelCheck(purpose,model,true)?.region_check;
  }
  renderChecks(){
    const model=this.inputs('validate').model;
    for(const purpose of Object.keys(checkPurposes)){
      const node=this.$(`[data-check-status="${purpose}"]`),button=this.$(`[data-check-result="${purpose}"]`);
      if(!node)continue;
      const task=this.modelCheck(purpose,model),receipt=task?.region_check;
      const verdict=receipt?` · ${regionCheckTable(purpose,receipt).verdict}`:'';
      node.textContent=!model?'Choose a saved model.':task
        ?`${stageMonitor(task,'validate').title} · ${new Date(task.created_at*1000).toLocaleString('en-US')}${verdict}`:'Not checked';
      button.hidden=!task;button.dataset.taskId=taskKey(task);
    }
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
    return selected===undefined?available.find(t=>!checkPurposes[t.purpose]):available.find(t=>taskKey(t)===selected);
  }
  renderHistories(){
    for(const stage of stages){
      const available=this.data.tasks.filter(t=>t.stages?.includes(stage)&&
        (!this.historyFilters[stage]||this.recovery(t)?.available));
      if(this.selections[stage]===undefined&&available.length)this.selections[stage]=taskKey(
        available.find(t=>!checkPurposes[t.purpose]));
      const select=this.$(`[data-history="${stage}"]`),selected=this.selections[stage]||'';
      select.replaceChildren(new Option('Configured settings', ''),...available.map(task=>new Option(
        `${new Date(task.created_at*1000).toLocaleString('en-US')} · ${checkPurposes[task.purpose]||task.source||'Dashboard'} · ${stageMonitor(task,stage).title}${this.recovery(task)?.available?' · Recoverable':''}`,taskKey(task))));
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
      if(!this.defaults)this.applyRanges();   // before the partition limit below narrows gpu_slices
      const gpuMax=this.data.gpu_limits?.partitions?.batch?.max_slices_per_job;
      if(gpuMax){this.$('[data-setting="gpu_slices"]').max=gpuMax;this.$('.ja-gpu-maximum').textContent=`/ ${gpuMax}`;}
      if(!this.defaults){
        this.defaults=this.data.settings;let saved={};
        try{saved=JSON.parse(localStorage.getItem(settingsKey)||'{}');}catch{}
        this.applySettings(newLearningDraft(this.defaults,saved),saved);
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
    const flyable=this.sceneScenarios(settings.scene);
    this.node.querySelectorAll('[data-scenario]').forEach(n=>n.disabled=n.disabled||!flyable.includes(n.dataset.scenario));
    this.node.querySelectorAll('[data-initialization]').forEach(n=>n.disabled=locked||settings.training_automl!==false);
    for(const key of ['training_trials','shortlist'])this.node.querySelectorAll(`[data-setting="${key}"],[data-range="${key}"]`).forEach(n=>n.disabled=locked||settings.training_automl===false);
    this.$('[data-setting="wall_minutes"]').disabled=locked||!settings.wall_time_override;
    this.$('.ja-gpu-default').hidden=!!settings.wall_time_override;
    this.$$('.bc-launch,[data-action="all"],[data-action="live"]').forEach(n=>n.disabled=locked||!this.data.can_launch||this.isFlightActive());
    const liveStart=this.$('[data-action="live"]');if(liveStart&&this.live)liveStart.disabled=liveStart.disabled||!this.liveModel()||
      this.live.inspection_mode==='segment_total_nbv'&&!this.live.segment_regions?.length;
    this.$$('[data-live]').forEach(n=>n.disabled=this.busy||this.isFlightActive());
    this.renderLiveHistory();
    const model=this.inputs('validate').model,checkLocked=locked||!this.data.can_launch||this.isFlightActive()||!model;
    const compatibility=this.$('[data-action="compatibility"]');if(compatibility)compatibility.disabled=checkLocked;
    // A region check starts for any saved model whatever its capability states; its receipt records them.
    this.node.querySelectorAll('[data-action="region-check"]').forEach(n=>n.disabled=checkLocked);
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
      // A batch lists up to one line per environment in a bounded box; the 4 s redraw keeps its scroll position.
      const details=monitor.querySelector('.bc-monitor-details'),list=details.querySelector('ul'),top=list.scrollTop;
      details.hidden=!view.details.length;
      list.replaceChildren(...view.details.map(line=>element('li','',line)));list.scrollTop=top;
      const log=monitor.querySelector('[data-monitor-log]');log.dataset.taskId=taskKey(stageTask);log.hidden=!stageTask?.id;
      const launch=panel.querySelector('.bc-launch');launch.textContent=current===stage&&view.state==='submitting'?'Submitting…':launch.dataset.label;
      this.$(`[data-step="${stage}"] .bc-step-state`).textContent=view.title;
      panel.querySelector('.bc-result-state').textContent=stageMonitor(this.task(stage),stage).title;
    }
    this.$('[data-action="all"]').textContent=this.pendingTask?.state==='submitting'?'Submitting…':'Run remaining steps →';
  }

  render(){
    this.renderSettings();this.renderHelpLimits();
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
    this.renderInitialization();this.renderChecks();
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
    examples.querySelector('p').textContent=episodes.length?episodes.slice(-5).map(e=>`Episode ${e.episode} · ${labels[e.scenario_family]||'Flight'}${e.scenario_variant==='mixed'?' · mixed':''} · ${e.samples.toLocaleString('en-US')} samples${e.recovery_perturbation?.enabled?` · ${e.recovery_perturbation.burst_count} bursts / ${e.recovery_perturbation.perturbed_steps} perturbed steps`:''} · ${e.qualified?'saved':'excluded: '+(e.rejection_reasons||['flight qualification']).join(', ')}`).join('\n'):'One shard per episode, paired before each control action. Unsafe or partial episodes remain saved and excluded from training.';
    const collection=task?.collection_progress;
    this.panel('collect').querySelector('.bc-quota').textContent=collection?.quotas?Object.entries(collection.quotas).map(([name,total])=>`${labels[name]||name}: ${collection.qualified[name]} / ${total} saved`).join(' · '):'Episodes are split across the teacher’s validated mission types by its plan.';
    const status=this.panel('collect').querySelector('.bc-collection-status');
    status.textContent=collection?.state==='calibrating'?`Measuring complete teacher maneuvers: ${(collection.families||[]).map(s=>labels[s]).join(' / ')}. Calibration budget: ${collection.episode_steps.toLocaleString('en-US')} steps.`:
      collection?.state==='running'?`Round ${collection.round} / ${task.settings?.collection_rounds??'—'} · ${collection.current_episode?'Episode '+collection.current_episode:'Preparing flights'} · Teacher base: ${collection.base_steps.toLocaleString('en-US')} steps · Actual maneuver steps are added automatically${collection.current_step!=null?' · Actual step '+collection.current_step+' · '+collection.current_phase:''}`:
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
    this.renderDaggerEffect(task,refined);
    task=this.task('validate');
    const batches=this.$('#bc-validation-batch'),oldBatch=batches.value;
    const check=checkPurposes[task?.purpose]||false;
    const comparisons=[...(task?.validate_progress?[{key:'final',label:check||'Final assessment',comparison:task.validate_progress}]:[]),
      ...(task?.development_comparisons||[]).map(item=>({key:String(item.index),label:`Development · candidate ${item.index+1}`,comparison:item.comparison}))];
    batches.replaceChildren(...comparisons.map(item=>new Option(item.label,item.key)));
    if(comparisons.some(item=>item.key===oldBatch))batches.value=oldBatch;
    batches.hidden=comparisons.length<2;
    const shown=comparisons.find(item=>item.key===batches.value),result=shown?.comparison;
    this.renderValidation(task,result,shown?.key,check,shown?.label);
    const selection=result?.candidate_selection||task?.selection_progress;
    this.renderRanking('validate',(selection?.candidates||[]).map(t=>({index:t.index,status:t.index===selection.selected?'Selected':t.qualified?'Qualified':'Rejected',score:t.flight_comparison?t.flight_comparison.evaluation_value:t.objective})),{},(selection?.candidates||[]).some(t=>t.flight_comparison));
    this.$('#bc-ranking-validate').hidden=!!check;
    this.renderLive();
    this.lock();
  }
  updateStats(stage,values,notes=[]){const panel=this.panel(stage);
    panel.querySelectorAll('.bc-stat strong').forEach((n,i)=>n.textContent=values[i]);
    panel.querySelectorAll('.bc-stat small').forEach((n,i)=>n.textContent=notes[i]||'');}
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
    this.renderTimeComparison(node,measured,'search');this.renderTeacherCost(node,measured,'search');
    if(candidate?.time_comparison){node.append(element('h4','','Held-out time comparison'));
      this.renderTimeComparison(node,candidate,'held-out');this.renderTeacherCost(node,candidate,'held-out');}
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
  // A read-only table that shows tableRows rows (the first, or with latest the last) until its Show all link is
  // chosen; the choice is kept per key while the page stays open.
  foldedTable(key,columns,rows,{latest=false,cellClass}={}){
    const open=!!this.expandedTables?.has(key),from=latest?rows.length-tableRows:0;
    const wrap=matrixTable(columns,rows,cellClass,index=>open||index>=from&&index<from+tableRows);
    if(rows.length<=tableRows)return [wrap];
    const toggle=element('button','bc-link bc-table-toggle',open?'Show fewer rows':`Show all ${rows.length} rows`);
    toggle.type='button';toggle.dataset.action='rows';toggle.dataset.rows=key;
    return [wrap,toggle];
  }
  renderRanking(stage,entries,importance={},timed=false){
    const node=this.$(`#bc-ranking-${stage}`);node.replaceChildren();
    node.append(element('h4','',stage==='validate'?'Candidate flight comparison':'Candidate results'));
    if(!entries.length){node.append(element('p','bc-muted','Measured candidates will appear here after a run.'));return;}
    // The latest results stay in view while a long search runs; Show all lists every measured candidate.
    node.append(...this.foldedTable(`ranking-${stage}`,[stage==='optimize'?'Set':'Trial','Status',
      stage==='train'?'Validation loss':timed?'Evaluation ↓':'Historical reward'],entries.map(item=>
      [String(item.index+1),item.status,number(item.score,stage==='train'?6:2)]),{latest:true}));
    if(Object.keys(importance).length){node.append(element('h4','','Estimated parameter importance'));
      Object.entries(importance).slice(0,6).forEach(([name,value])=>{const bar=element('div','bc-importance');bar.append(element('span','',name),element('strong','',number(value*100,0)+'%'));const fill=element('i');fill.style.width=Math.max(0,Math.min(100,value*100))+'%';bar.append(fill);node.append(bar);});
      node.append(element('p','bc-muted','Search-based estimates, not proof that a parameter can be removed.'));
    }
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
    // Explain the Python scenario generator; schedules, counts and flight rules remain in Python.
    this.addHelp(heading,'Mission scenario details',`<h4>Mission scenarios</h4>
      <p>N is the base step budget, including Approach and inspection. The base clock pauses from an accepted Hover or Abort until inspection resumes; actual maneuver steps are added, with cycle timeouts and a total cap of 3 × N (up to 864,000 steps). Viewpoint goals run on the base clock.</p>
      <p><strong>Inspection:</strong> whole-vehicle inspection with no commands.</p>
      <p><strong>Hover / Abort:</strong> a Hover brakes to the captured point and continues after a stable hold
        (default <span data-acceptance-limit="hover_hold_seconds">—</span>); an Abort retreats to the outer orbit and
        returns. In Step 1 every case flies one fixed shape at random times: a Hover with an early Continue, then an
        Abort from a settled Hover with a 100–300-step stay in the outer orbit before Return. Held-out and later cases
        fly 1–2 Hover and 1–2 Abort requests in random order and at random times; one of them is varied: a Continue
        before the brake has settled, an Abort during or after a Hover, or a stay in the outer orbit before Return. A
        request replaced by such a planned command counts as user-interrupted, not as a failure.</p>
      <p><strong>Viewpoints:</strong> consecutive viewpoint goals around the vehicle, mostly nearby with at most one far goal: 3–4 goals in Step 1 and 3–6 later. A goal counts as reached after 2 seconds within 1 m with the camera aligned; a final goal is followed by a Hover. A goal not reached within 120 seconds ends the case. Pure viewpoint cases need no 95% whole-vehicle coverage. In Step 1 the case ends when its goals are done; later steps return to Total inspection until the budget ends, and about one in four of their viewpoint cases instead inserts 1–2 goals into a Total inspection that must still reach 95%.</p>
      <p>Schedules are drawn per seed and frozen, so every parameter set flies the same cases. Each selected scenario is one flight per set: three selections mean three flights per set. Unexecuted or incomplete maneuvers and goals fail qualification.</p>`);
  }
  addEvaluationHelp(){
    const help=element('details','bc-help');
    help.innerHTML=`<summary aria-label="How parameter selection works" title="How parameter selection works">?</summary>
      <div class="bc-help-body"><h4>How the teacher is selected</h4>
      <p>Each set flies every selected scenario. Three selections mean three flights per set. Initial states and planned commands are frozen for all candidates.</p>
      <p>Hover and Abort requests use random base-step times drawn per seed; actual maneuver steps are added automatically. Late commands wait for a legal phase. Unexecuted or incomplete maneuvers fail qualification; a request replaced by a planned later command counts as user-interrupted and passes. Viewpoint goals follow one another; a goal not reached within 120 s ends the case.</p>
      <p>Every case must pass: no safety violation, coverage above
        <span data-acceptance-limit="minimum_coverage">—</span> (pure viewpoint cases have no coverage requirement),
        standoff error (MAE) ≤ <span data-acceptance-limit="maximum_standoff_mae_m">—</span>, pointing error (95th
        percentile) ≤ <span data-acceptance-limit="maximum_pointing_p95_deg">—</span> and maneuvers within their time
        limits. Searched speeds stay below the sampled speed limit: inspection at most 80%, approach and abort at most
        90%; each teacher flight's measured peak speed and angular rate must also stay under 95% of their limits.
        Hover requires a continuous stable hold. A coverage failure means the task was not completed within the
        budget; it does not by itself mean unstable flight.</p>
      <p>Coverage angle is a planning parameter. Every set is assessed with the same frozen coverage angle, so a wider setting cannot win simply by enlarging the counted viewing region.</p>
      <p>The first set supplies the measured baseline. Time ratio T = candidate time / baseline time in the same case. Inspection uses first coverage-target time. Hover / Abort averages three ratios: coverage-target time, time to confirmed stable hold and command-to-return completion time. Viewpoints use the summed time to complete their goals; mixed cases also include the coverage-target time. Interrupted requests are not timed.</p>
      <p>Impulse ratio I = candidate / baseline estimated impulse up to task completion: the later of reaching coverage and finishing the last scheduled maneuver or viewpoint goal. Impulse = translation impulse + attitude impulse ÷ lever arm (JWST/Roman/Solar 0.89 m, the mean of the published valves; Simple 0.1 m). It is an estimate for ranking, not measured propellant.</p>
      <p><strong>Each category: S = 0.5 × T + 0.5 × I, averaged over its cases. Score = mean of the category scores. Lower is better; the baseline is 1.</strong> Only this mean ranks the sets; one category may be worse than the baseline when others gain more.</p>
      <p>Search flights end once the task is complete (viewpoint cases: once all goals are done); held-out validation flies the full budget. Values at 0.001 resolution are compared by error, then impulse ratio.</p>
      <p>Policy reward is auxiliary and does not choose the teacher. Missing baseline times or impulses stop comparison. The top five search sets fly the held-out cases; the lowest validated qualifying score becomes the teacher.</p></div>`;
    this.panel('optimize').querySelector('.bc-result-heading h3').after(help);
  }
  // Help-text acceptance limits are the server's defaults (overview acceptance_limits); — until they arrive.
  renderHelpLimits(){
    for(const n of this.node.querySelectorAll('[data-acceptance-limit]')){
      const value=this.data.acceptance_limits?.[n.dataset.acceptanceLimit];
      n.textContent=Number.isFinite(value)?limitHelpTexts[n.dataset.acceptanceLimit](value):'—';
    }
  }
  // key names the table (search or held-out) for its Show all choice.
  renderTimeComparison(node,result,key){
    if(!result?.time_comparison)return;
    const metrics={coverage_seconds:'Coverage target',hover_seconds:'Stable Hover',abort_return_seconds:'Abort / Return',
      viewpoint_seconds:'Viewpoint goals'};
    // A kind whose requests were all interrupted is recorded as skipped and has no time ratio.
    node.append(...this.foldedTable(`time-${key}`,['Scenario / metric','Baseline · s','Candidate · s','Ratio','Quality',
      'Coverage','Schedule'],result.time_comparison.map(item=>[`${labels[item.family]||item.family}${
      item.seed!=null?` · seed ${item.seed}`:''} · ${metrics[item.metric]||item.metric}`,number(item.baseline_seconds),
      number(item.candidate_seconds),item.skipped?`Not timed · ${item.skipped}`:number(item.ratio,3),
      item.quality_pass?'Pass':'Fail',Number.isFinite(item.coverage)?number(item.coverage*100,1)+'%':'—',
      item.schedule_complete?'Complete':'Incomplete'])));
    if(!result.feasible)node.append(element('p','bc-error','Rejected: check quality, coverage, schedule and the constraint results below. Missing times are not assigned a fabricated ratio.'));
  }
  renderTeacherCost(node,result,key){
    if(!result?.impulse_comparison)return;
    node.append(matrixTable(['Category','Time ratio T','Impulse ratio I','Score S'],Object.entries(result.family_scores||{})
      .map(([family,item])=>[labels[family]||family,number(item.time_ratio,3),number(item.impulse_ratio,3),number(item.score,3)])));
    node.append(...this.foldedTable(`impulse-${key}`,['Scenario','Baseline completion · s','Candidate completion · s',
      'Baseline impulse · N·s','Candidate impulse · N·s','Ratio'],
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
      // Preview keys join the selection in the server's SCENARIO_FAMILIES order.
      const families=(this.data.scenario_families||[]).filter(family=>settings.scenarios?.includes(family));
      const plans=this.data.scenario_previews?.[families.join(',')];
      return {plans,families,ready:!!plans,description:'Step 1 scenarios',
        error:families.length&&!plans?'Scenario limits unavailable.':!families.length?'Select at least one mission scenario.':null};
    }
    if(start==='collect'){
      // An older four-family teacher keeps its summary card; plans_error says why it has no new-request plans.
      const path=inputs.teacher,summary=this.data.teacher_summaries?.[path];
      return {plans:summary&&{collect:summary.collection_plan,dagger:summary.dagger_plan,validate:summary.assessment_plan},
        ready:!!path,description:'Selected teacher scenarios',path,error:!path?'Select a saved teacher to start collection.':
          summary?.error||summary?.plans_error||(!summary?'Selected teacher unavailable.':null)};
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
          if(old!==value)this.episodeAdjustments[key]=`Adjusted ${old??'saved count'} → ${value} for ${plan.families.length} scenarios.`;
        }
        for(const input of [field,range]){
          input.min=plan.min;input.max=plan.max;input.step=plan.step;
        }
        field.value=settings[key];range.value=settings[key];
        if(!active)this.episodePlans[stage]=plan;
      }else if(this.data.integer_ranges?.[key]){
        // Without a plan lock() disables both inputs; they show the server's plain bounds, not a stale plan's.
        const [low,high]=this.data.integer_ranges[key];
        for(const input of [field,range]){input.min=low;input.max=high;input.step=1;}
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
    status.textContent+=` ${allocationText(plan,count)} · Total ${count}${suffix}.`;
    if(stage==='collect')status.textContent+=' At least 3 flights are needed for the training, validation and test split.';
    if(!this.activeTask()&&this.episodeAdjustments[key])status.textContent+=' '+this.episodeAdjustments[key];
    const mixed=plan.variants?.[String(count)]?.viewpoint_mixed;
    for(const family of plan.families){
      const row=element('tr');row.append(element('td','',labels[family]||family),
        element('td','',String(allocation[family])));body.append(row);
      if(family!=='viewpoint'||!mixed)continue;
      const variant=element('tr');variant.append(element('td','bc-muted','of which mixed · goals inside a Total inspection'),
        element('td','bc-muted',String(mixed)));body.append(variant);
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
      counts.push({stage,count,text:allocationText(plan,count)});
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
        `Teacher validation · ${count.text} = ${count.count} per policy · held-out seeds.`;
    }
    const plan=this.pipelinePlan();node.classList.toggle('bc-error',!!plan.error);
    // A pipeline from Step 1 also names its search: every parameter set flies each selected scenario once.
    const families=plan.source?.families,trials=this.settings.trials;
    const search=families&&Number.isFinite(trials)?[`Search: ${trials} sets × ${families.length} scenarios = ${trials*families.length} flights`]:[];
    node.textContent=plan.error?'Run remaining steps: '+plan.error:
      'Run remaining steps · '+plan.source.description+' · '+[...search,...plan.counts.map(({stage,count,text})=>
        `${stage==='collect'?'Collection':stage==='dagger'?'DAgger':'Assessment'}: ${text} = ${count}${stage==='dagger'?' per round':stage==='validate'?' per policy / batch':''}`)].join(' · ');
    if(!plan.error&&plan.counts.some(({stage})=>stage==='dagger'))node.textContent+=
      ` · ${this.settings.dagger_rounds} DAgger rounds · up to ${this.settings.dagger_epochs} epochs each.`;
  }
  // A flight-check limit: the comparison's recorded value, else the server's default AcceptanceLimits (overview
  // acceptance_limits); undefined when neither is known.
  acceptanceLimit(result,key){return result?.limits?.[key]??this.data.acceptance_limits?.[key];}
  renderMatrix(result){
    const maneuvers=scheduledManeuvers(result);
    // A limit known to neither the comparison nor the server shows —, never a stale copy.
    const criterion=(key,text)=>{const value=this.acceptanceLimit(result,key);
      return Number.isFinite(value)?text(value):'—';};
    const atMost=unit=>value=>`≤ ${number(value,2)}${unit}`;
    // Outcome groups of p5 maneuver_outcomes; an interrupted request passes and is counted in its own row.
    const groups=['hover_continue','abort_return','viewpoint'];
    const interrupted=episode=>groups.reduce((sum,group)=>sum+(Number(episode.maneuver_outcomes?.[group]?.interrupted)||0),0);
    const shown={hover_continue:maneuvers,abort_return:maneuvers,viewpoint:scheduledManeuvers(result,['viewpoint']),
      interrupted:tracePolicies.some(policy=>(result?.reports?.[policy]?.episodes||[]).some(episode=>interrupted(episode)>0))};
    this.$('#bc-maneuver-details').hidden=!maneuvers;
    const rows=[['Safety violations','safety','0'],
      ['Coverage (qualification)','unique_coverage_fraction',criterion('minimum_coverage',value=>`> ${value*100}%`)],
      ['Standoff MAE','standoff_mae_m',criterion('maximum_standoff_mae_m',atMost(' m'))],
      ['Pointing error (95th percentile)','p95_pointing_error_deg',criterion('maximum_pointing_p95_deg',atMost('°'))],
      ['Hover / Continue','hover_continue','All requested cycles complete'],
      ['Abort / Return','abort_return','All requested cycles complete'],
      ['Viewpoint goals','viewpoint','All planned goals reached or replaced as planned'],
      ['User-interrupted requests','interrupted','Counted separately · not a failure'],
      ['Translation impulse','translation_effort_ns','Compare · N·s']].filter(([,key])=>shown[key]??true);
    const details=[['Abort response','abort_response_time_s',criterion('maximum_abort_seconds',atMost(' s'))],
      ['Hover settle time','hover_settle',criterion('maximum_hover_settle_seconds',atMost(' s'))],
      ['Hover terminal hold','hover_hold',criterion('hover_hold_seconds',value=>`≥ ${number(value,2)} s`)]];
    const valueFor=(episodes,key)=>{
      if(!episodes.length)return '—';
      const group=key.startsWith('hover_')?'hover_continue':key==='abort_response_time_s'?'abort_return':null;
      if(groups.includes(key)){
        const states=episodes.map(episode=>episode.maneuver_outcomes?.[key]?.status||'unknown');
        if(states.includes('fail'))return 'Fail';
        if(states.includes('unknown'))return 'Not recorded';
        return states.some(state=>state==='pass'||state==='pass_interrupted')?'Pass':'N/A';
      }
      if(key==='interrupted'){
        const count=episodes.reduce((sum,episode)=>sum+interrupted(episode),0);
        return count?`${count} request${count===1?'':'s'}`:'None';
      }
      if(group&&episodes.every(episode=>episode.maneuver_outcomes?.[group]?.status==='not_applicable'))return 'N/A';
      // Settle and hold limits apply only to Hover segments that were not interrupted by a planned command.
      const raw=key==='hover_settle'||key==='hover_hold'?
        episodes.flatMap(episode=>(episode.hover_segments||[]).filter(segment=>!segment.interrupted)
          .map(segment=>key==='hover_settle'?segment.settle_s:segment.stable_s)):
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
    const policies=tracePolicies,names=tracePolicies.map(policy=>traceNames[policy]);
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

  // ---- Stage 5: verdict, per-seed traces and the live hand-off ----
  // check is the model-check label of a check task, or false for a training task.
  renderValidation(task,result,batch,check,label){
    const view=validationView(result),region=regionChecks.includes(task?.purpose),receipt=region?task.region_check:null;
    // A region-check task shows its own receipt; a training task's final batch shows the latest checks of its model.
    const finalBatch=batch==='final'&&!check&&!!result?.model?.path;
    const checks=region?{[task.purpose]:receipt}:finalBatch?Object.fromEntries(regionChecks.map(purpose=>
      [purpose,this.modelReceipt(purpose,result.model.path)])):{};
    this.updateStats('validate',view.tiles,view.notes);
    // A receipt row is one teacher flight, plus a BC flight where the teacher passed.
    const flights=(receipt?.cases||[]).reduce((sum,row)=>sum+tracePolicies.filter(policy=>row[policy]).length,0);
    if(region)this.progress('validate',flights,flights,'region check flights');
    else this.progress('validate',result?result.scenarios.length:0,result?.scenarios.length||this.settings.validation_episodes,'paired scenarios');
    this.renderMatrix(result);
    for(const id of ['#bc-flight-checks','#bc-comparisons'])this.$(id).hidden=region;
    // A model check has a single recorded batch, so its title alone names it.
    this.panel('validate').querySelector('.bc-result-heading h3').textContent=check||
      (result?`Flight qualification · ${label}`:'Flight qualification');
    const verdictText=view.verdict??(receipt?.qualified===true?'Qualified':receipt?.qualified===false?'Rejected':null);
    const verdict=this.$('#bc-validation-verdict');verdict.hidden=!verdictText;verdict.textContent=verdictText||'';
    verdict.dataset.verdict=(verdictText||'').toLowerCase();
    this.$('#bc-validation-scope').textContent=[view.scope,...regionChecks.filter(purpose=>checks[purpose]).map(purpose=>
      `${checkPurposes[purpose].toLowerCase()} ${regionCheckTable(purpose,checks[purpose]).scope}`)].filter(Boolean).join(' · ');
    this.renderCapabilities(result,finalBatch);
    this.renderRegionChecks(checks);
    const key=task&&result?`${taskKey(task)}|${batch}`:null;
    if(key!==this.traceKey){this.traceKey=key;this.traceSeed=0;}
    this.validation={task,result};
    if(this.stage==='validate')void this.ensureTraces();
    this.renderValidationTraces();
  }
  renderCapabilities(result,show){
    // Pipeline capabilities come from the model record, else from the comparison; region checks only from the record.
    const node=this.$('#bc-capabilities');node.hidden=!show;
    if(!show){node.replaceChildren();return;}
    const support=this.data.model_summaries?.[result.model.path]?.maneuver_support;
    const tags=capabilityTags(support?.capabilities||result.capabilities,this.data.capability_labels);
    node.replaceChildren(element('span','bc-muted','Capabilities'),...tags.map(tag=>{
      const item=element('span','bc-capability',`${tag.label} · ${capabilityStates[tag.state]}`);
      item.dataset.state=tag.state;return item;}));
  }
  renderRegionChecks(checks){
    const node=this.$('#bc-region-results'),shown=regionChecks.filter(purpose=>checks?.[purpose]);
    node.hidden=!shown.length;node.replaceChildren(element('h4','','Region checks · CPU physics'));
    const tone=text=>String(text).startsWith('Pass')?'bc-pass':String(text).startsWith('Fail')?'bc-error':'';
    for(const purpose of shown){
      const receipt=checks[purpose],table=regionCheckTable(purpose,receipt);
      node.append(element('p',receipt.qualified===false?'bc-error':'bc-muted',
        `${checkPurposes[purpose]} · ${table.scope} · ${table.verdict}${receipt.reason?' · '+receipt.reason:''}`),
        matrixTable(table.columns,table.rows,tone));
    }
  }
  async ensureTraces(){
    // One request per recorded comparison; the 4 s poll only redraws what is already loaded. A failed request
    // (for example while the API restarts) is retried after 15 s; the server's own "unavailable" answer is final.
    const key=this.traceKey,known=key?this.traces.get(key):null;
    if(!key||known&&!(known.state==='failed'&&Date.now()-known.at>15000))return;
    this.traces.set(key,{state:'loading'});this.renderValidationTraces();
    const [id,batch]=key.split('|');
    try{
      const value=await this.request(`/api/learning/${id}/validation-traces?batch=${batch}`);
      this.traces.set(key,value.available?{state:'ready',value}:{state:'unavailable',reason:value.reason});
    }catch(error){this.traces.set(key,{state:'failed',reason:error.message,at:Date.now()});}
    while(this.traces.size>4)this.traces.delete(this.traces.keys().next().value);
    this.renderValidationTraces();
  }
  renderValidationTraces(){
    const result=this.validation?.result,cases=result?.scenarios||[];
    this.$('#bc-validation-traces').hidden=!result;
    const entry=this.traceKey?this.traces.get(this.traceKey):null,traces=entry?.state==='ready'?entry.value:null;
    this.traceSeed=Math.max(0,Math.min(this.traceSeed||0,cases.length-1));
    const picker=this.$('#bc-seed-picker'),pickerKey=`${this.traceKey}|${cases.length}`;
    if(picker.dataset.key!==pickerKey){
      picker.dataset.key=pickerKey;
      // A few seeds are buttons; a larger assessment lists them by family in one select that names BC failures.
      this.seedSelect=cases.length>seedButtons?element('select','bc-seed-select'):null;
      if(this.seedSelect){
        const list=this.seedSelect,failed=new Set((result.reports?.bc?.episodes||[]).filter(e=>e.feasible===false)
          .map(e=>`${e.scenario}|${e.seed}`));
        list.id='bc-seed-select';list.setAttribute('aria-label','Paired seed');
        for(const family of new Set(cases.map(c=>caseFamily(c.name)))){
          const group=element('optgroup');group.label=labels[family]||family;
          cases.forEach((c,i)=>{if(caseFamily(c.name)===family)group.append(new Option(`#${i+1} · seed ${c.seed}${
            failed.has(`${c.name}|${c.seed}`)?' · BC not qualified':''}`,String(i)));});
          list.append(group);
        }
      }
      picker.replaceChildren(...(this.seedSelect?[this.seedSelect]:cases.map((c,i)=>{
        const button=element('button','bc-seed',String(i+1));button.type='button';
        button.dataset.action='seed';button.dataset.seed=String(i);button.title=`${c.name} · seed ${c.seed}`;return button;})));
    }
    if(this.seedSelect)this.seedSelect.value=String(this.traceSeed);
    else picker.querySelectorAll('button').forEach((button,i)=>button.setAttribute('aria-pressed',String(i===this.traceSeed)));
    const selected=cases[this.traceSeed],family=selected?caseFamily(selected.name):null;
    // Thin coverage lines follow the selected seed's family: assessments interleave families of different shape.
    const peers=cases.filter((c,i)=>i!==this.traceSeed&&caseFamily(c.name)===family).length;
    const watch=this.$('#bc-watch-seed');watch.textContent=`Watch seed #${this.traceSeed+1} live →`;
    watch.disabled=!result?.model?.path||!selected;
    this.$('#bc-trace-status').textContent=!result?'':!entry||entry.state==='loading'?'Loading per-seed recorded telemetry…':
      traces?`Seed ${selected?.seed} · ${selected?.name} · recorded every ${traces.stride_steps} steps. Thin lines: ${peers} other ${
        labels[family]||family} seed${peers===1?'':'s'}; dotted lines: each policy's qualification time.`:
      `Per-seed curves unavailable: ${entry.reason}. The three charts below show the stored first-episode curves of teacher and BC.`;
    const signature=[this.traceKey,entry?.state,this.traceSeed].join('|');
    if(signature===this.traceSignature)return;
    this.traceSignature=signature;
    const units={standoff_error_m:'m',speed_mps:'m/s',camera_pointing_error_deg:'deg'};
    for(const key of ['validation_coverage','validation_effort'])
      this.charts[key].emptyLabel=traces||!entry||entry.state==='loading'?'No recorded results yet':'Per-seed curves unavailable';
    const viewpoint=this.$('#bc-validation-viewpoint');
    if(!traces){
      viewpoint.hidden=true;
      for(const key of ['validation_coverage','validation_effort'])this.charts[key].render([]);
      for(const key of Object.keys(units)){
        this.charts[key].xUnit='step';
        this.plot(key,tracePolicies.map(policy=>(result?.curves?.[policy]||[]).filter(row=>Number.isFinite(row[key]))
          .map(row=>({x:row.step,y:row[key]}))),tracePolicies.map(policy=>traceNames[policy]));
        this.chartCaption(key,`Teacher / BC · ${units[key]} · first recorded episode`);
      }
      return;
    }
    // A field that a v1 trace or a non-viewpoint episode does not carry yields no points.
    const series=(policy,index,field,scale=1)=>{
      const episode=traces.policies[policy].episodes[index],dt=traces.policies[policy].dt_s||.1;
      if(!episode?.[field])return [];
      return episode.step.map((step,k)=>({x:step*dt,y:episode[field][k]==null?null:episode[field][k]*scale,step}))
        .filter(point=>point.y!==null);
    };
    // v2 traces list the selected seed's recorded events; each policy's letters sit on their own label row.
    const events=(policy,row)=>{const dt=traces.policies[policy].dt_s||.1;
      return (traces.policies[policy].episodes[this.traceSeed]?.events||[]).flatMap(event=>{
        const label=eventMarks[event.name]||(String(event.name).endsWith('_failed_event')?'×':null);
        return label?[{x:event.step*dt,label,color:policyColor(policy),row}]:[];});};
    const marks=tracePolicies.flatMap((policy,i)=>events(policy,2+i));
    const timing=policy=>(result.reports?.[policy]?.episodes||[]).find(e=>e.seed===selected.seed)?.timings?.coverage_seconds;
    const coverage=[];
    for(const policy of tracePolicies)cases.forEach((c,i)=>{if(i!==this.traceSeed&&caseFamily(c.name)===family)coverage.push({id:`${policy}-${i}`,
      label:`${traceNames[policy]} · ${c.seed}`,color:policyColor(policy),width:1,opacity:.18,data:series(policy,i,'unique_coverage_fraction',100)});});
    for(const policy of tracePolicies)coverage.push({id:policy,label:traceNames[policy],color:policyColor(policy),
      width:policy==='teacher'?3.2:1.8,opacity:policy==='teacher'?.6:1,data:series(policy,this.traceSeed,'unique_coverage_fraction',100)});
    // Pure viewpoint cases carry no whole-vehicle coverage requirement, so they draw no target line; nor does a
    // coverage limit known to neither the comparison nor the server.
    const coverageLimit=selected.coverage_required===false?null:this.acceptanceLimit(result,'minimum_coverage');
    this.charts.validation_coverage.render(coverage,{threshold:Number.isFinite(coverageLimit)?coverageLimit*100:null,
      markers:[...tracePolicies.map((policy,row)=>({x:timing(policy),label:`${traceNames[policy]} ${number(timing(policy),1)} s`,
        color:policyColor(policy),row})),...marks]});
    this.chartCaption('validation_coverage',`Teacher / BC · % · recorded unique coverage · seed ${selected.seed}${marks.length?
      ' · H hold, C continue, A abort, R return, V goal done, V! goal timed out, → replaced, × failed':''}`);
    this.charts.validation_effort.render(tracePolicies.map(policy=>({id:policy,label:traceNames[policy],color:policyColor(policy),
      width:policy==='teacher'?3.2:1.6,opacity:policy==='teacher'?.55:1,data:series(policy,this.traceSeed,'cumulative_translation_effort_ns')})));
    this.chartCaption('validation_effort',`Teacher / BC · N·s · recorded translation effort · seed ${selected.seed}`);
    const goal=field=>tracePolicies.map(policy=>({id:policy,label:traceNames[policy],color:policyColor(policy),
      width:policy==='teacher'?3.2:1.6,opacity:policy==='teacher'?.55:1,data:series(policy,this.traceSeed,field)}));
    const arc=goal('viewpoint_arc_m'),goalMarks=tracePolicies.flatMap((policy,i)=>events(policy,i)).filter(mark=>mark.label.startsWith('V'));
    viewpoint.hidden=!arc.some(set=>set.data.length);
    if(!viewpoint.hidden){
      this.charts.validation_viewpoint_arc.render(arc,{markers:goalMarks});
      this.chartCaption('validation_viewpoint_arc',`Teacher / BC · m · arc length to the active viewpoint goal · seed ${selected.seed}`);
      this.charts.validation_viewpoint_attitude.render(goal('viewpoint_attitude_error_deg'),{markers:goalMarks});
      this.chartCaption('validation_viewpoint_attitude',`Teacher / BC · deg · attitude error to the goal view · seed ${selected.seed}`);
    }
    const difference=traces.bc_minus_teacher[this.traceSeed],dt=traces.policies.bc.dt_s||.1;
    for(const key of Object.keys(units)){
      this.charts[key].xUnit='s';
      this.charts[key].render([{id:'bc',label:'BC − teacher',color:policyColor('bc'),width:1.4,
        data:difference.step.map((step,k)=>({x:step*dt,y:difference[key][k],step})).filter(point=>point.y!=null)}],{baseline:0});
      this.chartCaption(key,`BC − teacher · ${units[key]} · seed ${selected.seed}`);
    }
  }
  watchLive(){
    const result=this.validation?.result,selected=(result?.scenarios||[])[this.traceSeed];
    if(result?.model?.path)this.live={...this.live,model:result.model.path,seed:selected?String(selected.seed):'',custom:'',
      steps:result.episode_budget?.steps?String(result.episode_budget.steps):''};
    this.selectStage('live');this.node.scrollIntoView({behavior:'smooth'});
  }

  // ---- DAgger effect ----
  daggerComparison(task,refined){
    // The same pipeline task's Stage 5, or a separate Stage 5 task that validated this DAgger task's refined model.
    if(task?.validate_progress?.dagger_comparison)return task.validate_progress;
    const sha=refined?.metadata_sha256?.['policy.pt'];
    if(!refined?.path&&!sha)return null;
    return (this.data.tasks||[]).filter(other=>!checkPurposes[other.purpose]&&other.validate_progress?.dagger_comparison)
      .find(other=>taskModel(other)===refined?.path||sha&&other.inputs?.model?.metadata_sha256?.['policy.pt']===sha)
      ?.validate_progress||null;
  }
  renderDaggerEffect(task,refined){
    const section=this.$('#bc-dagger-effect');if(!section)return;
    const comparison=this.daggerComparison(task,refined),effect=daggerEffect(comparison);
    const rounds=task?.dagger_progress?.round_results||task?.dagger_result?.rounds||[];
    const signature=[taskKey(task||{}),comparison?.model?.path,effect?.cases,rounds.length].join('|');
    if(signature===this.daggerEffectSignature)return;
    this.daggerEffectSignature=signature;
    section.hidden=!task;
    this.$('#bc-dagger-effect-note').textContent=effect?`Stage 5 flew the model DAgger started from (before) and the `+
      `refined model (after) on the same ${effect.cases} paired seeds as the teacher. Gaps are % differences from the `+
      'teacher; closer to 0 is better.':'Stage 5 compares the model before and after DAgger on the same seeds. '+
      'Validate the refined model to see the effect.';
    this.$('#bc-dagger-effect-table tbody').replaceChildren(...daggerEffectRows(effect).map(([label,before,after,change,better])=>{
      const row=element('tr');row.append(element('td','',label),element('td','',before),element('td','',after),
        element('td',better===true?'bc-better':better===false?'bc-worse':'',change));return row;}));
    this.$('#bc-dagger-effect-table').closest('.bc-table-wrap').hidden=!effect;
    this.$('.bc-effect-charts').hidden=!effect;
    if(effect){
      renderGapChart(this.$('#bc-chart-dagger_time'),effect.before.time,effect.after.time,policyColor('bc'),effect.groups);
      renderGapChart(this.$('#bc-chart-dagger_impulse'),effect.before.impulse,effect.after.impulse,policyColor('bc'),
        effect.groups);
    }
    // Per-round summary: open while Stage 5 has not compared the refined model, folded once it has.
    const details=this.$('#bc-dagger-rounds');details.hidden=!rounds.length;details.open=!effect;
    // The overview sends each round's BC rollout as its counts {episode_count, qualified} (overview_view); a full
    // record (an API that predates them) has no qualified count and shows —.
    details.querySelector('tbody').replaceChildren(...rounds.map(round=>{
      const rollout=round.rollout,row=element('tr'),samples=value=>Number.isFinite(value)?
        value.toLocaleString('en-US'):'—';
      row.append(element('td','',String(round.round)),element('td','',rollout?.episode_count&&
        Number.isFinite(rollout.qualified)?`${rollout.qualified} / ${rollout.episode_count}`:'—'),
        element('td','',samples(round.new_samples)),element('td','',samples(round.training_samples)),
        element('td','',number(round.validation_mse,6)));
      return row;}));
  }

  // ---- Live flight view ----
  buildLiveFields(){
    const fields=this.fields('live');
    for(const [key,label,options] of [['policy','Policy',[['bc','BC model'],['teacher','Teacher (Scripted)']]],['model','Model',[]],['seed','Seed',[]]]){
      const n=element('label','bc-field',label),select=document.createElement('select');select.dataset.live=key;
      options.forEach(([value,text])=>select.append(new Option(text,value)));n.append(select);fields.append(n);
    }
    for(const [key,label] of [['custom','Custom seed'],['steps','Steps']]){
      const n=element('label','bc-field',label),input=document.createElement('input');
      input.type='number';input.min=key==='custom'?'0':'1';input.step='1';input.dataset.live=key;n.append(input);fields.append(n);
    }
    fields.append(element('p','bc-muted','Steps default to the Stage 5 case budget. Scheduled maneuvers and viewpoint goals are not replayed.'));
    const handoff=element('label','bc-check');handoff.innerHTML='<input type="checkbox" id="bc-u2-handoff"> Export U2 during live flight';
    fields.append(handoff);
    const history=element('label','bc-check');
    history.innerHTML='<input type="checkbox" data-live="region_history"> Record 8-region coverage';fields.append(history);
    // Step 6 owns its region controls: the sidebar's data-segment-region boxes belong to the Scripted page.
    const regions=element('fieldset','bc-live-regions');
    regions.innerHTML='<legend>Component inspection</legend><label class="bc-field">Inspection<select data-live="inspection_mode"><option value="total_nbv">Total NBV</option><option value="segment_total_nbv">Regional inspection</option></select></label><div class="bc-region-grid" aria-label="Component regions"></div><p class="bc-muted">Required coverage 95 % per region (the checked value). Each selected region starts at 0 % and ends with a Hover.</p><div class="bc-live-region-actions"><button class="bc-secondary" type="button" data-action="live-region" disabled>Start regional inspection</button><button class="bc-secondary" type="button" data-action="live-total" disabled>Switch to Total NBV</button></div><p class="bc-muted" id="bc-live-region-status" role="status" aria-live="polite"></p>';
    const grid=regions.querySelector('.bc-region-grid');
    for(const name of regionNames){
      const label=element('label','bc-check'),box=document.createElement('input');box.type='checkbox';
      box.dataset.liveRegion=name;box.checked=true;label.append(box,document.createTextNode(regionLabel(name)));grid.append(label);
    }
    fields.append(regions);
    const maneuvers=element('p','bc-muted');maneuvers.id='bc-live-maneuvers';fields.append(maneuvers);
    fields.append(element('div','bc-inherit-card','One live session at a time. Close the session before switching between teacher and BC or to another model. Live flights cannot start while a learning job runs.'));
    // Step 6's card sits in the sidebar above Abort and Hover (shown only in BC mode at Step 6); the main view keeps
    // the Stage 5 reference and the charts. Its controls report to the same handlers as the rest of the workbench.
    const abort=this.root?.querySelector('#ja-abort-heading')?.closest('section');
    if(abort){
      this.liveCard=element('section','bc-live-sidebar');this.liveCard.setAttribute('aria-label',liveTitle);
      this.liveCard.append(this.panel('live').querySelector('.bc-configuration'));abort.before(this.liveCard);
      // app.js treats sidebar inputs as its own run form; the card's input and change events stop here.
      this.liveCard.addEventListener('click',event=>this.click(event));
      for(const type of ['input','change'])this.liveCard.addEventListener(type,event=>{event.stopPropagation();this[type](event);});
    }
  }
  isLiveFlight(flight){return !!flight&&!!this.liveRunIds?.has(flight.id);}
  adoptLiveFlight(flight){if(flight)(this.liveRunIds??=new Set()).add(flight.id);}
  // The BC workspace shows BC flights and teachers flown from Step 6; a teacher there is a Scripted run.
  ownsFlight(flight){return !!flight&&(flight.config?.controller==='bc'||this.isLiveFlight(flight));}
  flightPolicy(flight){return flight?.config?.controller==='bc'?'bc':'teacher';}
  liveModel(){return this.live?.model||this.data.artifacts?.find(artifact=>artifact.kind==='model')?.path||'';}
  liveRequest(){
    const path=this.liveModel();if(!path)throw Error('Choose a saved BC model first.');
    const body={path,policy:this.live.policy||'bc',u2_handoff:this.getHandoff()};
    // Region keys are sent only for a regional start; the server fixes its 95 % target and continuous mode.
    const segment=this.live.inspection_mode==='segment_total_nbv';
    if(segment){
      if(!this.live.segment_regions?.length)throw Error('Choose at least one region.');
      Object.assign(body,{inspection_mode:'segment_total_nbv',segment_regions:[...this.live.segment_regions]});
    }
    // The box decides 8-region recording: always on for a regional start, the user's choice for a Total start where
    // the model's scene has component regions, and off elsewhere.
    body.region_history=segment||this.liveRegionsAvailable===true&&!!this.live.region_history;
    for(const [field,value] of [['seed',this.live.seed==='custom'?this.live.custom:this.live.seed],['steps',this.live.steps]]){
      if(value===''||value==null)continue;
      const parsed=Number(value);if(!Number.isInteger(parsed))throw Error(`Live flight ${field} must be a whole number.`);
      body[field]=parsed;
    }
    return body;
  }
  renderLive(){
    if(!this.panel('live')||!this.live)return;
    const live=this.live,models=(this.data.artifacts||[]).filter(artifact=>artifact.kind==='model');
    if(!live.model&&models.length)live.model=models[0].path;
    const model=this.$('[data-live="model"]');
    model.replaceChildren(...models.map(artifact=>new Option(modelLabel(artifact)+' · '+artifact.path,artifact.path)));
    if(live.model&&!models.some(artifact=>artifact.path===live.model))model.append(new Option('Saved model · '+live.model,live.model));
    if(!model.options.length)model.append(new Option('No saved model yet',''));
    model.value=live.model;
    this.$('[data-live="policy"]').value=live.policy;
    const assessment=modelAssessment(this.data.tasks,live.model),cases=assessment?.scenarios||[];
    const seed=this.$('[data-live="seed"]');
    seed.replaceChildren(new Option('Model default seed',''),...cases.map((c,i)=>new Option(
      `#${i+1} · ${labels[caseFamily(c.name)]||c.name} · ${c.seed}`,String(c.seed))),new Option('Custom seed…','custom'));
    if(live.seed&&live.seed!=='custom'&&!cases.some(c=>String(c.seed)===live.seed))seed.append(new Option(`Seed ${live.seed}`,live.seed));
    seed.value=live.seed;
    const custom=this.$('[data-live="custom"]'),steps=this.$('[data-live="steps"]');
    custom.closest('label').hidden=live.seed!=='custom';
    if(document.activeElement!==custom)custom.value=live.custom;
    steps.placeholder=assessment?.episode_budget?.steps?String(assessment.episode_budget.steps):'Saved budget';
    if(document.activeElement!==steps)steps.value=live.steps;
    const summary=this.data.model_summaries?.[live.model],support=summary?.maneuver_support;
    const teacher=live.policy==='teacher',regional=summary?.segment_available===true;
    // Teacher and BC model alike start in a region and take region commands wherever the model's scene allows
    // Segment NBV; a BC model's check states below are information only.
    if(!regional&&live.inspection_mode==='segment_total_nbv')live.inspection_mode='total_nbv';
    const segment=live.inspection_mode==='segment_total_nbv';
    this.$('[data-live="inspection_mode"]').value=live.inspection_mode||'total_nbv';
    this.$('[data-live="inspection_mode"] option[value="segment_total_nbv"]').disabled=!regional;
    // The region choices stay on screen; in a scene without regions they are disabled and the region status says so.
    this.liveRegionsAvailable=regional;
    this.$('.bc-live-regions').hidden=false;
    this.$$('[data-live-region]').forEach(box=>box.checked=(live.segment_regions||[]).includes(box.dataset.liveRegion));
    this.renderLiveCommands(this.liveFlight);
    // Step 6 shows no verification status: Stage 5 reports each family's checks, and every control stays usable.
    this.$('#bc-live-maneuvers').textContent=teacher
      ?'The teacher is the Scripted controller: '+(regional?'Hover, Abort and regional inspection work as on the Scripted page.'
        :'Hover and Abort work as on the Scripted page. This model’s scene has no regional inspection.')
      :'';
    const chosen=live.seed==='custom'?live.custom:live.seed,index=cases.findIndex(c=>String(c.seed)===String(chosen));
    const seedText=index<0?(chosen?String(chosen):'Default'):`#${index+1} · ${cases[index].seed}`;
    this.panel('live').querySelector('.bc-result-heading h3').textContent=segment?'Region check reference':'Stage 5 reference';
    if(segment){
      // A regional start is referenced by the model's region check, not by the Stage 5 Total times.
      const receipt=this.modelReceipt('region_static',live.model);
      const flights=(receipt?.cases||[]).filter(row=>(live.segment_regions||[]).includes(row.regions?.[0]));
      const tally=policy=>{const flown=flights.filter(row=>row[policy]);
        return flown.length?`${flown.filter(row=>row[policy].passed===true).length} / ${flown.length}`:'—';};
      this.statLabels('live',['Region check · teacher','Region check · BC','Seed']);
      this.updateStats('live',[tally('teacher'),tally('bc'),seedText]);
      this.$('#bc-live-note').textContent=receipt?`Passed region-check flights for the selected regions (CPU physics${
        receipt.seeds?.length?`, seeds ${receipt.seeds.join(' / ')}`:''}). A live flight is a new flight; its result can differ.`
        :'No region check is recorded for this model.';
    }else{
      const reference=policy=>index<0?null:(assessment.reports?.[policy]?.episodes||[]).find(e=>e.seed===cases[index].seed);
      const seconds=episode=>Number.isFinite(episode?.timings?.coverage_seconds)?`${number(episode.timings.coverage_seconds,1)} s`:'—';
      const impulse=episode=>Number.isFinite(episode?.task_completion?.translation_impulse_ns)
        ?`${number(episode.task_completion.translation_impulse_ns,0)} N·s`:'—';
      this.statLabels('live',['Stage 5 · teacher','Stage 5 · BC','Seed']);
      this.updateStats('live',[seconds(reference('teacher')),seconds(reference('bc')),seedText]);
      const recorded={gpu_batch:'the GPU batch',process:'CPU physics'}[assessment?.flight_backend];
      this.$('#bc-live-note').textContent=index<0?'Stage 5 reference numbers appear for one of the model’s paired seeds.'
        :`Times to the 95 % target; impulse to the target: teacher ${impulse(reference('teacher'))}, BC ${impulse(reference('bc'))}. `+
         `A live flight runs single-environment CPU physics${recorded&&recorded!=='CPU physics'?`, while Stage 5 used ${recorded}`:''}, `+
         'so its numbers are close to, but not the same as, the Stage 5 assessment.';
    }
    const state=this.isFlightActive()?'Flying':live.model?'Ready':'No model';
    this.$('#bc-live-state').textContent=state;this.$('[data-step="live"] .bc-step-state').textContent=state;
  }
  renderLiveCommands(flight){
    // In-flight region commands follow the server's available_flight_commands alone: it lists inspection_task only
    // for a running flight in INSPECT or HOVER under automatic control with regions available. The acknowledgement
    // and task label read like the Scripted page's.
    if(!this.live)return;
    const child=this.ownsFlight(flight)?flight.children?.find(c=>c.scene==='group1')||flight.children?.[0]:null;
    const status=child?.status,latest=status?.latest,commands=status?.available_flight_commands||[];
    const running=status?.state==='running',regional=latest?.inspection_mode==='segment_total_nbv';
    this.liveCanApply=!this.liveCommandBusy&&commands.includes('inspection_task');
    const start=this.$('[data-action="live-region"]'),total=this.$('[data-action="live-total"]');
    if(start)start.disabled=!this.liveCanApply||!this.live.segment_regions?.length;
    if(total)total.disabled=!this.liveCanApply||!regional;
    this.$$('[data-live-region]').forEach(box=>box.disabled=this.isFlightActive()?!this.liveCanApply:!this.liveRegionsAvailable);
    // In flight the history box shows whether this flight records 8-region coverage and toggles it while the server
    // lists region_history, as the Scripted page's box does.
    this.liveCanRecord=!this.liveCommandBusy&&commands.includes('region_history');
    this.liveRecording=!child?null:latest?latest.region_history_enabled===true:flight.config?.region_history_enabled===true;
    this.renderLiveHistory();
    const node=this.$('#bc-live-region-status');if(!node)return;
    const ack=status?.operator?.last_flight_command||child?.manifest?.runtime?.last_flight_command;
    const reply=['inspection_task','region_history'].includes(ack?.command)?
      (ack.command==='region_history'?' · 8-region recording':'')+(ack.accepted?(ack.queued?' · Request queued':
        ' · Request applied'):` · ${ack.reason||'Request rejected'}`):'';
    node.textContent=!running&&this.liveRegionsAvailable===false?'This model’s scene has no component regions.'
      :!running?(this.live.inspection_mode==='segment_total_nbv'?'The selected regions are inspected from takeoff.'
      :'Choose regions, then start a regional inspection during the flight.')
      :(regional?`Regional · ${latest.active_region?regionLabel(latest.active_region):'Selecting region'} · ${
        inspectionStatus(latest.region_visit_status||latest.inspection_task_status||'pending')}`
        :latest?.inspection_mode==='total_nbv'?'Total NBV active':'Waiting for flight state')+reply+
        (this.liveCommandNote&&this.liveCommandNote.flight===flight.id?this.liveCommandNote.text:'');
  }
  renderLiveHistory(){
    // Record 8-region coverage: before a flight the box is the choice (on by default, forced for a regional start,
    // off where the model's scene has no regions); during this workspace's flight it is that flight's recorded state.
    // Any other active flight leaves the choice shown, locked.
    const box=this.$('[data-live="region_history"]');if(!box||!this.live)return;
    const flying=this.isFlightActive();
    if(flying&&this.liveRecording!==null){box.checked=!!this.liveRecording;box.disabled=!!this.busy||!this.liveCanRecord;return;}
    const segment=this.live.inspection_mode==='segment_total_nbv';
    box.checked=this.liveRegionsAvailable===true&&(!!this.live.region_history||segment);
    box.disabled=flying||!!this.busy||this.liveRegionsAvailable!==true||segment;
  }
  sendInspectionTask(mode){
    // Same control body as the Scripted page; the core SegmentTask default supplies the checked 95 % target.
    const regional=mode==='segment_total_nbv';
    return this.sendLiveCommand(this.liveCanApply,{command:'inspection_task',mode,
      ...(regional?{regions:[...this.live.segment_regions]}:{})},regional?'New regional inspection':'Total NBV');
  }
  sendRegionHistory(enabled){
    // Same control body as the Scripted page's history box; the worker applies it at a control boundary.
    return this.sendLiveCommand(this.liveCanRecord,{command:'region_history',enabled},
      `8-region recording ${enabled?'on':'off'}`);
  }
  async sendLiveCommand(allowed,body,label){
    // A refused click leaves the controls as the flight reports them (the history box snaps back).
    const flight=this.liveFlight;if(!flight||!allowed){this.renderLiveCommands(flight);return;}
    this.liveCommandBusy=true;this.liveCommandNote=null;this.renderLiveCommands(flight);
    try{
      await this.request(`/api/runs/${flight.id}/control`,body);
      this.message(`${label} requested · awaiting worker confirmation`);
    }catch(error){this.liveCommandNote={flight:flight.id,text:` · ${error.message}`};this.message(error.message,true);}
    finally{this.liveCommandBusy=false;this.renderLiveCommands(this.liveFlight);}
  }
  renderLiveTelemetry(rows,flight){
    // Rows are the shared poll's recorded telemetry for the selected flight; only BC and Step 6 teacher flights count.
    if(!this.charts?.live_coverage)return;
    if(flight?.id!==this.liveRowsFlight?.id)this.liveCoverageView='total';    // each flight opens on total coverage
    this.liveRows=rows;this.liveRowsFlight=flight;                           // the coverage view switch redraws them
    const own=this.enabled&&this.ownsFlight(flight);
    const shown=own?rows||[]:[],last=shown.at(-1);
    // A stopped flight writes no final row, so its state joins the signature and ends the regional legend.
    const state=own?(flight.children?.find(child=>child.scene==='group1')||flight.children?.[0])?.status?.state:null;
    const signature=[own&&flight.id,shown.length,last?.step,last?.episode_id,this.liveCoverageView,state].join('|');
    if(signature===this.liveSignature)return;
    this.liveSignature=signature;
    const policy=this.flightPolicy(flight),xmax=last?simTime(last):undefined;
    const series=data=>data.length?[{id:policy,label:traceNames[policy],color:policyColor(policy),data}]:[];
    this.renderLiveCoverage(shown,own?flight:null,xmax,series);
    this.renderLiveInspection(shown,state);
    this.charts.live_standoff.render(series(chartSeries(shown,'error')),{xmax});
    this.charts.live_pointing.render(series(chartSeries(shown,'pointing')),{xmax});
    // The shared row store keeps each row's running translation effort, so thinned long flights stay exact.
    this.charts.live_effort.render(series(shown.filter(row=>Number.isFinite(row.cumulative_translation_effort_ns)&&
      Number.isFinite(simTime(row))).map(row=>({x:simTime(row),y:row.cumulative_translation_effort_ns,step:row.step}))),{xmax});
    // Speed relative to the fixed target, against the flight's configured speed limit (dashed).
    const limit=flight?.config?.mission?.velocity_limit_mps;
    this.charts.live_speed.minimumHigh=Number.isFinite(limit)?limit*1.1:1;
    this.charts.live_speed.render(series(chartSeries(shown,'speed')),{xmax,baseline:Number.isFinite(limit)?limit:null});
    this.chartCaption('live_speed',Number.isFinite(limit)?`m/s · dashed line: speed limit ${number(limit,2)} m/s`:'m/s');
  }
  renderLiveCoverage(shown,flight,xmax,series){
    // Left card: the flight's total coverage, or the eight-region coverage it records while Record 8-region coverage
    // is on (from takeoff or switched on in flight). A flight that records none keeps the 8 regions view locked.
    const last=shown.at(-1),regions=regionHistorySeries(shown),recorded=regions.some(region=>region.data.length);
    const available=recorded||flight?.config?.region_history_enabled===true;
    const view=available&&this.liveCoverageView==='regions'?'regions':'total';
    this.$$('[data-action="live-coverage-view"]').forEach(button=>{
      button.setAttribute('aria-pressed',String(button.dataset.liveView===view));
      button.disabled=button.dataset.liveView==='regions'&&!available;
    });
    const card=this.charts.live_coverage.svg?.closest('.bc-chart');
    if(card){card.querySelector('h4').textContent=view==='regions'?'Eight-region coverage':'Total coverage';
      card.querySelector('p').textContent=view==='regions'?'Cumulative surface coverage · %':'Recorded unique coverage · %';}
    const legend=this.$('#bc-live-history-legend');
    if(view==='regions'){
      this.charts.live_coverage.emptyLabel='Waiting for the first component measurement';
      this.charts.live_coverage.render(recorded?regions:[],{xmax});
      legend.replaceChildren(...regions.map(region=>legendEntry(region.color,
        `${region.label} · ${Number.isFinite(region.value)?number(region.value*100,1)+'%':'—'}`)));
    }else{
      this.charts.live_coverage.emptyLabel='Waiting for flight telemetry';
      const coverage=envelope(shown,'unique_coverage_fraction')
        .filter(row=>Number.isFinite(row.unique_coverage_fraction)&&Number.isFinite(simTime(row)))
        .map(row=>({x:simTime(row),y:100*row.unique_coverage_fraction,step:row.step}));
      this.charts.live_coverage.render(series(coverage),{xmax,
        threshold:100*(Number.isFinite(last?.coverage_target)?last.coverage_target:.95)});
      legend.replaceChildren();
    }
    legend.hidden=view!=='regions';
    // Recorded rows carry no recording flag: recording is off now when the newest row has no region value at all.
    const off=recorded&&regionNames.every(name=>!Number.isFinite(last?.[name+'_sample_coverage']));
    this.$('#bc-live-history-note').textContent=!shown.length?'':
      !available?'8 regions: Record 8-region coverage is off for this flight (JWST or Solar scene).':
      view==='regions'?`Eight components · cumulative surface coverage of this flight${off?' · recording off':''}`:'';
  }
  renderLiveInspection(shown,state){
    // Right card: the latest regional inspection (one inspection task), each selected region's fresh coverage from 0 %
    // on a clock that starts with the task. A region's line begins when its turn comes; a later Start draws a new
    // inspection and Total NBV keeps the last one on screen. Rows after Total NBV keep the task id but leave
    // segment_total_nbv, so the task's own rows are its Segment NBV rows.
    const chart=this.charts.live_inspection,legend=this.$('#bc-live-inspection-legend'),note=this.$('#bc-live-inspection-note');
    const task=shown.findLast(row=>row.inspection_mode==='segment_total_nbv'&&freshRegionVisit(row)&&row.inspection_task_id>0);
    if(!task){
      chart.emptyLabel=shown.length?'Start a regional inspection to chart its regions':'Waiting for flight telemetry';
      chart.render([]);legend.hidden=true;legend.replaceChildren();note.textContent='';
      return;
    }
    const rows=shown.filter(row=>row.episode_id===task.episode_id&&row.inspection_task_id===task.inspection_task_id&&
      row.inspection_mode==='segment_total_nbv'&&freshRegionVisit(row));
    const first=rows[0],start=Number.isFinite(first.region_visit_start_step)?first.region_visit_start_step*first.dt_s:simTime(first);
    // The task is over at its own terminal status, after Total NBV, or when the flight stopped before a final row;
    // like the planner's deactivate(), every unfinished selected region then takes that end reason.
    const terminal=['timeout','terminated','stopped','interrupted','superseded'].includes(task.inspection_task_status)?
      task.inspection_task_status:null;
    const over=terminal||(shown.at(-1)!==task?'interrupted':flightEnded.has(state)?(state==='failed'?'failed':'stopped'):null);
    const markers=[],sets=[],entries=[];
    String(task.selected_regions||'').split('|').filter(Boolean).forEach(name=>{
      const color=regionColors[regionNames.indexOf(name)]||'#a0a8af';
      const visits=rows.filter(row=>row.active_region===name&&Number.isFinite(row.region_visit_coverage));
      let previous=null;
      const data=envelope(visits,'region_visit_coverage').map(row=>{
        const point={x:simTime(row)-start,y:100*row.region_visit_coverage,step:row.step,cycle:1,
          breakBefore:!!previous&&previous.region_visit_id!==row.region_visit_id};
        previous=row;return point;
      });
      const done=visits.find(row=>row.region_visit_completed_event);
      if(done)markers.push({x:simTime(done)-start,label:`${regionLabel(name)} done`,color,row:markers.length%3});
      if(data.length)sets.push({id:name,label:regionLabel(name),color,data});
      // The region in progress reads the newest task row; an earlier region keeps the state its own last row recorded.
      const status=done?'completed':!visits.length?over||'waiting':
        name!==task.active_region?visits.at(-1).region_visit_status||over||'interrupted':
        terminal?task.region_visit_status||terminal:over||task.region_visit_status||task.inspection_task_status||'pending';
      const value=visits.at(-1)?.region_visit_coverage;
      entries.push(legendEntry(color,`${regionLabel(name)} · ${Number.isFinite(value)?number(value*100,1)+'%':'—'} · ${
        status==='waiting'?'Waiting':inspectionStatus(status)}`));
    });
    const target=Number.isFinite(task.segment_coverage_target)?task.segment_coverage_target:.95;
    chart.emptyLabel='Waiting for the first region measurement';
    chart.render(sets,{xmax:simTime(rows.at(-1))-start,threshold:100*target,markers});
    legend.replaceChildren(...entries);legend.hidden=false;
    note.textContent=`${over?'Last regional inspection · ':''}Each region from 0 % when its turn comes · dashed line: ${
      number(target*100,0)} % target`;
  }
}

// Flight states after which no telemetry row follows (flight_tasks.TERMINAL).
const flightEnded=new Set(['completed','stopped','failed','cancelled','interrupted']);

// One legend row: a colour swatch and its text, as the Scripted page's region legend draws them.
function legendEntry(color,text){
  const entry=element('span'),swatch=element('i');swatch.style.background=color;entry.append(swatch,element('span','',text));
  return entry;
}
