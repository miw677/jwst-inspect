// Present recorded shared gate verdicts. Coverage and safety rules remain in the Python evaluator.
const sectionNames={common:'Common checks',total:'Total inspection',regional:'Regional inspection'};
const statusNames={passed:'Passed',failed:'Failed',incomplete:'Incomplete',not_applicable:'Not applicable',
  unavailable:'Unavailable',completed:'Completed',interrupted:'Interrupted',superseded:'Replaced',
  pending:'Pending',travelling:'Travelling',inspecting:'Inspecting',finishing:'Moving to final component view',
  stopped:'Stopped',timeout:'Timed out',terminated:'Terminated',no_valid_view:'No valid view'};
export const inspectionStatus=value=>statusNames[value]||value||'Unavailable';
const label=inspectionStatus;
const percent=value=>Number.isFinite(value)?(value*100).toFixed(1)+'%':'—';
function node(tag,text,className) {
  const item=document.createElement(tag);
  if(text!==undefined)item.textContent=text;
  if(className)item.className=className;
  return item;
}

// Rows are the evaluator's visit results, including visits ended without another telemetry step.
export function regionalGateRows(gate,history=null) {
  return (history?.tasks??gate?.sections?.regional?.tasks??[]).flatMap(task=>{
    const visits=task.visits?.length?task.visits:[null];
    return visits.map(visit=>({
      episode:task.episode_id,task:task.inspection_task_id,taskStatus:label(task.status),
      visit:visit?.region_visit_id,region:visit?.region?.replaceAll('_',' ')||'Not started',
      coverage:percent(visit?.coverage),target:percent(visit?.coverage_target??task.coverage_target??task.segment_coverage_target),
      counts:Number.isFinite(visit?.observed_count)&&Number.isFinite(visit?.sample_count)?
        `${visit.observed_count} / ${visit.sample_count}`:'—',
      status:label(visit?.status??task.status),coverageResult:visit?.coverage_passed===true?'Coverage passed':
        visit?.coverage_passed===false?'Coverage not met':null
    }));
  });
}

export function renderGate(container,gate,history=null) {
  const openChecks=new Set([...container.querySelectorAll('details[open]')].map(item=>item.dataset.section));
  container.replaceChildren();
  if(!gate) {
    container.append(node('p','Gate results are not available yet.','ja-hint'));
  } else {
    const qualification=gate.applicable===false?'Not applicable':gate.gate_green===true?'Passed':
      gate.gate_green===false?'Not passed':'Unavailable';
    container.append(node('h3',`Run gate · ${qualification}`,'ja-gate-heading'));
    if(gate.sections)renderSections(container,gate,openChecks);
    else container.append(node('p','Archived gate · section results were not recorded.','ja-hint'));
  }
  renderTaskTable(container,regionalGateRows(gate,history));
}

function renderSections(container,gate,openChecks) {
  const sections=node('div',undefined,'ja-gate-sections');
  for(const [key,title] of Object.entries(sectionNames)) {
    const section=gate.sections[key],card=node('article',undefined,'ja-gate-section');
    const status=node('div',label(section?.status),'ja-gate-status');status.dataset.status=section?.status||'unavailable';
    card.append(node('h3',title),status);
    if(section?.reason)card.append(node('p',section.reason));
    const entries=Object.entries(section?.checks||{});
    if(entries.length) {
      const details=node('details'),list=node('ul');details.dataset.section=key;details.open=openChecks.has(key);
      details.append(node('summary','Recorded checks'));
      for(const [check,passed] of entries)list.append(node('li',
        `${check.replaceAll('_',' ')} · ${passed===true?'Passed':passed===false?'Failed':'Not evaluated'}`));
      details.append(list);card.append(details);
    }
    sections.append(card);
  }
  container.append(sections);
}

function renderTaskTable(container,rows) {
  if(!rows.length)return;
  const wrapper=node('div',undefined,'ja-region-results'),table=node('table'),head=node('thead'),heading=node('tr');
  table.append(node('caption','Regional tasks and visits · all recorded episodes'));
  for(const text of ['Episode / Task','Region / Visit','Coverage','Target','Samples','Result']) {
    const cell=node('th',text);cell.scope='col';heading.append(cell);
  }
  head.append(heading);table.append(head);
  const body=node('tbody');
  for(const row of rows) {
    const tr=node('tr');
    for(const value of [`${row.episode??'—'} / ${row.task??'—'} · ${row.taskStatus}`,
      `${row.region} / ${row.visit??'—'}`,row.coverage,row.target,row.counts,
      row.coverageResult?`${row.status} · ${row.coverageResult}`:row.status])
      tr.append(node('td',value));
    body.append(tr);
  }
  table.append(body);wrapper.append(table);container.append(wrapper);
}
