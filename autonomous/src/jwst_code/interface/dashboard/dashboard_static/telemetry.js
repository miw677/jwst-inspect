// Display decimation only. Exact rows and cumulative returns remain on disk.
export const fields = {reward:'reward',return:'episode_return',error:'standoff_error_m',speed:'speed_mps',coverage:'coverage_fraction',pointing:'camera_pointing_error_deg'};
export const simTime = row => row.step * row.dt_s;
export const freshRegionVisit = row => row?.inspection_task_semantics==='fresh_region_visit_v1';
export const regionNames = ['mirror','structure','sunshield','bus','solar_array','antenna','sensor','mli'];
export const regionColors = ['#65a9ff','#b99bff','#e8b960','#75d6ad','#e795c2','#d7d271','#67ccdf','#d99469'];
export const regionLabel = name => name==='mli'?'MLI':name.replaceAll('_',' ').replace(/^./,letter=>letter.toUpperCase());
export function coverageField(row,target='whole',view='auto') {
  if(view==='total')return 'coverage_fraction';
  if(freshRegionVisit(row)&&(view==='region'||row?.inspection_mode==='segment_total_nbv'))return 'region_visit_coverage';
  if(row?.inspection_mode==='segment_total_nbv')return 'selected_sample_coverage';
  return {mirror:'mirror_coverage_fraction',sunshield:'sunshield_coverage_fraction'}[row?.inspection_target??target]||'coverage_fraction';
}
export function flightSteps(row,limit){
  const recorded=value=>Number.isFinite(value)&&value>=0?value:null;
  const total=recorded(row?.step),manual=recorded(row?.manual_steps);
  const automatic=recorded(row?.automatic_steps)??(total!==null&&manual!==null?Math.max(0,total-manual):null);
  return {total,manual,automatic,progress:automatic!==null&&limit>0?Math.min(100,100*automatic/limit):null};
}
export function coverageStatus(row,target='whole',view='auto'){
  if(view==='total')return {target:'whole',regional:false,name:'Cycle',value:row?.coverage_fraction,
    cycles:row?.completed_cycles,cycle:row?.cycle_id};
  if(freshRegionVisit(row)&&(view==='region'||row?.inspection_mode==='segment_total_nbv'))
    return {target:row.active_region,regional:true,name:(row.active_region||'Region').replaceAll('_',' '),
      value:row.region_visit_coverage,cycles:null,cycle:null};
  if(row?.inspection_mode==='segment_total_nbv')return {target:'segments',regional:true,name:'Selected components',
    value:row.selected_sample_coverage,cycles:null,cycle:null};
  target=row?.inspection_target??target;
  const regional=target==='mirror'||target==='sunshield',name={mirror:'Mirror',sunshield:'Sunshield'}[target]||'Cycle';
  return {target,regional,name,value:row?.[coverageField(row,target)],
    cycles:regional?null:row?.completed_cycles,cycle:regional?null:row?.cycle_id};
}

// Visit identity, not historical surface coverage, separates repeated inspections of the same component.
export function regionVisits(rows,history=null) {
  const visits=new Map();
  for(const row of rows) {
    if(!freshRegionVisit(row)||!row.region_visit_id)continue;
    const id=String(row.region_visit_id),previous=visits.get(id);
    visits.set(id,{id,region:row.active_region||previous?.region||'Region',first:previous?.first||row,last:row});
  }
  const statuses=new Map((history?.tasks||[]).flatMap(task=>(task.visits||[]).map(visit=>[
    `${task.episode_id}:${task.inspection_task_id}:${visit.region_visit_id}`,visit.status
  ])));
  const counts=new Map();
  return [...visits.values()].map(visit=>{
    const ordinal=(counts.get(visit.region)||0)+1;counts.set(visit.region,ordinal);
    const status=statuses.get(`${visit.last.episode_id}:${visit.last.inspection_task_id}:${visit.id}`);
    return {...visit,ordinal,last:status?{...visit.last,region_visit_status:status}:visit.last};
  });
}

export function selectedRegionVisit(rows,id='latest',history=null) {
  const visits=regionVisits(rows,history);
  return id==='latest'?visits.at(-1):visits.find(visit=>visit.id===id);
}

function coverageEventIndices(rows) {
  const indices=new Set();
  for(let i=0;i<rows.length;i++) {
    const row=rows[i],previous=rows[i-1];
    const boundary=previous&&(row.region_visit_id!==previous.region_visit_id||
      row.inspection_task_id!==previous.inspection_task_id||row.inspection_mode!==previous.inspection_mode||
      row.region_history_enabled!==previous.region_history_enabled);
    if(row.region_visit_completed_event||row.region_switch_event||row.inspection_task_completed_event||boundary) {
      if(i)indices.add(i-1);
      indices.add(i);
    }
  }
  return indices;
}
export function envelope(rows, field, budget=700) {
  if (rows.length <= budget) return rows;
  const stride=Math.ceil(rows.length/(budget/4)), out=[];
  for(let start=0; start<rows.length; start+=stride) {
    const end=Math.min(rows.length,start+stride), indices=new Set([start,end-1]);
    let lo=start, hi=start;
    for(let i=start;i<end;i++) {
      if(rows[i][field]!=null && (rows[lo][field]==null || rows[i][field]<rows[lo][field])) lo=i;
      if(rows[i][field]!=null && (rows[hi][field]==null || rows[i][field]>rows[hi][field])) hi=i;
    }
    indices.add(lo);indices.add(hi);
    out.push(...[...indices].sort((a,b)=>a-b).map(i=>rows[i]));
  }
  if(field.includes('coverage')) {
    const kept=new Set(out);
    for(const index of coverageEventIndices(rows))kept.add(rows[index]);
    for(let i=1;i<rows.length;i++) {
      if(Number.isFinite(rows[i][field])!==Number.isFinite(rows[i-1][field])) {
        kept.add(rows[i-1]);kept.add(rows[i]);
      }
    }
    return [...kept].sort((a,b)=>a.step-b.step);
  }
  return out;
}
export class Series {
  constructor(){this.rows=[];this.cursor=0;this.episode=null;this.more=false;}
  ingest(batch, selected='live') {
    this.cursor=batch.cursor;this.more=batch.more;
    for(const row of batch.rows) {
      if(selected!=='live' && row.episode_id!==Number(selected)) continue;
      if(this.episode!==row.episode_id) {this.episode=row.episode_id;this.rows=[];this.translationEffort=0;}
      // The episode's running translation effort (N·s), summed before thinning; Stage 5 sums finite steps the same way.
      if(Number.isFinite(row.translation_effort_ns))this.translationEffort+=row.translation_effort_ns;
      row.cumulative_translation_effort_ns=this.translationEffort;
      this.rows.push(row);
    }
    if(this.rows.length>8000) {
      const keep=new Map();
      for(const field of [...Object.values(fields),'cumulative_translation_effort_ns','mirror_coverage_fraction',
        'sunshield_coverage_fraction','selected_sample_coverage','region_visit_coverage',...regionNames.map(name=>name+'_sample_coverage')])
        for(const row of envelope(this.rows,field,700)) keep.set(row.step,row);
      this.rows=[...keep.values()].sort((a,b)=>a.step-b.step);
    }
  }
}

// Each family retains episode history through Total/region switches. Missing samples remain gaps, not zeros.
export function regionHistorySeries(rows) {
  return regionNames.map((name,index)=>{
    const field=name+'_sample_coverage',data=[];
    let gap=false;
    for(const row of envelope(rows,field)) {
      if(row.region_history_enabled===false||!Number.isFinite(row[field])||!Number.isFinite(simTime(row))) {
        gap=true;continue;
      }
      data.push({x:simTime(row),y:100*row[field],step:row.step,cycle:1,breakBefore:gap});gap=false;
    }
    return {id:name,label:regionLabel(name),color:regionColors[index],data,
      value:rows.at(-1)?.region_history_enabled===false?null:rows.at(-1)?.[field]};
  });
}
export function chartSeries(rows,key,target='whole',{view='auto',visitId='latest'}={}) {
  if(key==='coverage'&&view==='region'&&rows.some(freshRegionVisit)) {
    const visit=selectedRegionVisit(rows,visitId);
    if(!visit)return [];
    const points=envelope(rows.filter(row=>String(row.region_visit_id)===visit.id&&freshRegionVisit(row)),
      'region_visit_coverage').filter(row=>Number.isFinite(row.region_visit_coverage)&&Number.isFinite(simTime(row)))
      .map(row=>({x:simTime(row),y:100*row.region_visit_coverage,step:row.step,cycle:visit.id}));
    const start=visit.first.region_visit_start_step,dt=visit.first.dt_s;
    // The recorded visit boundary defines a zero baseline; it is not a reconstructed measurement.
    if(Number.isFinite(start)&&Number.isFinite(dt)&&points.length&&start<=points[0].step&&
      (start<points[0].step||points[0].y!==0))
      points.unshift({x:start*dt,y:0,step:start,cycle:visit.id,visitStart:true});
    return points;
  }
  if(key==='coverage'&&view==='region'&&!rows.some(row=>row.inspection_mode==='segment_total_nbv'))return [];
  const field=key==='coverage'?coverageField(rows.at(-1),target,view):fields[key];
  return envelope(rows,field).filter(r=>Number.isFinite(r[field])&&Number.isFinite(simTime(r)))
    .map(r=>({x:simTime(r),y:r[field]*(key==='coverage'?100:1),step:r.step,
      cycle:key==='coverage'&&field!=='coverage_fraction'?1:r.cycle_id||1}));
}

// Display bounds only. Never change scores or reconstruct returns from chart samples.
export function scoreRange(values, mode='detail') {
  if(mode==='detail')return {low:-20,high:20,detail:true};
  const finite=values.filter(Number.isFinite);
  return {low:Math.min(0,...finite),high:Math.max(1,...finite),detail:false};
}

export function nearestPoint(points,time) {
  if(!points.length)return null;
  let low=0,high=points.length;
  while(low<high){const middle=(low+high)>>1;if(points[middle].x<time)low=middle+1;else high=middle;}
  const before=points[Math.max(0,low-1)],after=points[Math.min(low,points.length-1)];
  return Math.abs(before.x-time)<=Math.abs(after.x-time)?before:after;
}
