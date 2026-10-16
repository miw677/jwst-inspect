// Display decimation only. Exact rows and cumulative returns remain on disk.
export const fields = {reward:'reward',return:'episode_return',error:'standoff_error_m',speed:'speed_mps',coverage:'coverage_fraction',pointing:'camera_pointing_error_deg'};
export const simTime = row => row.step * row.dt_s;
export const coverageField = (row,target='whole') => ({mirror:'mirror_coverage_fraction',sunshield:'sunshield_coverage_fraction'}[row?.inspection_target??target]||'coverage_fraction');
export function flightSteps(row,limit){
  const recorded=value=>Number.isFinite(value)&&value>=0?value:null;
  const total=recorded(row?.step),manual=recorded(row?.manual_steps);
  const automatic=recorded(row?.automatic_steps)??(total!==null&&manual!==null?Math.max(0,total-manual):null);
  return {total,manual,automatic,progress:automatic!==null&&limit>0?Math.min(100,100*automatic/limit):null};
}
// Camera-aware whole-target coverage (Group 1 scenes): of all labelled area, of the reachable area, and the ceiling.
// Empty when the run has no surface survey; a missing reach file shows its two shares as unknown.
export function cameraCoverageText(row){
  if(row?.camera_coverage_fraction==null) return '';
  const pct=field=>Number.isFinite(row[field])?(row[field]*100).toFixed(1)+'%':'unknown';
  return ` · Camera (labelled surface): ${pct('camera_coverage_fraction')} · of reachable: ${pct('camera_reachable_coverage_fraction')} · ceiling: ${pct('camera_coverage_ceiling_fraction')}`;
}
export function coverageStatus(row,target='whole'){
  target=row?.inspection_target??target;
  const regional=target==='mirror'||target==='sunshield',name={mirror:'Mirror',sunshield:'Sunshield'}[target]||'Cycle';
  return {target,regional,name,value:row?.[coverageField(row,target)],
    cycles:regional?null:row?.completed_cycles,cycle:regional?null:row?.cycle_id};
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
  return out;
}
export class Series {
  constructor(){this.rows=[];this.cursor=0;this.episode=null;this.more=false;}
  ingest(batch, selected='live') {
    this.cursor=batch.cursor;this.more=batch.more;
    for(const row of batch.rows) {
      if(selected!=='live' && row.episode_id!==Number(selected)) continue;
      if(this.episode!==row.episode_id) {this.episode=row.episode_id;this.rows=[];}
      this.rows.push(row);
    }
    if(this.rows.length>8000) {
      const keep=new Map();
      for(const field of [...Object.values(fields),'mirror_coverage_fraction','sunshield_coverage_fraction','camera_coverage_fraction','camera_reachable_coverage_fraction'])
        for(const row of envelope(this.rows,field,700)) keep.set(row.step,row);
      this.rows=[...keep.values()].sort((a,b)=>a.step-b.step);
    }
  }
}
export function chartSeries(rows,key,target='whole') {
  const field=key==='coverage'?coverageField(rows.at(-1),target):fields[key];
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
