// Display decimation only. Exact rows and cumulative returns remain on disk.
export const fields = {reward:'reward',return:'episode_return',error:'standoff_error_m',speed:'speed_mps',coverage:'coverage_fraction',pointing:'camera_pointing_error_deg'};
export const simTime = row => row.step * row.dt_s;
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
      for(const field of Object.values(fields)) for(const row of envelope(this.rows,field,700)) keep.set(row.step,row);
      this.rows=[...keep.values()].sort((a,b)=>a.step-b.step);
    }
  }
}
export function chartSeries(rows,key) {
  return envelope(rows,fields[key]).filter(r=>Number.isFinite(r[fields[key]])&&Number.isFinite(simTime(r)))
    .map(r=>({x:simTime(r),y:r[fields[key]]*(key==='coverage'?100:1),step:r.step,cycle:r.cycle_id||1}));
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
