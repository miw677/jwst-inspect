// Display only manifest summaries supplied by the shared task API. This never discovers files or changes flights.
const terminal=new Set(['completed','stopped','failed','cancelled','interrupted','rejected']);
export function deliveryRows(packages,{stage=null,taskState=null}={}){
  return (packages||[]).filter(record=>!stage||record.stage===stage).map(record=>{
    const saved=record.finalized&&['completed','stopped'].includes(record.status);
    // A failed flight can still finalize its package. The legacy status also covers exporter errors.
    const status=saved?'Saved':record.status==='failed'?(record.finalized?'Finalized with errors':'Incomplete'):
      record.status==='unavailable'?'Unavailable':
      !record.finalized&&terminal.has(taskState)?'Incomplete':
      {running:'Recording',recording:'Recording',cancelled:'Cancelled',interrupted:'Interrupted'}[record.status]||record.status||'Unknown';
    return {path:record.path,status,error:record.error||'',label:record.relative_path==='.'?'This flight':record.relative_path};
  });
}
export function deliveryDetails(packages,options={}){
  const rows=deliveryRows(packages,options);
  if(!rows.length)return null;
  const details=document.createElement('details'),summary=document.createElement('summary');
  details.className='ja-delivery-packages';
  details.open=Boolean(options.open);
  summary.textContent=`Flight delivery packages · ${rows.length}`;
  details.append(summary);
  for(const row of rows){
    const status=document.createElement('p'),path=document.createElement('p');
    status.textContent=`${row.label} · ${row.status}`;
    path.textContent=row.path;path.className='bc-path';path.style.overflowWrap='anywhere';
    details.append(status,path);
    if(row.error){const error=document.createElement('p');error.textContent=row.error;details.append(error);}
  }
  return details;
}
