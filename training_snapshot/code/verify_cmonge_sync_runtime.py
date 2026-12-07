import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[];errors=[]
for p in (F/'runs/budget').glob('*_CMonge/*_sync_v3/status.json'):
 s=json.loads(p.read_text());clock=p.parent/'native_update_clock.jsonl';items=[]
 if clock.exists():
  for line in clock.read_text().splitlines():
   try:items.append(json.loads(line))
   except json.JSONDecodeError:pass
 for i,r in enumerate(items):
  if r['start_elapsed']>=r['cap_seconds']:errors.append(dict(path=str(clock),step=r['step'],issue='Native update started after cap'))
  if r['end_elapsed']<r['start_elapsed']:errors.append(dict(path=str(clock),step=r['step'],issue='Clock inversion'))
  if i and r['start_elapsed']<items[i-1]['end_elapsed']:errors.append(dict(path=str(clock),step=r['step'],issue='Overlapping native updates'))
 rows.append(dict(run=str(p.parent),status=s.get('status'),pid=s.get('pid'),lease=s.get('cpu_resource_lease'),completed_synchronized_native_updates=len(items),last_update=items[-1] if items else None,error=s.get('error')))
 if s.get('status')=='REVIEW_REQUIRED':errors.append(dict(path=str(p),error=s.get('error')))
r=dict(status='PASS' if not errors else 'REVIEW_REQUIRED',trials_seen=len(rows),trials_with_synchronized_updates=sum(bool(x['completed_synchronized_native_updates']) for x in rows),native_updates_checked=sum(x['completed_synchronized_native_updates'] for x in rows),errors=errors,rows=rows,scope='Actual native CMonge v3 synchronization and pre-step cap telemetry. In-flight runs only; not completed scoring or final fairness acceptance.',checked_unix=time.time());(F/'protocol/CMonge_sync_v3_runtime_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
