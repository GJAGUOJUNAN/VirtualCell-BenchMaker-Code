import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[];errors=[]
def expand(text):
 result=set()
 for part in text.strip().split(','):
  ends=part.split('-');result.update(range(int(ends[0]),int(ends[-1])+1))
 return result
for board in ['budget','best']:
 for root in (F/'runs'/board).iterdir():
  if root.name.split('_',1)[-1] not in ['State','GPerturb','CellOracle']:continue
  for run in root.glob('*_lease_v2'):
   if not (run/'status.json').exists():continue
   s=json.loads((run/'status.json').read_text());fit=json.loads((run/'fit.json').read_text()) if (run/'fit.json').exists() else {};lease=fit.get('cpu_resource_lease') or s.get('cpu_resource_lease');issues=[];live_threads=0
   if not lease or lease.get('threads')!=8 or len(lease.get('cores',[]))!=8:issues.append('Missing or malformed exclusive8core lease')
   pid=s.get('pid');proc=Path('/proc',str(pid))
   try:argv=(proc/'cmdline').read_bytes().decode().split('\0');live=any(str(F/'code') in a and 'native_trial_v2.py' in a for a in argv)
   except OSError:live=False
   if live and lease:
    expected=set(lease['cores'])
    for task in (proc/'task').iterdir():
     try:
      mask=next(x.split(':',1)[1].strip() for x in (task/'status').read_text().splitlines() if x.startswith('Cpus_allowed_list:'));actual=expand(mask);live_threads+=1
      if not actual.issubset(expected):issues.append('Thread affinity outside lease '+task.name+':'+mask)
     except (OSError,StopIteration):pass
   row=dict(board=board,matrix=root.name,trial=run.name,lease=lease,live=live,live_threads_checked=live_threads,fit_complete=bool(fit),score_complete=(run/'score_acceptance.json').exists(),errors=issues);rows.append(row)
   if issues:errors.append(row)
r=dict(status='OBSERVED_VERSIONED_CPU_LEASES_VERIFIED' if not errors else 'REVIEW_REQUIRED',trials_checked=len(rows),complete_fits=sum(x['fit_complete'] for x in rows),completed_scores=sum(x['score_complete'] for x in rows),live_trials=sum(x['live'] for x in rows),errors=errors,rows=rows,checked_unix=time.time(),not_final_fair_acceptance=True);(F/'protocol/lease_v2_runtime_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
