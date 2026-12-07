import json,os,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[];errors=[];seen={};used=set()
for p in list((F/'runs').glob('*/*/*/status.json'))+list((F/'runs').glob('*/*/*/postbudget_native_validation_status.json')):
 try:
  s=json.loads(p.read_text());pid=s.get('pid');proc=Path('/proc',str(pid));cmd=(proc/'cmdline').read_bytes().decode()
  if str(F/'code') not in cmd or ('native' not in cmd and 'validate_scdfm_saved_hpo_checkpoint_v' not in cmd):continue
  if pid in seen:errors.append('PID reused across trial records '+str(pid));continue
  cores=s.get('cpu_resource_lease',{}).get('cores',[])
  if not cores:continue
  seen[pid]=str(p.parent)
  if len(cores)!=8 or not set(cores)<=set(range(128)):errors.append('Invalid/reserved CPU cores '+str(pid))
  if used&set(cores):errors.append('Live lease overlap '+str(pid))
  used.update(cores)
  for t in (proc/'task').iterdir():
   try:
    if not os.sched_getaffinity(int(t.name))<=set(cores):errors.append('Thread affinity exceeds lease '+str(t))
   except ProcessLookupError:pass
  if s.get('card') is not None and s['card'] not in [0,4,6,7]:errors.append('Unauthorized NPU '+str(pid))
  rows.append(dict(pid=pid,model=s['model'],dataset=s['dataset'],cores=cores,steps=s.get('steps'),card=s.get('card')))
 except (OSError,UnicodeDecodeError,json.JSONDecodeError):pass
r=dict(status='PASS' if not errors else 'REVIEW_REQUIRED',live_recorded_leased_trials=len(rows),exclusive_cpu_cores=len(used),errors=errors,rows=rows,scope='Snapshot of live trial PIDs with actual lease receipts and all current threads; native waiting/import intervals without status excluded. CPU/NPU resource provenance only, no fairness acceptance.',checked_unix=time.time());(F/'protocol/live_global_resource_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
