import json,os,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[];jobs=set();blocks=[];errors=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  argv=p.read_bytes().decode().split('\0')
  if not any(Path(v).name=='tigon_native_cpu_trial_v2.py' for v in argv):continue
  flags={argv[i]:argv[i+1] for i in range(len(argv)-1) if argv[i].startswith('--')};key=tuple(flags[k] for k in ['--board','--dataset','--candidate','--seed','--phase'])
  if key in jobs:errors.append('Duplicate native job '+str(key))
  jobs.add(key);board,d,c,s,phase=key;run=F/'runs'/board/(d+'_TIGON')/(phase+'_c'+c+'_s'+s);st=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {};lease=st.get('cpu_resource_lease',{});cores=lease.get('cores',[]);pid=int(p.parent.name)
  if cores:
   if len(cores)!=8:errors.append('Not8 cores '+str(pid))
   for task in (p.parent/'task').iterdir():
    try:
     if not os.sched_getaffinity(int(task.name))<=set(cores):errors.append('Thread outside lease '+str(task))
    except ProcessLookupError:pass
   if any(set(cores)&set(b) for b in blocks):errors.append('Overlapping TIGON leases')
   blocks.append(cores)
  rows.append(dict(pid=pid,job=key,steps=st.get('steps'),status=st.get('status'),cpu_cores=cores))
 except (OSError,UnicodeDecodeError,KeyError):pass
r=dict(status='PASS' if not errors else 'REVIEW_REQUIRED',live_native_jobs=len(rows),leased_jobs=len(blocks),errors=errors,rows=rows,checked_unix=time.time(),scope='Runtime duplicate-job and TIGON lease/thread-affinity verification only. Global lock caps remain enforced by unchanged resource_lease helper.');(F/'protocol/TIGON_expanded_runtime_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
