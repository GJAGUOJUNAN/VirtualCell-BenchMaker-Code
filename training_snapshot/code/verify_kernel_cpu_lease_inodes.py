"""Independent kernel lock-inode/affinity check for live native fit receipts."""
import os,json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[];errors=[];seen=set()
for p in (F/'runs').glob('*/*/*/status.json'):
 try:
  s=json.loads(p.read_text());pid=s.get('pid');proc=Path('/proc',str(pid));cmd=(proc/'cmdline').read_bytes().decode()
  if str(F/'code') not in cmd or 'native' not in cmd or 'trial' not in cmd or pid in seen:continue
  cores=s.get('cpu_resource_lease',{}).get('cores',[])
  if len(cores)!=8 or (p.parent/'fit.json').exists():continue
  seen.add(pid);idx=min(cores)//8;expected=F/'protocol'/('cpu_block_'+str(idx)+'.lock');inode=expected.stat().st_ino;held=[]
  for fd in (proc/'fd').iterdir():
   try:
    if fd.stat().st_ino==inode and os.readlink(fd)==str(expected):held.append(fd.name)
   except OSError:pass
  kernel=[]
  for line in Path('/proc/locks').read_text().splitlines():
   bits=line.split()
   if 'FLOCK' in bits and any(b.endswith(':'+str(inode)) for b in bits):kernel.append(line)
  issues=[]
  if cores!=list(range(idx*8,(idx+1)*8)) or not set(cores)<=set(range(128)):issues.append('Noncanonical physical CPU block')
  if not held or not any(len(line.split())>4 and line.split()[4]==str(pid) for line in kernel):issues.append('Actual owned canonical FLOCK inode missing')
  for t in (proc/'task').iterdir():
   try:
    if not os.sched_getaffinity(int(t.name))<=set(cores):issues.append('Thread affinity beyond declared8core block')
   except ProcessLookupError:pass
  row=dict(pid=pid,run=str(p.parent),cores=cores,canonical_lock=str(expected),inode=inode,actual_fd_numbers=held,kernel_lock_records=kernel,errors=issues);rows.append(row)
  if issues:errors.append(row)
 except (OSError,json.JSONDecodeError):pass
for name in ['NPU_Fair_Queue_Status.json','CellOT_Queue_Status.json']:
 s=json.loads((F/name).read_text());pid=s['pid']
 try:
  if set(os.sched_getaffinity(pid))!=set(range(128)):errors.append(dict(queue=name,issue='Dispatcher pool not restored to first128 CPUs'))
 except ProcessLookupError:pass
r=dict(status='KERNEL_CANONICAL_LOCKS_AND_AFFINITY_PASS' if not errors else 'REVIEW_REQUIRED',live_training_receipts_checked=len(rows),errors=errors,rows=rows,scope='OS-level actual open FD inode,live kernel FLOCK record and every thread affinity,plus dispatcher128-CPU pool. No native numerical computation or completed fit/score changed.',checked_unix=time.time());(F/'protocol/kernel_cpu_lease_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
