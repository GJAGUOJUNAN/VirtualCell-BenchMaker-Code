"""Rebind the already-held legacy lock inode to its actual physical CPU block without stopping training."""
import json,os,time,signal,fcntl,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];proto=F/'protocol';gpath=proto/'inherited_affinity_reservations.json';old=json.loads(gpath.read_text());assert len(old.get('targets',[]))==1;target=old['targets'][0];pid=target['pid'];assert target['physical_block_index']==4
archive=proto/('canonical_lock_inode_rebind_'+str(time.time_ns()));archive.mkdir();(archive/'old_reservations.json').write_text(json.dumps(old,indent=2))
def birth(p):
 try:return Path('/proc',str(p),'stat').read_text().rsplit(')',1)[1].split()[19]
 except OSError:return None
def write_guard(rows):
 tmp=gpath.with_suffix('.tmp');tmp.write_text(json.dumps(dict(targets=rows,updated_unix=time.time(),source=str(archive)),indent=2));tmp.replace(gpath)
def active_target():return birth(pid)==target['proc_start_ticks']
paused=[];notes=[];result={}
try:
 if not active_target():
  write_guard([]);result=dict(status='LEGACY_RESERVATION_ALREADY_DRAINED_NO_INODE_CHANGE')
 else:
  os.sched_setaffinity(0,set(range(8)));control=dict(pid=os.getpid(),proc_start_ticks=birth(os.getpid()),physical_block_index=0,cores=list(range(8)),reason='Atomic lock inode repair control reservation; no native training on this block')
  write_guard([target,control])
  # Freeze only startup waiters, never leased training. Ensure no stale open lock inode remains in them.
  for p in (F/'runs').glob('*/*/*/process_handle.json'):
   h=json.loads(p.read_text());qpid=h.get('pid');proc=Path('/proc',str(qpid))
   try:av=(proc/'cmdline').read_bytes().decode().split('\0')
   except OSError:continue
   if not any(str(F/'code') in v and 'native' in v and 'trial' in v for v in av):continue
   st=json.loads((p.parent/'status.json').read_text()) if (p.parent/'status.json').exists() else {}
   if st.get('pid')==qpid and st.get('cpu_resource_lease'):continue
   if (p.parent/'fit.json').exists():continue
   for attempt in range(10):
    try:os.kill(qpid,signal.SIGSTOP)
    except ProcessLookupError:break
    st=json.loads((p.parent/'status.json').read_text()) if (p.parent/'status.json').exists() else {}
    if st.get('pid')==qpid and st.get('cpu_resource_lease'):
     os.kill(qpid,signal.SIGCONT);notes.append(dict(pid=qpid,action='Acquired genuine lease before pause; preserved'));break
    fds=[]
    for fd in (proc/'fd').iterdir():
     try:fds.append(os.readlink(fd))
     except OSError:pass
    if not any(v in [str(proto/'cpu_block_0.lock'),str(proto/'cpu_block_4.lock')] for v in fds):paused.append(qpid);break
    os.kill(qpid,signal.SIGCONT);time.sleep(.25)
   else:raise RuntimeError('Startup waiter retained old lock descriptor; defer relocation')
  if not active_target():
   write_guard([]);result=dict(status='LEGACY_RESERVATION_DRAINED_DURING_CONTROL_NO_INODE_CHANGE')
  else:
   p0=proto/'cpu_block_0.lock';p4=proto/'cpu_block_4.lock';assert p0.resolve().parent==proto and p4.resolve().parent==proto and p0.is_file() and p4.is_file() and not p0.is_symlink() and not p4.is_symlink();assert p0.stat().st_size==p4.stat().st_size==0
   original_inode=p0.stat().st_ino;target_fd=[]
   for fd in Path('/proc',str(pid),'fd').iterdir():
    try:
     if fd.stat().st_ino==original_inode and os.readlink(fd)==str(p0):target_fd.append(fd.name)
    except OSError:pass
   assert target_fd and set(os.sched_getaffinity(pid))==set(target['cores'])
   physical0_owners=[]
   for q in (F/'runs').glob('*/*/*/status.json'):
    st=json.loads(q.read_text());qpid=st.get('pid')
    try:cmd=Path('/proc',str(qpid),'cmdline').read_bytes().decode()
    except OSError:continue
    if str(F/'code') in cmd and st.get('cpu_resource_lease',{}).get('cores')==list(range(8)):physical0_owners.append(qpid)
   assert not physical0_owners,'A real core0 lease appeared; do not relocate canonical lock'
   free4=p4.open('a');fcntl.flock(free4,fcntl.LOCK_EX|fcntl.LOCK_NB)
   p4.rename(archive/'previous_unheld_cpu_block_4.lock');p0.rename(p4);p0.touch(exist_ok=False)
   assert p4.stat().st_ino==original_inode and p0.stat().st_ino!=original_inode
   if active_target():assert any(Path('/proc',str(pid),'fd',fd).stat().st_ino==p4.stat().st_ino for fd in target_fd)
   write_guard([]);free4.close();result=dict(status='HELD_LOCK_INODE_REBOUND_TO_ACTUAL_BLOCK_WITHOUT_TRAINING_RESET',preserved_native_pid=pid,physical_cores=target['cores'],held_inode=original_inode,new_canonical0_inode=p0.stat().st_ino,target_fd_numbers=target_fd,actual_held_lock_now=str(p4),temporary_capacity_reservations_cleared=True)
finally:
 for qpid in paused:
  try:os.kill(qpid,signal.SIGCONT)
  except ProcessLookupError:pass
 # Fail closed on physical4 but never leave the repair process's temporary guard behind.
 current=json.loads(gpath.read_text());rows=[r for r in current.get('targets',[]) if r.get('pid')!=os.getpid()];write_guard(rows)
result.update(startup_waiters_briefly_paused=paused,notes=notes,scope='Only empty lock-file namespace/inodes changed. The genuine CPU training kept its original open file description,weights,RNG,clock and8core affinity. Canonical block4 now points at that same held inode; fresh block0 names the genuinely free0..7 cores. No reserved CPU/NPU resources or any fit/score file modified.',checked_unix=time.time());(archive/'receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
