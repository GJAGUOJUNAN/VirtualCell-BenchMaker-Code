"""Repair dispatcher inherited affinity; preserve every leased training task."""
import json,os,signal,time,hashlib,shutil,subprocess,ast,fcntl
from pathlib import Path
F=Path(__file__).resolve().parents[1];pool=set(range(128));assert pool<=set(os.sched_getaffinity(0));os.sched_setaffinity(0,pool)
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def argv(pid):
 try:return Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
 except OSError:return []
npust=read(F/'NPU_Fair_Queue_Status.json');cpust=read(F/'CellOT_Queue_Status.json');npid=npust['pid'];cpid=cpust['pid'];assert str(F/'code/npu_fair_queue_v7.py') in argv(npid);assert str(F/'code/cellot_cpu_best_queue_v3.py') in argv(cpid)
archive=F/'protocol'/('dispatcher_affinity_repair_'+str(time.time_ns()));archive.mkdir();(archive/'old_npu_queue.json').write_text(json.dumps(npust,indent=2));(archive/'old_cpu_queue.json').write_text(json.dumps(cpust,indent=2));(archive/'old_resource_lease.py').write_bytes((F/'code/resource_lease.py').read_bytes())
# Stop only supervisors first; genuine native fits continue throughout.
for pid in [npid,cpid]:os.kill(pid,signal.SIGTERM)
for _ in range(100):
 if not any(Path('/proc',str(pid)).exists() for pid in [npid,cpid]):break
 time.sleep(.05)
else:raise RuntimeError('Supervisor did not stop')
kept=[];paused=[];startup=[]
for p in (F/'runs').glob('*/*/*/process_handle.json'):
 h=read(p);pid=h.get('pid');av=argv(pid)
 if not av or not any(str(F/'code') in v and 'native' in v and 'trial' in v for v in av):continue
 st=read(p.parent/'status.json');leased=st.get('pid')==pid and len(st.get('cpu_resource_lease',{}).get('cores',[]))==8
 if leased:kept.append(dict(pid=pid,run=str(p.parent),cores=st['cpu_resource_lease']['cores']));continue
 if (p.parent/'fit.json').exists():continue
 os.kill(pid,signal.SIGSTOP);paused.append(pid);st=read(p.parent/'status.json')
 if st.get('pid')==pid and len(st.get('cpu_resource_lease',{}).get('cores',[]))==8:
  kept.append(dict(pid=pid,run=str(p.parent),cores=st['cpu_resource_lease']['cores']));os.kill(pid,signal.SIGCONT);paused.remove(pid);continue
 saved=archive/('unleased_startup_'+str(pid));saved.mkdir()
 for name in ['status.json','process_handle.json','execution.log']:
  q=p.parent/name
  if q.exists():shutil.copy2(q,saved/name)
 startup.append(dict(pid=pid,run=str(p.parent),affinity=sorted(os.sched_getaffinity(pid)),had_native_training_lease=False))
# Reserve the physical block of any old misindexed lease until that genuine fit exits.
# A stable PID birth identity prevents a reused PID extending a reservation.
reservations=[]
for r in kept:
 pid=r['pid'];cores=r['cores'];idx=min(cores)//8;assert cores==list(range(idx*8,(idx+1)*8)) and set(cores)<=pool
 fdnames=[]
 for p in Path('/proc',str(pid),'fd').iterdir():
  try:fdnames.append(os.readlink(p))
  except OSError:pass
 expected=str(F/'protocol'/('cpu_block_'+str(idx)+'.lock'))
 if expected not in fdnames:
  assert 'cellot_native_cpu_trial_v3.py' in ' '.join(argv(pid)) and str(F/'protocol/cpu_block_0.lock') in fdnames,'Unknown leased-task lock mapping; do not release genuine training'
  # Check the physical canonical block is not already leased by another owner.
  fd=Path(expected).open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(fd,fcntl.LOCK_UN);fd.close()
  birth=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19];reservations.append(dict(pid=pid,proc_start_ticks=birth,physical_block_index=idx,cores=cores,actual_held_legacy_lock='cpu_block_0.lock',run=r['run'],reason='Preserve started native CPU fit; prevent canonical physical-block reuse until this PID/birth exits'))
guard=F/'protocol/inherited_affinity_reservations.json';assert not guard.exists();tmp=guard.with_suffix('.tmp');tmp.write_text(json.dumps(dict(targets=reservations,created_unix=time.time(),source=str(archive)),indent=2));tmp.replace(guard)
# Only unleased startup waiters are terminated; no initialized training is reset.
for r in startup:
 pid=r['pid'];assert not (Path(r['run'])/'fit.json').exists();os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
for _ in range(100):
 if not any(argv(r['pid']) for r in startup):break
 time.sleep(.05)
else:raise RuntimeError('Unleased startup still present')
resource=F/'code/resource_lease.py';new=F/'code/resource_lease_canonical_v2.py'
def budget(p):return next(ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='budget_for_board')
assert budget(resource)==budget(new);tmp=resource.with_suffix('.tmp');tmp.write_bytes(new.read_bytes());tmp.replace(resource)
with (F/'logs/NPU_fair_queue_v8.log').open('a') as log:npu=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v8.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (F/'logs/CellOT_CPU_best_queue_v4.log').open('a') as log:cpu=subprocess.Popen(['python3',str(F/'code/cellot_cpu_best_queue_v4.py'),'CellOT'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(status='DISPATCHER_AFFINITY_AND_CANONICAL_LEASE_MAPPING_REPAIRED',new_npu_supervisor=npu.pid,new_cpu_supervisor=cpu.pid,old_supervisors=[npid,cpid],native_training_preserved=kept,unleased_startup_restarted=startup,temporary_physical_block_reservations=reservations,dispatcher_cpu_pool=sorted(pool),cpu_capacity_policy='12 minus live legacy-affinity reservation count; automatically restores12 within2second polling after preserved fit exits',native_algorithms_budget_function_and_thresholds_unchanged=True,old_helper_sha256=hashlib.sha256((archive/'old_resource_lease.py').read_bytes()).hexdigest(),new_helper_sha256=hashlib.sha256(resource.read_bytes()).hexdigest(),scope='Root cause: upgrade preflight8core lease affinity was inherited by supervisors; old helper renumbered that subset as block0. New helpers use canonical physical block indices; dispatchers explicitly use0..127. Preserve already leased CPU fit on32..39 with a birth-identified physical reservation; restart only processes without native lease/steps. No completed fit/score changed.',checked_unix=time.time());(archive/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
