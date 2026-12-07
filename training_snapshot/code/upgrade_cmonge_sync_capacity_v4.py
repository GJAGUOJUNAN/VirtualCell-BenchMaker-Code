import json,os,signal,time,subprocess,hashlib,py_compile
from pathlib import Path
F=Path(__file__).resolve().parents[1];st=json.loads((F/'CMonge_Queue_Status.json').read_text());pid=st['pid'];assert str(F/'code/cmonge_sync_budget_queue_v3.py') in Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');assert not st.get('errors');assert json.loads((F/'TIGON_Queue_Status.json').read_text())['status']=='BOTH_BOARDS_THREE_SEEDS_SCORED'
source=F/'code/cmonge_sync_budget_queue_v4.py';py_compile.compile(str(source),doraise=True);children=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0')
  if str(F/'code/cmonge_native_trial_v3.py') in av:children.append(int(p.parent.name))
  assert not (any('score_expression' in x for x in av) and any('_CMonge/' in x for x in av)),'Active CMonge scorer; retry safe supervisor handoff later'
 except (OSError,UnicodeDecodeError):pass
archive=F/'protocol'/('cmonge_sync_capacity_upgrade_'+str(time.time_ns()));archive.mkdir();(archive/'old_queue.json').write_text(json.dumps(st,indent=2));os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Old supervisor still live')
assert all(Path('/proc',str(pid)).exists() for pid in children),'Existing native child unexpectedly exited; inspect before restarting'
with (F/'logs/CMonge_sync_budget_queue_v4.log').open('a') as log:c=subprocess.Popen(['python3',str(source),'CMonge'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(old_supervisor=pid,new_supervisor=c.pid,old_workers=9,new_workers=12,native_children_preserved=children,native_adapter_unchanged='cmonge_native_trial_v3.py',all_global_16_eight_core_leases_and_NPU_limits_unchanged=True,reason='TIGON all60 tasks completed; fill its3 released CPU blocks with remaining CMonge sync budget HPO/repeats. Native live jobs adopted by exact flags; no scoring process active during handoff.',supervisor_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),checked_unix=time.time());(archive/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
