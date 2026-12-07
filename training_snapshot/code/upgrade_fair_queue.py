import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];registry=F/'configs/npu_native_registry.json'
entries={'GEARS':['gears_native_trial.py','score_expression_v2.py'],'CellOT':['cellot_native_trial.py','score_expression_v2.py'],'scNODE':['scnode_native_trial.py','score_temporal.py'],'MIOFlow':['mioflow_native_trial.py','score_temporal.py'],'PRnet':['prnet_native_trial.py','score_expression_v2.py']}
if registry.exists():
 old=json.loads(registry.read_text())
 for k,v in old.items():assert k not in entries or entries[k]==v
 entries=dict(old,**entries)
tmp=registry.with_suffix('.json.tmp');tmp.write_text(json.dumps(entries,indent=2));tmp.replace(registry)
p=F/'NPU_Fair_Queue_Status.json';st=json.loads(p.read_text()) if p.exists() else {};pid=st.get('pid')
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().strip('\0').split('\0')
except OSError:argv=[]
if str(F/'code/npu_fair_queue_v2.py') in argv:raise SystemExit('Dynamic supervisor already running; registry updated')
if argv:
 assert str(F/'code/npu_fair_queue.py') in argv
 os.kill(pid,signal.SIGTERM)
 (F/'protocol'/('npu_dynamic_upgrade_'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(old_pid=pid,argv=argv,training_children_preserved=True),indent=2))
with (F/'logs/NPU_fair_queue_v2.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v2.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('DYNAMIC_FAIR_NPU_SUPERVISOR_STARTED',child.pid,'models',list(entries))
