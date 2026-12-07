import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];plans=[('PerturbNet','perturbnet_queue_v3.py','perturbnet_queue_v4.py',5),('TIGON','tigon_cpu_queue_v2.py','tigon_cpu_queue_v3.py',3),('PROFET','profet_queue.py','profet_queue_v2.py',4)];archive=F/'protocol'/('cpu_batch_capacity_upgrade_'+str(time.time_ns()));archive.mkdir();receipt=dict(reason='CMonge/CRISP/chemCPA completion released CPU slots. Fill available capacity without changing global16 exclusive8core blocks,64 reserved cores,or native math/budgets.',children_preserved=True,changes=[])
for model,old,new,workers in plans:
 state=json.loads((F/(model+'_Queue_Status.json')).read_text());pid=state['pid']
 try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
 except OSError:argv=[]
 assert not argv or str(F/'code'/old) in argv
 (archive/(model+'_old_state.json')).write_text(json.dumps(state,indent=2))
 if argv:
  os.kill(pid,signal.SIGTERM)
  for _ in range(50):
   if not Path('/proc',str(pid)).exists():break
   time.sleep(.1)
  else:raise RuntimeError('Old supervisor did not exit '+model)
 env=os.environ.copy();env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
 with (F/'logs'/(model+'_expanded_CPU_queue.log')).open('a') as log:child=subprocess.Popen(['python3',str(F/'code'/new),model],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 receipt['changes'].append(dict(model=model,old_pid=pid,new_pid=child.pid,workers=workers,source=new))
(archive/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
