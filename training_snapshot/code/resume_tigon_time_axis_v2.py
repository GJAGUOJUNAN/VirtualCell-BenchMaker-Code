import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'TIGON_Queue_Status.json';st=json.loads(p.read_text());pid=st['pid']
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
except OSError:argv=[]
if argv:
 assert str(F/'code/tigon_cpu_queue_v1.py') in argv
 os.kill(pid,signal.SIGTERM)
(F/'protocol'/('tigon_time_axis_upgrade_'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(previous_state=st,children_preserved=True,reason='Native ODE time axis fix: zero initial state and separate forward/backward queries. Preserve training/PCA/growth and archive all failed artifacts before retry.'),indent=2))
env=os.environ.copy();env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
with (F/'logs/TIGON_native_CPU_queue_v2.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/tigon_cpu_queue_v2.py'),'TIGON'],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print(c.pid)
