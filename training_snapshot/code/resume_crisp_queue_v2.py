import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'CRISP_Queue_Status.json';st=json.loads(p.read_text());pid=st['pid']
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
except OSError:argv=[]
if argv:
 assert str(F/'code/crisp_queue.py') in argv
 os.kill(pid,signal.SIGTERM)
(F/'protocol'/('crisp_cpu_backend_upgrade_'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(previous_state=st,children_preserved=True,reason='Disable unused NPU backend auto-loading for explicitly CPU native CRISP; preserve every live or cache-waiting trial via proc command adoption, unchanged full native loss.'),indent=2))
with (F/'logs/CRISP_queue_v2.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/crisp_queue_v2.py'),'CRISP'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(c.pid)
