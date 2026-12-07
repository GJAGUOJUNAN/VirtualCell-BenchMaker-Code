import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'PerturbNet_Queue_Status.json';st=json.loads(p.read_text());pid=st['pid']
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
except OSError:argv=[]
if argv:
 assert str(F/'code/perturbnet_queue.py') in argv
 os.kill(pid,signal.SIGTERM)
(F/'protocol'/('perturbnet_queue_upgrade_'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(previous_state=st,children_preserved=True,reason='Instantiate exact native UnsupervisedTrainer class; upstream type(self) check skips train_set for subclasses. Bind budget callback only, preserve loss and optimizer.'),indent=2))
with (F/'logs/PerturbNet_queue_v2.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/perturbnet_queue_v2.py'),'PerturbNet'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(c.pid)
