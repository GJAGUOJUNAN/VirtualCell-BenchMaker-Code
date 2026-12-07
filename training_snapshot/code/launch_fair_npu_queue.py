"""Replace only specific orchestration PIDs, preserve all live native training children."""
import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1]
current=F/'NPU_Fair_Queue_Status.json'
if current.exists():
 st=json.loads(current.read_text())
 try:
  if str(F/'code/npu_fair_queue.py') in Path('/proc',str(st['pid']),'cmdline').read_bytes().decode().split('\0'):raise SystemExit('Fair NPU supervisor already alive')
 except OSError:pass
record=dict(unix=time.time(),old_supervisors=[],preserve_native_children=True)
for model,script in [('GEARS','npu_model_queue_v2.py'),('CellOT','npu_model_queue_v3.py'),('scNODE','npu_model_queue_v4.py'),('MIOFlow','npu_model_queue_v5.py')]:
 p=F/(model+'_Queue_Status.json')
 if not p.exists():continue
 st=json.loads(p.read_text());pid=st['pid']
 try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().strip('\0').split('\0')
 except OSError:continue
 assert str(F/'code'/script) in argv and argv[-1]==model,(pid,argv)
 os.kill(pid,signal.SIGTERM);record['old_supervisors'].append(dict(model=model,pid=pid,argv=argv))
(F/'protocol'/('npu_supervisor_replacement_'+str(time.time_ns())+'.json')).write_text(json.dumps(record,indent=2))
with (F/'logs/NPU_fair_queue.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('FAIR_NPU_SUPERVISOR_STARTED',child.pid,'native training children preserved')
