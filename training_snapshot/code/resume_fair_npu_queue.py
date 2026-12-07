"""Resume dependency-repaired queue, reusing fits and preserving live training children."""
import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'NPU_Fair_Queue_Status.json';st=json.loads(p.read_text()) if p.exists() else {};pid=st.get('pid');argv=[]
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().strip('\0').split('\0')
except OSError:pass
if argv:
 assert str(F/'code/npu_fair_queue_v2.py') in argv
 os.kill(pid,signal.SIGTERM)
 (F/'protocol'/('npu_resume_receipt_'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(previous_state=st,old_pid=pid,argv=argv,native_training_children_preserved=True,reason='POT dependency installed in isolated NPU environment; retry previously failed import-stage HPO without altering frozen configurations'),indent=2))
 time.sleep(.2)
with (F/'logs/NPU_fair_queue_v2.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v2.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('NPU_QUEUE_RESUMED',child.pid,'existing native children preserved')
