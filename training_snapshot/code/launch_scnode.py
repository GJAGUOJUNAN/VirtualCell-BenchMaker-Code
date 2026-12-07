import json,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'scNODE_Queue_Status.json'
if p.exists():
 st=json.loads(p.read_text())
 try:
  if 'npu_model_queue_v4.py' in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode():raise SystemExit('scNODE queue already alive')
 except OSError:pass
with (F/'logs/scNODE_queue.log').open('a') as log:
 child=subprocess.Popen(['python3',str(F/'code/npu_model_queue_v4.py'),'scNODE'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('scNODE_QUEUE_STARTED',child.pid)
