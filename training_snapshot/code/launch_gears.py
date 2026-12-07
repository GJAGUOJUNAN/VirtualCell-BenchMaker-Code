import json,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'GEARS_Queue_Status.json'
if p.exists():
 st=json.loads(p.read_text())
 try:
  if 'npu_model_queue_v2.py' in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode():raise SystemExit('GEARS queue already alive')
 except OSError:pass
with (F/'logs/GEARS_queue.log').open('a') as log:
 child=subprocess.Popen(['python3',str(F/'code/npu_model_queue_v2.py'),'GEARS'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('GEARS_QUEUE_STARTED',child.pid)
