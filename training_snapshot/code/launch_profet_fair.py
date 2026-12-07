import json,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'PROFET_Queue_Status.json'
if p.exists():
 st=json.loads(p.read_text())
 try:
  if 'profet_queue.py' in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode():raise SystemExit('PROFET queue already alive')
 except OSError:pass
with (F/'logs/PROFET_queue.log').open('a') as log:
 child=subprocess.Popen(['python3',str(F/'code/profet_queue.py'),'PROFET'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('PROFET_QUEUE_STARTED',child.pid)
