import json,os,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'State_Queue_Status.json'
if p.exists():
 st=json.loads(p.read_text());pid=st.get('pid')
 try:
  if pid and 'state_queue.py' in Path('/proc',str(pid),'cmdline').read_bytes().decode(errors='replace'):raise SystemExit('State queue is already alive')
 except FileNotFoundError:pass
with (F/'logs/state_queue.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/state_queue.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('STATE_QUEUE_DETACHED_PID',child.pid)
