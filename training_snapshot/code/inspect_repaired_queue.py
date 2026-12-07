import json,time,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1]
st=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());print('QUEUE',st['pid'],st['active_jobs']);print('ERRORS',[(x.get('job',x.get('model')),x['error'][-900:]) for x in st['errors']])
for m in ['chemCPA','scChronos']:
 for p in (F/'runs/budget').glob('*_'+m+'/hpo*/backend_parity.json'):
  print('PARITY',str(p),p.read_text()[:500])
