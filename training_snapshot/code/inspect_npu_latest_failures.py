import json
from pathlib import Path
F=Path(__file__).resolve().parents[1];s=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());latest={}
for e in s.get('errors',[]):
 m=e.get('model') or (e.get('job') or ['?'])[0];latest[m]=e
print('ACTIVE',s.get('active_jobs'));print('ERRORS',[(m,e.get('job'),e.get('error','')[-1300:]) for m,e in latest.items()]);print('PENDING',s.get('pending_tasks'))
