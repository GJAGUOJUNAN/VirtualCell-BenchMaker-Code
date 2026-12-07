import json
from pathlib import Path
F=Path(__file__).resolve().parents[1]
for name in ['CRISP','TIGON','chemCPA','CellOT','PRnet','scVIDR','scPILOT','MIOFlow','scNODE','scChronos','GEARS','GPerturb','State','MAP','Squidiff','scDFM']:
 s=json.loads((F/(name+'_Queue_Status.json')).read_text());print(name,s['status'],s.get('completed_trial_tasks'),[(x.get('job'),x.get('error','')[-800:]) for x in s.get('errors',[])][:5])
