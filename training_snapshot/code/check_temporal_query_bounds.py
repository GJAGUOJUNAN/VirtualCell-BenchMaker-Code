import json
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parents[1];rows=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];datasets={r['dataset'] for r in rows if r['model'] in ['scNODE','MIOFlow'] and r['status']=='REAL_PREDICTION_SCORED'};result=[]
for p in json.loads((F/'sources/Panel_Inventory.json').read_text()):
 if p['dataset'] not in datasets:continue
 with np.load(p['roles']['train']['path'],allow_pickle=False) as z:first=float(np.min(z['label'].astype(float)))
 requested=list(map(float,p['roles']['test']['labels']));val=list(map(float,p['roles']['val']['labels']));assert min(requested+val)>=first,(p['dataset'],first,requested,val)
 result.append(dict(dataset=p['dataset'],initial=first,test_labels=requested,validation_labels=val))
(F/'protocol/temporal_query_bound_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
