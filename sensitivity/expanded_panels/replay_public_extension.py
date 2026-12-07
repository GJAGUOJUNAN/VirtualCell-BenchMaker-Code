from pathlib import Path
import csv,json,numpy as np
from verify_extension import endpoints,close,verify_response
H=Path(__file__).resolve().parent;root=H/'results/gene_sensitivity';n=0
with (root/'seed_metrics.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
for row in rows:
 d,g,m,s=row['dataset'],int(row['genes']),row['model'],row['seed']
 with np.load(root/'profiles'/f'{d}_{g}_{m}_{s}.npz',allow_pickle=False) as z:v=dict(z)
 p,t,c,b=[v[k] for k in ['prediction','truth','control','baseline']]
 if row['scope']=='original256_projection':
  with np.load(root/'profiles'/f'{d}_256_{m}_{s}.npz',allow_pickle=False) as z:old=dict(z)
  index={str(x):i for i,x in enumerate(v['genes'])};cols=[index[str(x)] for x in old['genes']];p,t,c=[x[:,cols] for x in [p,t,c]];b=old['baseline']
 for field,value in endpoints(p,t,c,b,float(row['response_fraction'])).items():close(row[field],value)
 n+=1
assert n==168
print(json.dumps({'status':'PASS','saved_endpoint_records':n,'external_response_diagnostics':verify_response(),'model_fits_launched':0}))
