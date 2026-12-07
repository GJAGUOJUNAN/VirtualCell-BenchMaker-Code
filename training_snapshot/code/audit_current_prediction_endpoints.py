"""Read-only endpoint and gene coverage audit of current predictions; no expression arrays loaded."""
import json,time
from pathlib import Path
import numpy as np
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);versions=json.loads((F/'configs/current_trial_versions.json').read_text());panels={p['dataset']:p for p in json.loads((F/'sources/Panel_Inventory.json').read_text())};meta={};rows=[];errors=[]
def key(v):return format(float(v),'.12g') if isinstance(v,(float,int,np.number)) else str(v)
for d,panel in panels.items():
 with np.load(panel['roles']['train']['path'],allow_pickle=False) as tr:genes=tr['genes'].copy()
 with np.load(panel['roles']['test']['path'],allow_pickle=False) as te:
  labels=te['label'];expected=set(key(v) for v in labels)
  if d=='D065':expected=set(key(v)+':'+str(g) for v,g in zip(labels,te['group']))
 meta[d]=(genes,expected)
for p in (F/'runs').glob('*/*/repeat*/score_acceptance.json'):
 root=p.parent;m=root.parent.name.split('_',1)[1];d=root.parent.name.split('_',1)[0];suffix=versions.get(m,'')
 if suffix and not root.name.endswith(suffix):continue
 genes,expected=meta[d];issues=[]
 with np.load(root/'predictions.npz',allow_pickle=False) as z:
  if not np.array_equal(genes,z['genes']):issues.append('Frozen genes/order mismatch')
  labels=z['labels'];units=[key(v) for v in labels]
  if 'donors' in z:units=[key(v)+':'+str(g) if str(g) else key(v) for v,g in zip(labels,z['donors'])]
  unsupported=set(map(str,z['unsupported_queries'])) if 'unsupported_queries' in z else set()
  if len(units)!=len(set(units)):issues.append('Duplicate prediction endpoint')
  if set(units)&unsupported:issues.append('Predicted/unsupported overlap')
  if set(units)|unsupported!=expected:issues.append('Unaccounted/extra endpoint')
  if unsupported and m!='GEARS':issues.append('Unsupported endpoints need explicit review')
 row=dict(dataset=d,model=m,board=root.parent.parent.name,trial=root.name,requested_endpoints=len(expected),predicted_endpoints=len(units),unsupported_endpoints=sorted(unsupported),coverage_complete=not unsupported,errors=issues);rows.append(row)
 if issues:errors.append(row)
r=dict(status='CURRENT_GENES_AND_ENDPOINT_ACCOUNTING_PASS' if not errors else 'REVIEW_REQUIRED',trials_checked=len(rows),trials_with_declared_native_unsupported=sum(bool(x['unsupported_endpoints']) for x in rows),errors=errors,rows=rows,cpu_resource_lease=lease,scope='Current prediction genes/order and complete accounting of frozen test endpoint identities. Reads metadata arrays only, no expression values. GEARS unsupported endpoints remain explicit and require shared-condition comparison; not a completeness or fairness waiver.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/current_prediction_endpoint_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
