"""Inventory actual native backend gate receipts; do not invent CPU-to-NPU claims."""
import json,hashlib,time,collections,math
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);versions=json.loads((F/'configs/current_trial_versions.json').read_text());rows=[];issues=[];counts=collections.Counter();direct_cpu={'CMonge','CellOracle','D-SPIN'}
def finite_tree(x):
 if isinstance(x,float):return math.isfinite(x)
 if isinstance(x,dict):return all(finite_tree(v) for v in x.values())
 if isinstance(x,list):return all(finite_tree(v) for v in x)
 return True
for p in (F/'runs').glob('*/*/*/fit.json'):
 run=p.parent;m=run.parent.name.split('_',1)[1];suffix=versions.get(m,'')
 if suffix and not run.name.endswith(suffix):continue
 f=json.loads(p.read_text());gp=run/'backend_parity.json';g=json.loads(gp.read_text()) if gp.exists() else {};status=g.get('status');note=[]
 if gp.exists():
  if not finite_tree(g):note.append('Nonfinite numeric gate receipt')
  if 'PASS' in str(status).upper():kind='RECORDED_NATIVE_GATE_PASS'
  elif status in ['NATIVE_CPU_NO_BACKEND_TRANSLATION','NATIVE_TENSORFLOW_CPU_BOTH_STAGES_TRAINED']:kind='DIRECT_NATIVE_CPU_RECEIPT'
  else:kind='GATE_SCOPE_REVIEW';note.append('Unclassified gate status')
 elif m in direct_cpu and 'cpu' in str(f.get('backend','')).lower() and not (f.get('peak_npu_allocated_bytes') or 0):kind='ORIGINAL_CPU_SOURCE_EVIDENCE_NO_TRANSLATION';status='No NPU translation gate applicable; exact source evidence audited separately'
 else:kind='MISSING_GATE_REVIEW';note.append('Missing backend gate outside reviewed direct-CPU methods')
 if (f.get('peak_npu_allocated_bytes') or 0)>0 and f.get('card') not in [0,4,6,7]:note.append('Recorded NPU allocation outside allowed card set')
 counts[kind]+=1
 row=dict(model=m,board=run.parent.parent.name,trial=run.name,path=str(run),fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),recorded_backend=f.get('backend'),recorded_card=f.get('card'),recorded_peak_npu_allocated_bytes=f.get('peak_npu_allocated_bytes'),gate_kind=kind,gate_status=status,gate_scope=g.get('backend_scope',g.get('scope')),gate_sha256=hashlib.sha256(gp.read_bytes()).hexdigest() if gp.exists() else None,review_notes=note);rows.append(row)
 if note:issues.append(row)
r=dict(status='CURRENT_NATIVE_GATE_RECEIPT_INVENTORY_PASS' if not issues else 'GATE_SCOPE_REVIEW_REQUIRED',current_fits_checked=len(rows),by_evidence_kind=dict(counts),issues=issues,rows=rows,cpu_resource_lease=lease,scope='Exact existing fit/gate bytes and their actual declared scope. CPU-vs-CPU native gates are not newly claimed NPU equivalence. Direct CPU methods use source provenance rather than fabricated parity files. This inventory does not independently replay numeric gradients, prove full algorithm/resource fairness, or change any fit/score.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/current_native_gate_receipt_inventory.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease','issues']}));print(json.dumps(dict(issue_count=len(issues),issue_models=dict(collections.Counter(x['model'] for x in issues)),issue_gate_statuses=dict(collections.Counter(str(x['gate_status']) for x in issues)))))
