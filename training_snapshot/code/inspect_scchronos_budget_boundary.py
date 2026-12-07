import hashlib,json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[]
for p in (F/'runs/best').glob('*_scChronos/*/fit.json'):
 f=json.loads(p.read_text())
 if f.get('adapter_sha256')!='fe9bd05f0f7d51abf771ac58ff42f50eebb3cdfaee65d454d89c3f5971c7a09e' or f['total_seconds']<43200:continue
 trace=json.loads((p.parent/'training_trace.json').read_text());rows.append(dict(path=str(p),fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),steps=f['steps'],stop_reason=f['stop_reason'],total_seconds=f['total_seconds'],training_seconds=f['training_seconds'],validation_seconds=f['validation_seconds'],inference_seconds=f.get('inference_seconds',0),last_trace=trace[-2:]))
r=dict(status='ACTUAL_OVERCAP_CASES_PENDING_BUDGET_SCOPE_REVIEW',rows=rows,checked_unix=time.time());out=F/'protocol'/('scChronos_budget_boundary_cases_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json');out.write_text(json.dumps(r,indent=2));print(json.dumps(r))
