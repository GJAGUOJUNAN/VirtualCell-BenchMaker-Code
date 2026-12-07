"""Read-only, exact-source review of validation-inclusive wall stopping scopes."""
import ast,collections,hashlib,json,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8)
protocol_path=F/'protocol/effective_protocol.json';protocol=json.loads(protocol_path.read_text());rows=[];sources=[]
for model,name in [('scDFM','scdfm_native_trial.py'),('Squidiff','squidiff_native_trial.py')]:
 p=F/'code'/name;s=p.read_text();tree=ast.parse(s);digest=hashlib.sha256(p.read_bytes()).hexdigest()
 guards=[n for n in ast.walk(tree) if isinstance(n,ast.If) and 'time.monotonic() - beg >= cap' in ast.unparse(n.test)]
 assert len(guards)==1
 validations=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='validate']
 assert len(validations)==1
 reset=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='beg' for t in n.targets)]
 assert len(reset)==1 and reset[0].lineno<guards[0].lineno<validations[0].lineno
 # One start clock and no later compensation assignment to beg means validation remains in wall elapsed.
 assert not any(isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id=='beg' for n in ast.walk(tree))
 sources.append(dict(model=model,path=str(p),sha256=digest,clock_start_line=reset[0].lineno,optimizer_guard_line=guards[0].lineno,guard=ast.unparse(guards[0].test),validation_call_line=validations[0].lineno,validation_in_stopping_wall=True,training_and_validation_reported_separately=True))
 for fitpath in (F/'runs').glob('*/*_'+model+'/*/fit.json'):
  f=json.loads(fitpath.read_text());assert f['adapter_sha256']==digest,(str(fitpath),'exact adapter source changed')
  b=fitpath.parent.parent.parent.name;cap=protocol['training_budget_seconds' if b=='budget' else 'training_best_seconds'];tr=f.get('training_seconds');val=f.get('validation_seconds');reason=f.get('stop_reason','');bs=reason=='wall_time_budget_reached'
  rows.append(dict(model=model,board=b,path=str(fitpath),fit_sha256=hashlib.sha256(fitpath.read_bytes()).hexdigest(),adapter_sha256=digest,steps=f['steps'],stop_reason=reason,cap_seconds=cap,training_seconds=tr,validation_seconds=val,total_seconds=f.get('total_seconds'),validation_exceeds_training=val>tr if tr is not None and val is not None else None,wall_budget_stopped=bs,training_fraction_of_nominal_cap=tr/cap if tr is not None else None))
r=dict(status='VALIDATION_INCLUDED_IN_WALL_STOPPING_SOURCE_CONFIRMED_REVIEW_REQUIRED',protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),protocol_rounding=protocol['rounding'],source_receipts=sources,current_completed_fits_checked=len(rows),wall_budget_stops=sum(x['wall_budget_stopped'] for x in rows),validation_exceeds_training=sum(x['validation_exceeds_training'] is True for x in rows),rows=rows,cpu_resource_lease=lease,scope='Exact unchanged adapter source proves optimizer guard uses one unadjusted wall clock containing validation; stored training and validation durations remain distinct. This identifies an unresolved comparability scope against the frozen training-cap wording. No final eligibility, retrospective exact step timestamps, or accepted tolerance inferred. No active process, configuration, fit, score or scientific endpoint changed.',fair_final_acceptance=False,checked_unix=time.time())
(F/'protocol/validation_wall_clock_source_review.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['source_receipts','rows','cpu_resource_lease']}))
