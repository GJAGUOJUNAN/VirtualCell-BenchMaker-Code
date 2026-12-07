import json,hashlib,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);digest=hashlib.sha256((F/'code/cmonge_native_trial_v3.py').read_bytes()).hexdigest();rows=[];errors=[];groups={};events=0
for p in (F/'runs/budget').glob('*_CMonge/*_sync_v3/fit.json'):
 f=json.loads(p.read_text());run=p.parent;clocks=[json.loads(s) for s in (run/'native_update_clock.jsonl').read_text().splitlines()];phase='hpo' if run.name.startswith('hpo') else 'repeat';issues=[];groups.setdefault((f['dataset'],phase),[]).append(f)
 if f['adapter_sha256']!=digest:issues.append('Adapter SHA mismatch')
 if not clocks or not 0<f['steps']<=len(clocks):issues.append('Clock/native step count mismatch')
 for i,c in enumerate(clocks):
  if c['cap_seconds']!=1800 or not c['start_elapsed']<1800:issues.append('Native update dispatched after original cap')
  if c['end_elapsed']<c['start_elapsed'] or (i and c['start_elapsed']<clocks[i-1]['end_elapsed']):issues.append('Unsynchronized/invalid clock sequence')
 events+=len(clocks)
 if not (run/'last_checkpoint.msgpack').exists():issues.append('Native checkpoint missing')
 if phase=='repeat':
  a=json.loads((run/'score_acceptance.json').read_text())
  for key,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:
   if hashlib.sha256((run/name).read_bytes()).hexdigest()!=a[key]:issues.append('Scored artifact SHA mismatch '+name)
 row=dict(path=str(run),phase=phase,fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),clock_sha256=hashlib.sha256((run/'native_update_clock.jsonl').read_bytes()).hexdigest(),native_train_state_steps=f['steps'],completed_synchronous_step_fn_calls=len(clocks),last_clock=clocks[-1] if clocks else None,reported_training_seconds=f.get('training_seconds'),errors=issues);rows.append(row)
 if issues:errors.append(row)
for (d,phase),fits in groups.items():
 expected={0,1,2} if phase=='hpo' else {11017,22039,33071}
 if len(fits)!=3 or {f['candidate'] if phase=='hpo' else f['seed'] for f in fits}!=expected:errors.append(dict(dataset=d,phase=phase,issue='Incomplete3candidate/seed coverage'))
assert len(rows)==30 and len(groups)==10,'Expected all5 datasets x(HPO3+repeat3)'
carried=[]
for archive in (F/'protocol').glob('cmonge_sync_budget_upgrade_*/receipt.json'):
 for c in json.loads(archive.read_text())['carry_forward']:
  p=Path(c['new_run'])/'fit.json';f=json.loads(p.read_text());assert p.parent.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==c['fit_sha256'] and f['steps']==10000 and f['stop_reason']=='official10000_iterations' and f['total_seconds']<43200;carried.append(str(p.parent))
assert len(carried)==30
r=dict(status='CMONGE_SYNC_BUDGET_ALL30_COMPLETED_AND_STEP_CAP_POLICY_VERIFIED' if not errors else 'REVIEW_REQUIRED',budget_fits=30,adapter_sha256=digest,new_scored_budget_repeats=15,completed_synchronous_native_calls=events,carried_best_fits_unchanged=30,errors=errors,rows=rows,cpu_resource_lease=lease,scope='Every native step_fn completed before the next cap decision; all recorded starts below1800, no queued future updates crossing gate. Final native update may finish after cap under original between-step rule. Reported training field retains original initialization/checkpoint/validation subtraction scope; not a strict subsecond wall limit. Native core-call equality/API proofs separate. Best carry-forward exact original hashes/official10000 and total<12h verified. No full-method fairness acceptance claimed.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/CMonge_sync_v3_completed_budget_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
