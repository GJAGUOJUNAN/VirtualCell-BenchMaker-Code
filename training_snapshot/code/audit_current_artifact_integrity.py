"""Read-only current-version artifact integrity audit; no method/resource final acceptance implied."""
import json,csv,hashlib,time,math
from pathlib import Path
F=Path(__file__).resolve().parents[1]
from resource_lease import acquire_cpu_block
lease,lock=acquire_cpu_block(8);versions=json.loads((F/'configs/current_trial_versions.json').read_text());results=[];errors=[];warnings=[];beg=time.time()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
for board in ['budget','best']:
 for root in (F/'runs'/board).iterdir():
  if not root.is_dir():continue
  model=root.name.split('_',1)[1];suffix=versions.get(model,'')
  for run in root.glob('repeat*'):
   if not run.is_dir() or (suffix and not run.name.endswith(suffix)):continue
   accepted=run/'score_acceptance.json'
   if not accepted.exists():continue
   try:
    a=json.loads(accepted.read_text());fit=json.loads((run/'fit.json').read_text());status=json.loads((run/'status.json').read_text());issues=[];notes=[]
    if a.get('status')!='SEALED_FROZEN_EXPRESSION_SCORED':issues.append('Unexpected score acceptance status')
    if status.get('status')!='PREDICTION_COMPLETE':issues.append('Prediction status incomplete')
    for field,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:
     expected=a.get(field)
     if expected:
      if sha(run/name)!=expected:issues.append('Hash mismatch '+name)
     else:notes.append('Missing acceptance hash '+field)
    scores=list(csv.DictReader((run/'scores.csv').open()));seen=set()
    for r in scores:
     unit=r.get('unit') or r.get('condition') or (str(r.get('stage'))+':'+r.get('donor',''))
     if unit in seen:issues.append('Duplicate score unit '+unit)
     seen.add(unit)
     value=r.get('mean_expression_mse') or r.get('mean_mse')
     if value is None or not math.isfinite(float(value)) or float(value)<0:issues.append('Invalid mean RNA MSE '+unit)
    if fit.get('seed') not in [11017,22039,33071]:notes.append('Seed metadata missing or nonstandard')
    if not (run/'backend_parity.json').exists():notes.append('Backend evidence file missing')
    source=fit.get('adapter_sha256')
    if not source:notes.append('Adapter SHA missing')
    if not fit.get('cpu_resource_lease'):notes.append('Exclusive CPU lease receipt missing; final resource review needed')
    item=dict(board=board,matrix=root.name,trial=run.name,score_units=len(scores),integrity_pass=not issues,errors=issues,review_notes=notes,path=str(run));results.append(item)
    if issues:errors.append(item)
    if notes:warnings.append(item)
   except Exception as e:errors.append(dict(path=str(run),error=repr(e)))
result=dict(status='CURRENT_ARTIFACT_INTEGRITY_PASS_REQUIRES_METHOD_RESOURCE_REVIEW' if not errors else 'INTEGRITY_REVIEW_REQUIRED',scored_current_trials_checked=len(results),verified_trials=sum(r['integrity_pass'] for r in results),trials_with_metadata_review_notes=len(warnings),errors=errors,rows=results,seconds=time.time()-beg,cpu_resource_lease=lease,fair_final_acceptance=False,checked_unix=time.time());target=F/'protocol/current_artifact_integrity_audit.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(target);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','cpu_resource_lease']}))
