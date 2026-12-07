"""Audit baseline-metric invariance across current seed/candidate/model score artifacts."""
import csv,json,math,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());seen={};errors=[];trials=0;comparisons=0
for p in (F/'runs').glob('*/*/repeat*/scores.csv'):
 model=p.parent.parent.name.split('_',1)[1];suffix=versions.get(model,'')
 if suffix and not p.parent.name.endswith(suffix):continue
 accept=json.loads((p.parent/'score_acceptance.json').read_text());trials+=1
 if accept.get('original_baseline_unchanged') is not True:errors.append(dict(path=str(p),issue='Missing unchanged-original-baseline declaration'))
 for row in csv.DictReader(p.open()):
  dataset=row['dataset'];u=row.get('condition') or row.get('unit') or (str(row.get('stage'))+':'+row.get('donor',''))
  for field in ['no_change_mse','baseline_mean_mse','optimized_baseline_mse','shared_baseline_energy','shared_optimized_baseline_energy','baseline_energy']:
   if row.get(field) in [None,'']:continue
   v=float(row[field]);key=(dataset,u,field,model if field=='baseline_energy' else '')
   if not math.isfinite(v):errors.append(dict(path=str(p),issue='Nonfinite baseline '+field));continue
   if key in seen:
    comparisons+=1
    if not math.isclose(v,seen[key]['value'],rel_tol=1e-10,abs_tol=1e-12):errors.append(dict(path=str(p),field=field,value=v,reference=seen[key]))
   else:seen[key]=dict(value=v,path=str(p))
r=dict(status='CURRENT_BASELINE_METRIC_INVARIANCE_PASS' if not errors else 'REVIEW_REQUIRED',current_scored_trials_checked=trials,unique_baseline_unit_fields=len(seen),repeated_metric_comparisons=comparisons,errors=errors,scope='Original/optimized baseline RNA metrics and shared Energy invariant across current boards/seeds/models; legacy baseline Energy compared within each historical model sampling scheme. Checks stored scores and acceptance declarations, not an independent re-computation from raw baseline/test data or complete original-file provenance.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/current_baseline_metric_invariance_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
