import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());issues=[];checked=0
for p in (F/'runs/best').glob('*/*/fit.json'):
 model=p.parent.parent.name.split('_',1)[1];suffix=versions.get(model,'')
 if suffix and not p.parent.name.endswith(suffix):continue
 r=json.loads(p.read_text());checked+=1;cap=r.get('budget_cap_seconds');reason=str(r.get('stop_reason',''));duration=r.get('training_seconds',0) or 0
 if (cap==14400 or (not cap and 14300<=duration<=15000)) and any(x in reason.lower() for x in ['budget','timeout','wall_time']):issues.append(dict(path=str(p),model=model,declared_cap=cap,stop_reason=reason,training_seconds=duration,action='Versioned extension/refit under effective12h cap required; retain old artifact'))
result=dict(status='OLD4H_BEST_CUTOFF_REVIEW_REQUIRED' if issues else 'NO_MATCHING_OLD4H_BEST_CUTOFF_FOUND',completed_current_best_fits_checked=checked,issues=issues,scope='Read actual cap/stop_reason/time in current-version fits. Missing metadata or backend fidelity requires separate final audit; this is not full acceptance.',unix=time.time());(F/'protocol/old4h_best_cutoff_preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
