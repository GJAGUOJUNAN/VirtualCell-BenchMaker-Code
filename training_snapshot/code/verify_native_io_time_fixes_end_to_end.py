import json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];cases=[('CellOT','D015','cellot_native_trial_v2.py'),('scNODE','D008','scnode_native_trial_v2.py'),('MIOFlow','D008','mioflow_native_trial_v2.py')];rows=[]
for model,dataset,source in cases:
 digest=hashlib.sha256((F/'code'/source).read_bytes()).hexdigest();matches=[]
 for p in (F/'runs/budget'/(dataset+'_'+model)).glob('repeat*/fit.json'):
  fit=json.loads(p.read_text());run=p.parent
  if fit.get('adapter_sha256')!=digest or not (run/'score_acceptance.json').exists():continue
  accepted=json.loads((run/'score_acceptance.json').read_text());matches.append(dict(seed=fit['seed'],path=str(run),score_units=accepted.get('conditions'),prediction_sha256=accepted.get('prediction_sha256'),best_checkpoint_exists=(run/'best_checkpoint.pt').exists()))
 rows.append(dict(model=model,dataset=dataset,board='budget',source=source,adapter_sha256=digest,scored_current_repaired_trials=len(matches),three_seeds_end_to_end_verified=len(matches)==3 and {x['seed'] for x in matches}=={11017,22039,33071},records=matches))
r=dict(status='REPAIRED_NATIVE_IO_TIME_ENDPOINT_END_TO_END_EVIDENCE',scope='Actual immutable repaired adapter SHA plus generated predictions and accepted frozen scores. No claim of full-method/resource final acceptance or separate historical checkpoint-loader test.',rows=rows,updated_unix=time.time(),fair_final_acceptance=False);(F/'protocol/native_io_time_fix_end_to_end_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({x['model']:dict(scored=x['scored_current_repaired_trials'],three_seed_pass=x['three_seeds_end_to_end_verified']) for x in rows}))
