import json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];digest=hashlib.sha256((F/'code/map_native_trial_v9.py').read_bytes()).hexdigest();rows=[]
for p in (F/'runs').glob('*/D007_MAP/repeat*/fit.json'):
 f=json.loads(p.read_text());a=p.parent/'score_acceptance.json'
 if f.get('adapter_sha256')!=digest or not a.exists():continue
 accepted=json.loads(a.read_text());assert accepted['status']=='SEALED_FROZEN_EXPRESSION_SCORED'
 for key,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:assert hashlib.sha256((p.parent/name).read_bytes()).hexdigest()==accepted[key]
 rows.append(dict(board=f['board'],seed=f['seed'],candidate=f['candidate'],steps=f['steps'],path=str(p.parent),prediction_sha256=accepted['prediction_sha256']))
assert rows,'No repaired MAP repeats scored yet'
r=dict(status='MAP_V9_ACTUAL_PREDICTION_AND_SCORE_VERIFIED',adapter_sha256=digest,scored_repeats=len(rows),rows=rows,fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/MAP_v9_scored_repeats_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
