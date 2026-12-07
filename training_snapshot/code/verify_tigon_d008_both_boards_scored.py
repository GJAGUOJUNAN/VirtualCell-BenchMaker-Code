import json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];digest=hashlib.sha256((F/'code/tigon_native_cpu_trial_v2.py').read_bytes()).hexdigest();rows=[]
for board in ['budget','best']:
 found=[]
 for p in (F/'runs'/board/'D008_TIGON').glob('repeat*/fit.json'):
  f=json.loads(p.read_text());a=p.parent/'score_acceptance.json'
  if f.get('adapter_sha256')!=digest or not a.exists():continue
  acc=json.loads(a.read_text());assert acc['status']=='SEALED_FROZEN_EXPRESSION_SCORED'
  for key,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:assert hashlib.sha256((p.parent/name).read_bytes()).hexdigest()==acc[key]
  assert f['steps']>0;gate=json.loads((p.parent/'backend_parity.json').read_text());assert 'PASS' in gate['status'];found.append(dict(seed=f['seed'],steps=f['steps'],path=str(p.parent),prediction_sha256=acc['prediction_sha256']))
 assert len(found)==3 and {r['seed'] for r in found}=={11017,22039,33071},(board,found)
 rows.append(dict(board=board,verified_repeats=3,records=found))
r=dict(status='TIGON_D008_REPAIRED_NATIVE_TIME_AXIS_BOTH_BOARDS_THREE_SEEDS_SCORED',adapter_sha256=digest,rows=rows,scope='Actual repaired native CPU adapter fit,checkpoint gate,prediction and sealed score hashes. CPU backend, no NPU equivalence or full-method final acceptance claimed.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/TIGON_D008_both_boards_scored_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(dict(status=r['status'],verified_repeats=6,fair_final_acceptance=False)))
