import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];groups=[];errors=[]
for root in (F/'runs').glob('*/*_chemCPA'):
 records=[]
 for p in root.glob('repeat*_initseed_v2/fit.json'):
  r=json.loads(p.read_text());seed=r.get('seed');initial=r.get('initialization_seed');digest=r.get('initialization_state_sha256');records.append(dict(seed=seed,initialization_seed=initial,sha256=digest,path=str(p)))
  if seed!=initial or not digest:errors.append(str(p))
 if records:
  valid_seeds={r['seed'] for r in records};complete=valid_seeds=={11017,22039,33071};distinct=len({r['sha256'] for r in records})==len(records)
  if not distinct:errors.append('Duplicate initialization '+str(root))
  groups.append(dict(board=root.parent.name,matrix=root.name,three_seed_complete=complete,independent_initial_state_hashes=distinct,records=records))
result=dict(status='PARTIAL_CURRENT_SEED_VERIFICATION_PASS' if not errors else 'REVIEW_REQUIRED',verified_complete_groups=sum(g['three_seed_complete'] for g in groups),groups=groups,errors=errors,all_matrix_reassessment_complete=False,verified_unix=time.time())
(F/'protocol/chemCPA_initseed_v2_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='groups'}));assert not errors
