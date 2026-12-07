import ast,hashlib,json,time
from pathlib import Path
import numpy as np
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=F/'code/score_temporal_before_donor_mapping_v2.py';new=F/'code/score_temporal.py'
a=ast.parse(old.read_text());b=ast.parse(new.read_text());dump=lambda n:ast.dump(n,include_attributes=False)
for node in a.body:
 if isinstance(node,(ast.FunctionDef,ast.For,ast.With)):assert dump(node) in [dump(x) for x in b.body],getattr(node,'name',node.lineno)
run=F/'runs/budget/D065_scNODE/repeat_c2_s11017';r=json.loads((run/'d065_donor_mapping_repair.json').read_text());ac=json.loads((run/'score_acceptance.json').read_text());assert sha(run/'fit.json')==r['fit_sha256'];assert sha(Path(r['preserved_original_path']))==r['original_prediction_sha256'];assert sha(run/'predictions.npz')==r['mapped_prediction_sha256']==ac['prediction_sha256'];assert sha(run/'scores.csv')==ac['scores_sha256'];assert ac['conditions']==12
with np.load(run/'predictions.npz',allow_pickle=False) as fixed,np.load(r['preserved_original_path'],allow_pickle=False) as raw:assert np.array_equal(fixed['pred'],raw['pred'][r['retained_row_indices']]) and np.array_equal(fixed['genes'],raw['genes'])
q=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());errors=[e for e in q['errors'] if e.get('job')==['scNODE','budget','D065',2,11017,'repeat']];assert len(errors)==1
out=dict(status='HISTORICAL_QUEUE_SCORING_ERROR_RESOLVED_WITH_PRESERVED_PREDICTIONS',resolved_job=errors[0],original_queue_error_retained=True,original_scorer_sha256=sha(old),repaired_scorer_sha256=sha(new),native_training_fit_unchanged_sha256=sha(run/'fit.json'),original_prediction_sha256=r['original_prediction_sha256'],scored_prediction_sha256=ac['prediction_sha256'],scores_sha256=ac['scores_sha256'],retained_test_endpoints=12,excluded_validation_donor_outputs=len(r['excluded_unscored_validation_donor_endpoints']),metric_functions_and_original_top_level_for_with_ast_unchanged=True,cpu_resource_lease=lease,fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/scNODE_D065_scoring_error_resolution.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['cpu_resource_lease','resolved_job']}))
