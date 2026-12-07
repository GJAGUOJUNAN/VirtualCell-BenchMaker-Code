import json,hashlib,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);digest=hashlib.sha256((F/'code/cellot_native_cpu_trial_v3.py').read_bytes()).hexdigest();rows=[]
for p in (F/'runs/best').glob('*_CellOT/repeat*/score_acceptance.json'):
 run=p.parent;f=json.loads((run/'fit.json').read_text())
 if f.get('adapter_sha256')!=digest:continue
 a=json.loads(p.read_text());g=json.loads((run/'backend_parity.json').read_text());cfg=json.loads((F/'configs'/('CellOT_best_'+f['dataset']+'_selected.json')).read_text())
 assert f['card'] is None and f['peak_npu_allocated_bytes']==0 and f['steps']>0 and 'CPU' in f['backend'];assert g['status']=='NATIVE_CELLOT_CPU_TRANSPORT_SECOND_ORDER_GRADIENT_PASS';assert f['candidate']==cfg['selected_candidate'] and cfg['test_used'] is False
 assert f['seed'] in [11017,22039,33071] and f['test_expression_loaded'] is False
 for key,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:assert hashlib.sha256((run/name).read_bytes()).hexdigest()==a[key]
 rows.append(dict(dataset=f['dataset'],seed=f['seed'],candidate=f['candidate'],native_outer_steps=f['steps'],stop_reason=f['stop_reason'],actual_backend=f['backend'],path=str(run),prediction_sha256=a['prediction_sha256'],score_sha256=a['scores_sha256']))
assert rows,'No CPU best repeats completed yet'
r=dict(status='ACTUAL_NATIVE_CPU_CELLOT_BEST_PREDICTIONS_AND_SCORES_VERIFIED',scored_cpu_repeats=len(rows),adapter_sha256=digest,rows=rows,cpu_resource_lease=lease,scope='Actual native CPU fit/gate/checkpoint selection and sealed score hashes; original completed NPU fits unchanged. No NPU equivalence or full fairness acceptance claimed.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/CellOT_CPU_best_scored_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
