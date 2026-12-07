import collections,hashlib,json,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cpu_sha=sha(F/'code/cellot_native_cpu_trial_v3.py');sources={}
for base in [F/'code',F/'sources/revisions']:
 for p in base.rglob('*cellot*trial*.py'):
  sources.setdefault(sha(p),[]).append(str(p))
rows=[];groups=collections.defaultdict(list)
for p in (F/'runs').glob('*/*_CellOT/*/fit.json'):
 run=p.parent;f=json.loads(p.read_text());b=run.parent.parent.name;d=f['dataset'];hpo=run.name.startswith('hpo');g=json.loads((run/'backend_parity.json').read_text());actual_cpu=f['adapter_sha256']==cpu_sha
 assert f['adapter_sha256'] in sources and f['steps']>0 and f['test_expression_loaded'] is False
 cores=f['cpu_resource_lease']['cores'];assert len(cores)==8 and len(set(cores))==8 and set(cores)<=set(range(128))
 assert (run/'last_checkpoint.pt').stat().st_size>0
 if actual_cpu:assert f['card'] is None and f['peak_npu_allocated_bytes']==0 and g['status']=='NATIVE_CELLOT_CPU_TRANSPORT_SECOND_ORDER_GRADIENT_PASS'
 else:assert f['card'] in [0,4,6,7] and g['status']=='NATIVE_CELLOT_TRANSPORT_SECOND_ORDER_GRADIENT_PARITY_PASS'
 row=dict(board=b,dataset=d,phase='hpo' if hpo else 'repeat',candidate=f['candidate'],seed=f['seed'],steps=f['steps'],stop_reason=f['stop_reason'],actual_backend='CPU' if actual_cpu else 'NPU',adapter_sha256=f['adapter_sha256'],exact_source_paths=sources[f['adapter_sha256']],fit_sha256=sha(p),path=str(run))
 if hpo:assert f['seed']==44089
 else:
  c=json.loads((F/'configs'/('CellOT_'+b+'_'+d+'_selected.json')).read_text());assert c['test_used'] is False and f['candidate']==c['selected_candidate'] and f['seed'] in [11017,22039,33071]
  a=json.loads((run/'score_acceptance.json').read_text());assert a['prediction_sha256']==sha(run/'predictions.npz') and a['scores_sha256']==sha(run/'scores.csv');row.update(prediction_sha256=a['prediction_sha256'],scores_sha256=a['scores_sha256'])
 rows.append(row);groups[(b,d)].append(row)
assert len(groups)==8 and len(rows)==48
for k,rs in groups.items():
 assert len(rs)==6 and {r['candidate'] for r in rs if r['phase']=='hpo'}=={0,1,2} and {r['seed'] for r in rs if r['phase']=='repeat'}=={11017,22039,33071}
 if k==('best','D048'):assert all(r['steps']==100000 for r in rs),'No-validation native iteration limit must remain unchanged'
r=dict(status='ALL_CELLOT_NATIVE_FITS_AND_BOTH_BOARD_THREE_SEED_SCORES_VERIFIED',native_fits=len(rows),hpo_fits=sum(r['phase']=='hpo' for r in rows),scored_repeats=sum(r['phase']=='repeat' for r in rows),actual_backend_fit_counts=dict(collections.Counter(r['actual_backend'] for r in rows)),rows=rows,cpu_resource_lease=lease,scope='Exact adapter source/native gate/positive optimizer steps/checkpoint/8core lease/independent frozen selection/3seed coverage and sealed prediction-score hashes. Mixed actual CPU/NPU backends disclosed. This does not establish all methods or clock-scope fairness; computational seeds are not biological replicates.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/CellOT_all_native_tasks_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
