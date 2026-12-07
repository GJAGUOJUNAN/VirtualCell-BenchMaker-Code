import collections,hashlib,json,os,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));lease={'scope':'Short stdlib-only read-only management audit; no numerical kernels or worker lease'};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();digest=sha(F/'code/map_native_cpu_trial_v10.py');owned=next(x['datasets'] for x in json.loads((F/'configs/native_cpu_owned_scopes.json').read_text())['scopes'] if x['model']=='MAP' and x['board']=='best');rows=[];live=[];scores=0
for p in (F/'runs/best').glob('*_MAP/*/fit.json'):
 f=json.loads(p.read_text())
 if f['dataset'] not in owned:continue
 g=json.loads((p.parent/'backend_parity.json').read_text());assert f['adapter_sha256']==digest and f['card'] is None and f['peak_npu_allocated_bytes']==0 and f['steps']>0 and 'CPU' in f['backend'] and f['test_expression_loaded'] is False
 assert g['status']=='NATIVE_MAP_CPU_SE_KG_HEAD_JOINT_LOSS_GRADIENT_PASS';assert (p.parent/'last_checkpoint.pt').stat().st_size>0;assert len(f['cpu_resource_lease']['cores'])==8 and set(f['cpu_resource_lease']['cores'])<=set(range(128))
 assert 0<f['epochs']<=100 and f['set_size']==24 and f['gradient_accumulation']==2 and f['all_training_cells_encoded'] and not f['training_subsample']
 cache=f['frozen_feature_cache_receipt'];assert cache['device'].startswith('Native CPU full SE') and cache['zero_training_subsample'] and f['training_seconds']>=cache['cold_feature_preparation_seconds']
 if f['stop_reason']=='official100_epochs':assert f['epochs']==100
 if f['stop_reason']=='predeclared_validation_plateau':assert f['epochs']>=25
 row=dict(path=str(p.parent),fit_sha256=sha(p),board=f['board'],dataset=f['dataset'],candidate=f['candidate'],seed=f['seed'],steps=f['steps'],epochs=f['epochs'],stop_reason=f['stop_reason'],actual_backend=f['backend'],training_seconds=f['training_seconds'],total_seconds=f['total_seconds'])
 if p.parent.name.startswith('repeat') and (p.parent/'d065_donor_mapping_repair.json').exists():
  fix=json.loads((p.parent/'d065_donor_mapping_repair.json').read_text());assert fix['prediction_values_unchanged'] and fix['fit_sha256']==sha(p);assert fix['original_prediction_sha256']==sha(Path(fix['preserved_original_path']));assert fix['mapped_prediction_sha256']==sha(p.parent/'predictions.npz')
 if p.parent.name.startswith('repeat') and (p.parent/'score_acceptance.json').exists():
  a=json.loads((p.parent/'score_acceptance.json').read_text());cfg=json.loads((F/'configs'/('MAP_best_'+f['dataset']+'_selected.json')).read_text());assert cfg['test_used'] is False and cfg['selected_candidate']==f['candidate'] and f['seed'] in [11017,22039,33071]
  for k,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:assert a[k]==sha(p.parent/name);row[k]=a[k]
  res=json.loads((p.parent/'score_resource_lease.json').read_text());assert res['all_threads_within_lease'];scores+=1
 rows.append(row)
for p in (F/'runs/best').glob('*_MAP/*/status.json'):
 s=json.loads(p.read_text());pid=s.get('pid');proc=Path('/proc',str(pid))
 try:
  cmd=(proc/'cmdline').read_bytes().decode()
  if str(F/'code/map_native_cpu_trial_v10.py') not in cmd:continue
  cores=s['cpu_resource_lease']['cores'];assert len(cores)==8 and s['card'] is None and set(cores)<=set(range(128))
  for t in (proc/'task').iterdir():
   try:assert os.sched_getaffinity(int(t.name))<=set(cores)
   except ProcessLookupError:pass
  gatepath=p.parent/'backend_parity.json';gate=json.loads(gatepath.read_text()) if gatepath.exists() else {};gate_pass=gate.get('status')=='NATIVE_MAP_CPU_SE_KG_HEAD_JOINT_LOSS_GRADIENT_PASS'
  if s.get('status')=='NATIVE_TRAINING':assert gate_pass
  cache_receipt=F/'runtime/cache/MAP_native_cpu_v10'/s['dataset']/'receipt.json';cold=json.loads(cache_receipt.read_text()) if cache_receipt.exists() else {}
  encoded=s.get('encoded_training_cells');total=s.get('total_training_cells')
  if s.get('stage')=='NATIVE_PERTURBATION_HEAD':
   assert cold['device'].startswith('Native CPU full SE') and s['frozen_feature_preparation_charged_seconds']==cold['cold_feature_preparation_seconds'];encoded=total=cold['training_cells']
  live.append(dict(pid=pid,path=str(p.parent),steps=s.get('steps',s.get('step')),stage=s.get('stage'),encoded_training_cells=encoded,total_training_cells=total,cold_preparation_seconds=cold.get('cold_feature_preparation_seconds'),epoch=s.get('epoch'),cores=cores,native_cpu_gate_pass=gate_pass,status=s.get('status')))
 except FileNotFoundError:pass
receipt=sorted((F/'protocol').glob('map_cpu_best_capacity_transfer_*/completed_untouched.json'))[-1];original=json.loads(receipt.read_text())
for old in original:
 p=Path(old['path']);assert sha(p)==old['fit_sha256']
 if old['score_sha256']:assert sha(p.parent/'scores.csv')==old['score_sha256']
groups=collections.defaultdict(list)
for row in rows:
 assert row['stop_reason'] in ['official100_epochs','predeclared_validation_plateau','wall_time_budget_reached'] and row['total_seconds']>0
 groups[row['dataset']].append(row)
if len(rows)==len(owned)*6 and scores==len(owned)*3:
 assert len(groups)==len(owned)
 for rs in groups.values():
  assert len(rs)==6 and {x['candidate'] for x in rs if Path(x['path']).name.startswith('hpo')}=={0,1,2} and {x['seed'] for x in rs if Path(x['path']).name.startswith('repeat')}=={11017,22039,33071}
budget_cases=[dict(path=x['path'],fit_sha256=x['fit_sha256'],steps=x['steps'],stop_reason=x['stop_reason'],training_seconds=x['training_seconds'],total_seconds=x['total_seconds']) for x in rows if x['total_seconds']>=43200 or x['training_seconds']>=43200]
r=dict(unresolved_budget_boundary_count=len(budget_cases),budget_boundary_review_cases=budget_cases,budget_final_acceptance=False,status='ACTUAL_NATIVE_MAP_CPU_BEST_FITS_SCORES_AND_OLD_COMPLETED_HASHES_VERIFIED',owned_best_cohorts_complete=(len(rows)==len(owned)*6 and scores==len(owned)*3),max_reported_total_seconds=max((x['total_seconds'] for x in rows),default=None),stop_reason_counts=dict(collections.Counter(x['stop_reason'] for x in rows)),cpu_fits_checked=len(rows),hpo_fits=sum(Path(x['path']).name.startswith('hpo') for x in rows),scored_cpu_repeats=scores,live_cpu_jobs=len(live),live_cold_encoding_jobs=sum(x.get('stage')=='FROZEN_SE_TRAINING_FEATURE_PREPARATION' for x in live),live_encoded_training_cells_sum=sum(x.get('encoded_training_cells') or 0 for x in live),live_total_training_cells_sum=sum(x.get('total_training_cells') or 0 for x in live),live_native_cpu_gates_passed=sum(x['native_cpu_gate_pass'] for x in live),live_positive_saved_step_jobs=sum((x['steps'] or 0)>0 for x in live),live_saved_native_steps_sum=sum(x['steps'] or 0 for x in live),live_saved_epoch_min=min((x['epoch'] or 0 for x in live),default=None),live_saved_epoch_max=max((x['epoch'] or 0 for x in live),default=None),original_completed_fits_hash_unchanged=len(original),rows=rows,live_rows=live,cpu_resource_lease=lease,scope='Budget-boundary cases are explicitly pending final review, never certified as hard-cap compliant by this artifact audit. No per-step historical timestamps or arbitrary overrun allowance inferred. Actual native CPU gates/source/optimizer steps/checkpoint/sealed metric hashes/selection and8core scoring leases; original between-microbatch wall guard plus measured full CPU cold-encoding charge retained, no arbitrary overcap tolerance or final-fairness claim; live per-thread affinity and original completed fit/score byte invariance. Computational seeds, no new NPU equivalence or final fairness claim.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/MAP_CPU_best_runtime_and_scored_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','live_rows','cpu_resource_lease']}))
