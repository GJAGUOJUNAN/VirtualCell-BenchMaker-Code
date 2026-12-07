import collections,hashlib,json,os,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));lease={'scope':'Short stdlib-only read-only management audit; no numerical kernels or worker lease'};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();digest=sha(F/'code/scdfm_native_cpu_trial_v4.py');owned=next(x['datasets'] for x in json.loads((F/'configs/native_cpu_owned_scopes.json').read_text())['scopes'] if x['model']=='scDFM' and x['board']=='budget');rows=[];live=[];scores=0
for p in (F/'runs/budget').glob('*_scDFM/*/fit.json'):
 if not p.parent.name.endswith('_trainclock_v3'):continue
 f=json.loads(p.read_text())
 if f['dataset'] not in owned:continue
 g=json.loads((p.parent/'backend_parity.json').read_text());assert f['adapter_sha256']==digest and f['card'] is None and f['peak_npu_allocated_bytes']==0 and f['steps']>0 and 'CPU' in f['backend'] and f['test_expression_loaded'] is False
 assert g['status']=='NATIVE_SCDFM_CPU_ORIGIN_FLOW_MMD_GRADIENT_PASS';assert (p.parent/'last_checkpoint.pt').stat().st_size>0;assert len(f['cpu_resource_lease']['cores'])==8 and set(f['cpu_resource_lease']['cores'])<=set(range(128))
 assert 0<f['steps']<=200000 and f['batch_size']==48 and 'd_model512' in f['architecture'] and 'ntoken6000' in f['architecture']
 prior=json.loads((p.parent/'prior_provenance.json').read_text());assert prior['mask_sha256']==sha(p.parent/'native_training_coexpression_mask.pt')
 panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==f['dataset']);assert prior['training_sha256']==panel['roles']['train']['sha256']
 assert f['budget_cap_seconds']==1800 and 'validation separately measured and excluded' in f['budget_clock_scope']
 if f['stop_reason']=='official_200000_steps':assert f['steps']==200000
 if f['stop_reason']=='predeclared_validation_plateau':assert f['steps']>=10000
 if f['stop_reason']=='synchronized_training_budget_reached':assert f['training_seconds']>=1800
 row=dict(path=str(p.parent),fit_sha256=sha(p),board=f['board'],dataset=f['dataset'],candidate=f['candidate'],seed=f['seed'],steps=f['steps'],stop_reason=f['stop_reason'],actual_backend=f['backend'],training_seconds=f['training_seconds'],total_seconds=f['total_seconds'])
 if p.parent.name.startswith('repeat') and (p.parent/'d065_donor_mapping_repair.json').exists():
  fix=json.loads((p.parent/'d065_donor_mapping_repair.json').read_text());assert fix['prediction_values_unchanged'] and fix['fit_sha256']==sha(p);assert fix['original_prediction_sha256']==sha(Path(fix['preserved_original_path']));assert fix['mapped_prediction_sha256']==sha(p.parent/'predictions.npz')
 if p.parent.name.startswith('repeat') and (p.parent/'score_acceptance.json').exists():
  a=json.loads((p.parent/'score_acceptance.json').read_text());cfg=json.loads((F/'configs'/('scDFM_budget_'+f['dataset']+'_trainclock_v3_selected.json')).read_text());assert cfg['test_used'] is False and cfg['selected_candidate']==f['candidate'] and f['seed'] in [11017,22039,33071]
  for k,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:assert a[k]==sha(p.parent/name);row[k]=a[k]
  res=json.loads((p.parent/'score_resource_lease.json').read_text());assert res['all_threads_within_lease'];scores+=1
 rows.append(row)
for p in (F/'runs/budget').glob('*_scDFM/*/status.json'):
 if not p.parent.name.endswith('_trainclock_v3'):continue
 s=json.loads(p.read_text());pid=s.get('pid');proc=Path('/proc',str(pid))
 try:
  cmd=(proc/'cmdline').read_bytes().decode()
  if str(F/'code/scdfm_native_cpu_trial_v4.py') not in cmd:continue
  cores=s['cpu_resource_lease']['cores'];assert len(cores)==8 and s['card'] is None and set(cores)<=set(range(128))
  for t in (proc/'task').iterdir():
   try:assert os.sched_getaffinity(int(t.name))<=set(cores)
   except ProcessLookupError:pass
  gatepath=p.parent/'backend_parity.json';gate=json.loads(gatepath.read_text()) if gatepath.exists() else {};gate_pass=gate.get('status')=='NATIVE_SCDFM_CPU_ORIGIN_FLOW_MMD_GRADIENT_PASS'
  if s.get('status')=='NATIVE_TRAINING':assert gate_pass and s['budget_cap_seconds']==1800
  live.append(dict(pid=pid,path=str(p.parent),steps=s.get('steps',s.get('step')),stage=s.get('stage'),epoch=s.get('epoch'),cores=cores,native_cpu_gate_pass=gate_pass,status=s.get('status')))
 except FileNotFoundError:pass
receipt=sorted((F/'protocol').glob('scdfm_cpu_budget_capacity_transfer_*/completed_untouched.json'))[-1];original=json.loads(receipt.read_text())
for old in original:
 p=Path(old['path']);assert sha(p)==old['fit_sha256']
 if old['score_sha256']:assert sha(p.parent/'scores.csv')==old['score_sha256']
groups=collections.defaultdict(list)
for row in rows:
 assert row['stop_reason'] in ['official_200000_steps','predeclared_validation_plateau','synchronized_training_budget_reached'] and row['total_seconds']>0
 groups[row['dataset']].append(row)
if len(rows)==len(owned)*6 and scores==len(owned)*3:
 assert len(groups)==len(owned)
 for rs in groups.values():
  assert len(rs)==6 and {x['candidate'] for x in rs if Path(x['path']).name.startswith('hpo')}=={0,1,2} and {x['seed'] for x in rs if Path(x['path']).name.startswith('repeat')}=={11017,22039,33071}
budget_cases=[dict(path=x['path'],fit_sha256=x['fit_sha256'],steps=x['steps'],stop_reason=x['stop_reason'],training_seconds=x['training_seconds'],total_seconds=x['total_seconds']) for x in rows if x['training_seconds']>1800]
r=dict(unresolved_budget_boundary_count=len(budget_cases),budget_boundary_review_cases=budget_cases,budget_final_acceptance=False,status='ACTUAL_NATIVE_scDFM_CPU_BUDGET_FITS_SCORES_AND_OLD_COMPLETED_HASHES_VERIFIED',owned_budget_cohorts_complete=(len(rows)==len(owned)*6 and scores==len(owned)*3),max_reported_total_seconds=max((x['total_seconds'] for x in rows),default=None),stop_reason_counts=dict(collections.Counter(x['stop_reason'] for x in rows)),cpu_fits_checked=len(rows),hpo_fits=sum(Path(x['path']).name.startswith('hpo') for x in rows),scored_cpu_repeats=scores,live_cpu_jobs=len(live),live_native_cpu_gates_passed=sum(x['native_cpu_gate_pass'] for x in live),live_positive_saved_step_jobs=sum((x['steps'] or 0)>0 for x in live),live_saved_native_steps_sum=sum(x['steps'] or 0 for x in live),live_saved_epoch_min=min((x['epoch'] or 0 for x in live),default=None),live_saved_epoch_max=max((x['epoch'] or 0 for x in live),default=None),original_completed_fits_hash_unchanged=len(original),rows=rows,live_rows=live,cpu_resource_lease=lease,scope='Clock is frozen_trainclock_v3 optimizer-only; CPU operations are synchronous, validation/inference separately retained and excluded from training cap. End-to-end wall is not a30min cap; actual training overshoots stay pending final review, no invented tolerance. Actual native CPU gates/source/optimizer steps/checkpoint/sealed metric hashes/selection and8core scoring leases; live per-thread affinity and original completed fit/score byte invariance. Computational seeds, no new NPU equivalence or final fairness claim.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/scDFM_CPU_budget_runtime_and_scored_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','live_rows','cpu_resource_lease']}))
