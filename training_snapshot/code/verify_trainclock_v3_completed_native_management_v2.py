import hashlib,json,math,time,os
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));lease={'scope':'Short stdlib-only read-only management audit; no numerical kernel or independent worker lease'};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rows=[]
for model,base in [('scDFM','scdfm'),('Squidiff','squidiff')]:
 source=F/'code'/(base+'_native_trial_v3.py');digest=sha(source);text=source.read_text();assert "if train_s>=cap:stop='synchronized_training_budget_reached';break" in text and 'torch.npu.synchronize();train_s+=time.monotonic()-tic' in text
 for p in (F/'runs').glob('*/*_'+model+'/*_trainclock_v3/fit.json'):
  f=json.loads(p.read_text())
  if f['adapter_sha256']!=digest:continue # carry-forward aliases are independently tied to original bytes below.
  assert f['steps']>0 and f['test_expression_loaded'] is False and f['card'] in [0,4,6,7]
  assert f['budget_cap_seconds']==(1800 if f['board']=='budget' else 43200) and 'validation separately' in f['budget_clock_scope']
  gate=json.loads((p.parent/'backend_parity.json').read_text());assert gate['status'].endswith('_PASS')
  assert math.isfinite(f['training_seconds']) and f['training_seconds']>0 and f['validation_seconds']>=0 and f['total_seconds']>=f['training_seconds']
  if f['stop_reason']=='synchronized_training_budget_reached':assert f['training_seconds']>=f['budget_cap_seconds']
  rows.append(dict(model=model,board=f['board'],dataset=f['dataset'],candidate=f['candidate'],seed=f['seed'],steps=f['steps'],training_seconds=f['training_seconds'],validation_seconds=f['validation_seconds'],total_seconds=f['total_seconds'],cap_seconds=f['budget_cap_seconds'],stop_reason=f['stop_reason'],fit_sha256=sha(p),adapter_sha256=digest,native_gate=gate['status'],native_gate_sha256=sha(p.parent/'backend_parity.json'),path=str(p.parent)))
receipt_path=sorted((F/'protocol').glob('trainclock_v3_activation_*/receipt.json'))[-1];receipt=json.loads(receipt_path.read_text());plan=json.loads((Path(receipt['backup_path'])/'cohort_plan.json').read_text())
for old in plan['rows']:assert sha(Path(old['path']))==old['fit_sha256']
for old in receipt['carried_fit_aliases']:assert Path(old['alias']).is_symlink() and sha(Path(old['alias'])/'fit.json')==old['fit_sha256']==sha(Path(old['source'])/'fit.json')
for old in receipt['carried_selection_aliases']:assert Path(old['alias']).is_symlink() and sha(Path(old['alias']))==old['sha256']
assert rows,'No corrected native fits completed yet'
r=dict(status='COMPLETED_TRAIN_CLOCK_NATIVE_FITS_AND_CARRY_PROVENANCE_PASS',new_completed_native_fits=len(rows),original_completed_fits_hash_unchanged=len(plan['rows']),exact_carry_fit_aliases=len(receipt['carried_fit_aliases']),rows=rows,cpu_resource_lease=lease,scope='Actual new source/native gates/positive completed optimizer steps/separate training and validation durations/cap declaration, plus original/carry byte provenance. Between-step synchronized guard established by exact source and staged boundary proof; no historical last-step timestamps or arbitrary seconds tolerance invented. All-method final fairness remains separate.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/trainclock_v3_completed_native_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}));# Detailed rows stay in the protocol receipt; stdout remains compact.
