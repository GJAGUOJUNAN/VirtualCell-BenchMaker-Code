import hashlib,json,os,shutil,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());backup=F/'protocol'/('scdfm_cpu_budget_capacity_transfer_'+stamp);backup.mkdir();qpath=F/'NPU_Fair_Queue_Status.json';q=json.loads(qpath.read_text());pid=q['pid'];assert b'npu_fair_queue_v23.py' in Path('/proc',str(pid),'cmdline').read_bytes()
from resource_lease import budget_for_board
assert budget_for_board('budget')==1800 and budget_for_board('best')==43200
probe=json.loads((F/'protocol/scDFM_native_CPU_throughput_probe.json').read_text());assert probe['dataset']=='D029' and probe['cpu_source_sha256']==sha(F/'code/scdfm_native_cpu_trial_v4.py') and probe['formal_fit_or_score_count']==0
assert not (F/'code/npu_fair_queue_v24.py').exists()
shutil.copy2(F/'code/npu_fair_queue_v23.py',F/'code/npu_fair_queue_v24.py')
roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];datasets=[x['dataset'] for x in roster if x['model']=='scDFM' and x['status']=='REAL_PREDICTION_SCORED'];assert len(datasets)==3
all_datasets=list(datasets);datasets=[d for d in all_datasets if d=='D029' and (not (F/'runs/budget'/(d+'_scDFM')).exists() or not any(p.name.endswith('_trainclock_v3') for p in (F/'runs/budget'/(d+'_scDFM')).iterdir()))];excluded_untransferred_datasets=sorted(set(all_datasets)-set(datasets));assert datasets==['D029'],datasets
assert json.loads((F/'configs/current_trial_versions.json').read_text())['scDFM']=='_trainclock_v3'
for d in datasets:assert not (F/'configs'/('scDFM_budget_'+d+'_trainclock_v3_selected.json')).exists()
assert not any(j[0]=='scDFM' and j[1]=='budget' and j[2] in datasets for j in q['active_jobs'])
oldfits=[]
for p in (F/'runs').glob('*/*_scDFM/*/fit.json'):oldfits.append(dict(path=str(p),fit_sha256=sha(p),score_sha256=sha(p.parent/'scores.csv') if (p.parent/'scores.csv').exists() else None))
(backup/'completed_untouched.json').write_text(json.dumps(oldfits,indent=2));shutil.copy2(qpath,backup/qpath.name)
scopepath=F/'configs/native_cpu_owned_scopes.json';scopes=json.loads(scopepath.read_text()) if scopepath.exists() else dict(scopes=[])
assert not any(x['model']=='scDFM' and x['board']=='budget' for x in scopes['scopes'])
if scopepath.exists():shutil.copy2(scopepath,backup/scopepath.name)
scopes['scopes'].append(dict(model='scDFM',board='budget',owner='scdfm_cpu_budget_queue_v1.py',reason='Available independent8core capacity; training-only native CPU throughput probe. No validation/test performance input.',datasets=datasets))
def snapshot():
 rows=[]
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   av=p.read_bytes().decode().split('\0');assert not any(str(F/'code/score_') in x for x in av),'Scorer live; defer supervisor-only handoff'
   if any(str(F/'code') in x and 'native' in x and 'trial' in x for x in av):rows.append(dict(pid=int(p.parent.name),cmdline=av,start_ticks=(p.parent/'stat').read_text().rsplit(')',1)[1].split()[19]))
  except (OSError,UnicodeDecodeError):pass
 return rows
before=snapshot();os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid),'cmdline').exists():break
 time.sleep(.1)
assert not Path('/proc',str(pid),'cmdline').exists()
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
tmp=scopepath.with_suffix('.tmp');tmp.write_text(json.dumps(scopes,indent=2));tmp.replace(scopepath)
children=[]
for script,args,logname in [('npu_fair_queue_v24.py',[],'NPU_fair_queue_v24.log'),('scdfm_cpu_budget_queue_v1.py',['scDFM'],'scDFM_CPU_budget_queue_v1.log')]:
 with (F/'logs'/logname).open('a') as log:child=subprocess.Popen(['python3',str(F/'code'/script)]+args,cwd=str(F),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 children.append(dict(script=script,pid=child.pid));time.sleep(1);assert child.poll() is None
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
for r in oldfits:
 p=Path(r['path']);assert sha(p)==r['fit_sha256']
 if r['score_sha256']:assert sha(p.parent/'scores.csv')==r['score_sha256']
receipt=dict(status='scDFM_PREVIOUSLY_UNSTARTED_BUDGET_NATIVE_CPU_QUEUE_ACTIVATED',old_supervisor_pid=pid,supervisors=children,original_native_children_preserved=before,original_completed_fits_untouched=len(oldfits),excluded_untransferred_best_datasets=excluded_untransferred_datasets,datasets=datasets,formal_pending_tasks=len(datasets)*6,max_cpu_workers=12,global_exclusive8core_blocks=16,npu_allowed_cards_unchanged=[0,4,6,7],adapter_sha256=sha(F/'code/scdfm_native_cpu_trial_v4.py'),scope='Budget whole unstarted D0293HPO->3repeat cohort only; original1800 optimizer-second cap and independent selection. Other budget/partial NPU jobs/results unchanged. Current _trainclock_v3 retained; all legacy no-suffix completed files preserved; actual CPU backend/source recorded in every new fit. Dispatcher128core pool, workers exclusive8core blocks; CPU gates are CPU-vs-CPU, no new NPU equivalence claim.',checked_unix=time.time());(backup/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='original_native_children_preserved'}))
