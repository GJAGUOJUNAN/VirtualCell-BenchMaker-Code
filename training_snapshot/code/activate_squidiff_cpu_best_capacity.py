import hashlib,json,os,shutil,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());backup=F/'protocol'/('squidiff_cpu_best_capacity_transfer_'+stamp);backup.mkdir();qpath=F/'NPU_Fair_Queue_Status.json';q=json.loads(qpath.read_text());pid=q['pid'];assert b'npu_fair_queue_v19.py' in Path('/proc',str(pid),'cmdline').read_bytes()
roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];datasets=[x['dataset'] for x in roster if x['model']=='Squidiff' and x['status']=='REAL_PREDICTION_SCORED'];assert len(datasets)==3
all_datasets=list(datasets);datasets=[d for d in all_datasets if d=='D029' and (not (F/'runs/best'/(d+'_Squidiff')).exists() or not any(p.name.endswith('_trainclock_v3') for p in (F/'runs/best'/(d+'_Squidiff')).iterdir()))];excluded_untransferred_datasets=sorted(set(all_datasets)-set(datasets));assert datasets==['D029'],datasets
assert json.loads((F/'configs/current_trial_versions.json').read_text())['Squidiff']=='_trainclock_v3'
for d in datasets:assert not (F/'configs'/('Squidiff_best_'+d+'_trainclock_v3_selected.json')).exists()
assert not any(j[0]=='Squidiff' and j[1]=='best' and j[2] in datasets for j in q['active_jobs'])
oldfits=[]
for p in (F/'runs').glob('*/*_Squidiff/*/fit.json'):oldfits.append(dict(path=str(p),fit_sha256=sha(p),score_sha256=sha(p.parent/'scores.csv') if (p.parent/'scores.csv').exists() else None))
(backup/'completed_untouched.json').write_text(json.dumps(oldfits,indent=2));shutil.copy2(qpath,backup/qpath.name)
scopepath=F/'configs/native_cpu_owned_scopes.json';scopes=json.loads(scopepath.read_text()) if scopepath.exists() else dict(scopes=[])
assert not any(x['model']=='Squidiff' for x in scopes['scopes'])
if scopepath.exists():shutil.copy2(scopepath,backup/scopepath.name)
scopes['scopes'].append(dict(model='Squidiff',board='best',owner='squidiff_cpu_best_queue_v1.py',reason='Available independent8core capacity; training-only native CPU throughput probe. No validation/test performance input.',datasets=datasets))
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
for script,args,logname in [('npu_fair_queue_v20.py',[],'NPU_fair_queue_v20.log'),('squidiff_cpu_best_queue_v1.py',['Squidiff'],'Squidiff_CPU_best_queue_v1.log')]:
 with (F/'logs'/logname).open('a') as log:child=subprocess.Popen(['python3',str(F/'code'/script)]+args,cwd=str(F),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 children.append(dict(script=script,pid=child.pid));time.sleep(1);assert child.poll() is None
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
for r in oldfits:
 p=Path(r['path']);assert sha(p)==r['fit_sha256']
 if r['score_sha256']:assert sha(p.parent/'scores.csv')==r['score_sha256']
receipt=dict(status='Squidiff_PREVIOUSLY_UNSTARTED_BEST_NATIVE_CPU_QUEUE_ACTIVATED',old_supervisor_pid=pid,supervisors=children,original_native_children_preserved=before,original_completed_fits_untouched=len(oldfits),excluded_untransferred_best_datasets=excluded_untransferred_datasets,datasets=datasets,formal_pending_tasks=len(datasets)*6,max_cpu_workers=12,global_exclusive8core_blocks=16,npu_allowed_cards_unchanged=[0,4,6,7],adapter_sha256=sha(F/'code/squidiff_native_cpu_trial_v4.py'),scope='Best whole unstarted3HPO->3repeat cohorts only; original budget NPU jobs/results untouched. Current _trainclock_v3 retained; all legacy no-suffix completed files preserved; actual CPU backend/source recorded in every new fit. Dispatcher128core pool, workers exclusive8core blocks; CPU gates are CPU-vs-CPU, no new NPU equivalence claim.',checked_unix=time.time());(backup/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='original_native_children_preserved'}))
