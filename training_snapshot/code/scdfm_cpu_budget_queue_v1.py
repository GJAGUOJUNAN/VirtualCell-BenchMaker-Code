"""Parallelize independent CPU fits without duplicating active trials or changing native math."""
import argparse,concurrent.futures,heapq,json,os,subprocess,time,shutil,hashlib
from pathlib import Path
from resource_lease import active_affinity_reservations
os.sched_setaffinity(0,set(range(128))) # dispatcher only
def worker_capacity():return 12-len(active_affinity_reservations())
F=Path(__file__).resolve().parents[1];SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python';ap=argparse.ArgumentParser();ap.add_argument('model',choices=['scDFM']);a=ap.parse_args();MODEL=a.model;PY=str(F/'runtime/envs/npu_py310/bin/python');SCRIPT='scdfm_native_cpu_trial_v4.py'
ROSTER=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];OWNED=next(x['datasets'] for x in json.loads((F/'configs/native_cpu_owned_scopes.json').read_text())['scopes'] if x['model']==MODEL and x['board']=='budget');DATASETS=[x['dataset'] for x in ROSTER if x['model']==MODEL and x['status']=='REAL_PREDICTION_SCORED' and x['dataset'] in OWNED];PANEL={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())}
def read(p):
 for _ in range(3):
  try:return json.loads(p.read_text()) if p.exists() else {}
  except json.JSONDecodeError:time.sleep(.05)
 return {}
def alive(st):
 try:return str(F) in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode(errors='replace')
 except OSError:return False
def live_native_job(job):
 board,d,c,seed,phase=job
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   argv=p.read_bytes().decode().split('\0')
   if not any(Path(v).name.startswith('scdfm_native') and v.endswith('.py') for v in argv):continue
   flags={argv[i]:argv[i+1] for i in range(len(argv)-1) if argv[i].startswith('--')}
   if all(flags.get(k)==v for k,v in {'--dataset':d,'--board':board,'--candidate':str(c),'--seed':str(seed),'--phase':phase}.items()):return True
  except (OSError,UnicodeDecodeError):pass
 return False

def live_scorer(out):
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   av=p.read_bytes().decode().split('\0')
   if str(F/'code/score_expression_v2.py') in av and str(out) in av:return True
  except (OSError,UnicodeDecodeError):pass
 return False

def run(job):
 board,d,c,seed,phase=job;out=F/'runs'/board/(d+'_'+MODEL)/(phase+'_c'+str(c)+'_s'+str(seed)+'_trainclock_v3');out.mkdir(parents=True,exist_ok=True)
 while not (out/'fit.json').exists() and (alive(read(out/'status.json')) or live_native_job(job)):time.sleep(10)
 if not (out/'fit.json').exists():
  old=read(out/'status.json')
  if old or any(out.iterdir()):
   prior=out/('preserved_before_native_cpu_capacity_'+str(time.time_ns()));prior.mkdir();evidence=[]
   for artifact in out.iterdir():
    if artifact.is_file():shutil.copy2(artifact,prior/artifact.name);evidence.append(dict(name=artifact.name,sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
   (prior/'manifest.json').write_text(json.dumps(evidence,indent=2))
  if old:(out/('prior_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(old,indent=2))
  env=os.environ.copy();env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1';env['NUMBA_CACHE_DIR']=str(F/'runtime/cache/numba_cpu_isolated_import_v2'/MODEL/board/d/out.name);env['JAX_COMPILATION_CACHE_DIR']=str(F/'runtime/cache/jax')
  cmd=[PY,str(F/'code'/SCRIPT),'--dataset',d,'--board',board,'--candidate',str(c),'--seed',str(seed),'--phase',phase]
  with (out/'execution.log').open('a') as log:
   child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env);(out/'process_handle.json').write_text(json.dumps(dict(pid=child.pid,command=cmd),indent=2));rc=child.wait();assert rc==0,dict(exit_code=rc,status=read(out/'status.json'))
 if phase=='repeat':
  while not (out/'score_acceptance.json').exists() and live_scorer(out):time.sleep(1)
  if not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code/score_expression_v2.py'),str(out),d,MODEL],check=True)
 subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True)
 fit=read(out/'fit.json')
 if phase=='hpo' and fit.get('best_validation_mse') is None and PANEL[d]['roles']['val']['rows']>0:
  with (out/'postbudget_native_validation.log').open('a') as log:subprocess.run([PY,str(F/'code/validate_scdfm_saved_hpo_checkpoint_v2.py'),str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
  validation=read(out/'postbudget_native_validation.json');assert validation['fit_sha256']==hashlib.sha256((out/'fit.json').read_bytes()).hexdigest() and validation['extra_optimizer_steps']==0 and validation['test_expression_loaded'] is False
  fit=dict(fit,best_validation_mse=validation['validation_mean_rna_mse'],supplemental_validation_evidence=dict(path=str(out/'postbudget_native_validation.json'),sha256=hashlib.sha256((out/'postbudget_native_validation.json').read_bytes()).hexdigest()))
 return fit
state=dict(pid=os.getpid(),model=MODEL,status='PARALLEL_CPU_HPO_AND_THREE_SEED_PIPELINE',workers=12,datasets=DATASETS,errors=[])
def save():state['updated_unix']=time.time();p=F/(MODEL+'_Budget_Queue_Status.json.tmp');p.write_text(json.dumps(state,indent=2));p.replace(F/(MODEL+'_Budget_Queue_Status.json'))
pending=[];serial=0;hpo_done={};scheduled=set();completed=0
def enqueue(job,priority):
 global serial
 serial+=1;heapq.heappush(pending,(priority,serial,job))
for board in ['budget']:
 for d in DATASETS:
  for c in range(3):enqueue((board,d,c,44089,'hpo'),1 if board=='budget' else 3)
save()
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
 active={}
 while pending or active:
  while pending and len(active)<worker_capacity():
   _,_,job=heapq.heappop(pending);active[pool.submit(run,job)]=job
  done,_=concurrent.futures.wait(active,timeout=2,return_when=concurrent.futures.FIRST_COMPLETED)
  if not done:
   state.update(active_tasks=len(active),pending_tasks=len(pending),current_capacity=worker_capacity());save();continue
  future=next(iter(done));job=active.pop(future);board,d,c,seed,phase=job
  try:fit=future.result()
  except Exception as error:state['errors'].append(dict(job=job,error=repr(error)));fit={}
  completed+=1
  if phase=='hpo':
   key=(board,d);hpo_done.setdefault(key,{})[c]=fit
   if len(hpo_done[key])==3 and key not in scheduled:
    candidates=hpo_done[key];values=[(x.get('best_validation_mse'),k) for k,x in candidates.items() if x.get('best_validation_mse') is not None];no_val=PANEL[d]['roles']['val']['rows']==0
    if all(candidates.values()) and (no_val or len(values)==3):
     choice=0 if no_val else min(values)[1];selection=dict(selected_candidate=choice,validation_results=values,test_used=False,no_validation_precommitted_default=no_val,protocol_version=2);selection['supplemental_validation_evidence']={str(k):x['supplemental_validation_evidence'] for k,x in candidates.items() if x.get('supplemental_validation_evidence')};selection_path=F/'configs'/(MODEL+'_'+board+'_'+d+'_trainclock_v3_selected.json')
     if selection_path.exists():assert read(selection_path)['selected_candidate']==choice,'Frozen selection cannot change'
     else:selection_path.write_text(json.dumps(selection,indent=2))
     scheduled.add(key)
     for s in [11017,22039,33071]:enqueue((board,d,choice,s,'repeat'),0 if board=='budget' else 2)
    else:state['errors'].append(dict(board=board,dataset=d,error='Not all3 native configurations yielded accepted fits/validation; final seeds not imputed'))
  state.update(completed_trial_tasks=completed,active_tasks=len(active),pending_tasks=len(pending));save()
state['status']='ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state['errors'] else 'OWNED_BEST_COHORTS_THREE_SEEDS_SCORED_OTHER_NPU_UNCHANGED';save()
