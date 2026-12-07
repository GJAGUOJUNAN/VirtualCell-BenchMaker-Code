"""Versioned training-clock correction; preserve/adopt all existing native children."""
import shutil,hashlib
import collections,concurrent.futures,fcntl,json,os,re,shlex,subprocess,time
from pathlib import Path
os.sched_setaffinity(0,set(range(128))) # dispatcher only; native tasks acquire their own8core block
F=Path(__file__).resolve().parents[1];PY=str(F/'runtime/envs/npu_py310/bin/python');SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python';CARDS=[7,0,4,6]
REGISTRY={}
ROSTER=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];PANEL={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())}
def read(p):
 for _ in range(3):
  try:return json.loads(p.read_text()) if p.exists() else {}
  except json.JSONDecodeError:time.sleep(.05)
 return {}
def proc_jobs():
 result=[]
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   argv=p.read_bytes().decode().strip('\0').split('\0')
   scripts=[v for v in argv if v.endswith('.py') and Path(v).parent==F/'code']
   if not scripts or 'native_trial' not in Path(scripts[0]).name or '--card' not in argv:continue
   flags={argv[i]:argv[i+1] for i in range(len(argv)-1) if argv[i].startswith('--')};result.append((int(p.parent.name),argv,flags))
  except (OSError,UnicodeDecodeError):pass
 return result
def existing(job):
 m,board,d,c,seed,phase=job;script=str(F/'code'/REGISTRY[m][0]);flags={'--dataset':d,'--board':board,'--candidate':str(c),'--seed':str(seed),'--phase':phase}
 canonical=lambda v:re.sub(r'_v[0-9]+(?=\.py$)','',Path(v).name)
 return [p for p,argv,f in proc_jobs() if any(canonical(v)==canonical(script) for v in argv if v.endswith('.py')) and all(f.get(k)==v for k,v in flags.items())]
def acquire():
 while True:
  used={int(f['--card']) for _,_,f in proc_jobs() if '--card' in f}
  for card in CARDS:
   if card in used:continue
   fd=(F/'protocol'/('npu_card_'+str(card)+'.lock')).open('a')
   try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return card,fd
   except BlockingIOError:fd.close()
  time.sleep(5)
def current_suffix(model):return read(F/'configs/current_trial_versions.json').get(model,'')

def run(job):
 m,board,d,c,seed,phase=job;out=F/'runs'/board/(d+'_'+m)/(phase+'_c'+str(c)+'_s'+str(seed)+current_suffix(m));out.mkdir(parents=True,exist_ok=True)
 # Adopt original live children including the import interval before status exists.
 while not (out/'fit.json').exists() and existing(job):time.sleep(10)
 if not (out/'fit.json').exists():
  old=read(out/'status.json')
  if old and m in ['scNODE','MIOFlow','CellOT','MAP']:
   prior=out/('preserved_before_native_io_time_fix_'+str(time.time_ns()));prior.mkdir();evidence=[]
   for artifact in out.iterdir():
    if artifact.is_file():shutil.copy2(artifact,prior/artifact.name);evidence.append(dict(name=artifact.name,sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
   (prior/'manifest.json').write_text(json.dumps(evidence,indent=2))
  if old:(out/('prior_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(old,indent=2))
  card,fd=acquire()
  try:
   cmd=[PY,str(F/'code'/REGISTRY[m][0]),'--dataset',d,'--board',board,'--candidate',str(c),'--seed',str(seed),'--phase',phase,'--card',str(card)];env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1'
   with (out/'execution.log').open('a') as log:
    child=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(cmd)],stdout=log,stderr=subprocess.STDOUT,env=env);(out/'process_handle.json').write_text(json.dumps(dict(pid=child.pid,command=cmd),indent=2))
    with (out/'resource_samples.jsonl').open('a') as samples:
     while child.poll() is None:
      smi=subprocess.run(['npu-smi','info'],capture_output=True,text=True);samples.write(json.dumps(dict(unix=time.time(),npu_smi=smi.stdout))+'\n');samples.flush();time.sleep(30)
    assert child.returncode==0,dict(exit_code=child.returncode,status=read(out/'status.json'))
  finally:fd.close()
 assert (out/'fit.json').exists(),read(out/'status.json')
 if phase=='repeat' and not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code'/REGISTRY[m][1]),str(out),d,m],check=True)
 subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True);return read(out/'fit.json')
state=dict(parent_error_resolution='protocol/scNODE_D065_scoring_error_resolution.json',pid=os.getpid(),status='ROUND_ROBIN_HPO_AND_THREE_SEED_PIPELINE',models=list(REGISTRY),cards=CARDS,workers=4,errors=[],policy='Round-robin model opportunities; independent native steps/budgets. Existing native children adopted, no training process killed.')
def save():
 state['updated_unix']=time.time();tmp=F/'NPU_Fair_Queue_Status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(F/'NPU_Fair_Queue_Status.json')
pending={m:collections.deque() for m in REGISTRY};rotation=collections.deque(REGISTRY);hpo={};scheduled=set();completed=0
def reload_registry():
 entries=read(F/'configs/npu_native_registry.json')
 for m,entry in entries.items():
  if m in REGISTRY:
   assert REGISTRY[m]==entry,'Active native adapter path cannot change; version separately'
   continue
  assert len(entry)==2 and all((F/'code'/v).is_file() for v in entry)
  REGISTRY[m]=entry;pending[m]=collections.deque();rotation.append(m)
  datasets=[x['dataset'] for x in ROSTER if x['model']==m and x['status']=='REAL_PREDICTION_SCORED']
  for board in ['budget','best']:
   for d in datasets:
    if any(x['model']==m and x['board']==board and (not x.get('datasets') or d in x['datasets']) for x in read(F/'configs/native_cpu_owned_scopes.json').get('scopes',[])):continue
    for c in range(3):pending[m].append((m,board,d,c,44089,'hpo'))
 state['models']=list(REGISTRY)
reload_registry()
def next_job():
 for _ in range(len(rotation)):
  m=rotation[0];rotation.rotate(-1)
  if pending[m]:return pending[m].popleft()
 return None
save()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 active={}
 while any(pending.values()) or active:
  reload_registry()
  while len(active)<4:
   job=next_job()
   if job is None:break
   active[pool.submit(run,job)]=job
  done,_=concurrent.futures.wait(active,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
  if not done:
   state.update(active_jobs=list(active.values()),pending_tasks={m:len(q) for m,q in pending.items()});save();continue
  future=next(iter(done));job=active.pop(future);m,board,d,c,seed,phase=job
  try:fit=future.result()
  except Exception as e:state['errors'].append(dict(job=job,error=repr(e)));fit={}
  completed+=1
  if phase=='hpo':
   key=(m,board,d);hpo.setdefault(key,{})[c]=fit
   if len(hpo[key])==3 and key not in scheduled:
    fits=hpo[key];values=[(x.get('best_validation_mse'),k) for k,x in fits.items() if x.get('best_validation_mse') is not None];no_val=PANEL[d]['roles']['val']['rows']==0
    if all(fits.values()) and (no_val or len(values)==3):
     chosen=0 if no_val else min(values)[1];selected=dict(selected_candidate=chosen,validation_results=values,test_used=False,no_validation_precommitted_default=no_val,protocol_version=2);p=F/'configs'/(m+'_'+board+'_'+d+current_suffix(m)+'_selected.json')
     if p.exists():assert read(p)['selected_candidate']==chosen,'Cannot change a frozen selected configuration'
     else:p.write_text(json.dumps(selected,indent=2))
     scheduled.add(key)
     for s in reversed([11017,22039,33071]):pending[m].appendleft((m,board,d,chosen,s,'repeat'))
    else:state['errors'].append(dict(model=m,board=board,dataset=d,error='All3 HPO fits and validation required; no imputation'))
  state.update(completed_trial_tasks=completed,active_jobs=list(active.values()),pending_tasks={m:len(q) for m,q in pending.items()});save()
state['status']='ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state['errors'] else 'ALL_REGISTERED_MODELS_BOTH_BOARDS_THREE_SEEDS_SCORED';save()
