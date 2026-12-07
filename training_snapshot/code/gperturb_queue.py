"""All GPerturb matrices, both boards,3 candidates and3 independent final seeds."""
import concurrent.futures,fcntl,json,os,shlex,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];PY='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python';SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python';CARDS=[7,0,4,6]
def read(p):
 try:return json.loads(p.read_text()) if p.exists() else {}
 except json.JSONDecodeError:return {}
def alive(st):
 try:return str(F) in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode(errors='replace')
 except OSError:return False
def acquire():
 while True:
  active=[]
  for p in (F/'runs').glob('*/*/*/status.json'):
   st=read(p)
   if st.get('status')=='NATIVE_TRAINING' and alive(st):active.append(st.get('card'))
  for card in CARDS:
   if card in active:continue
   fd=(F/'protocol'/('npu_card_'+str(card)+'.lock')).open('a')
   try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return card,fd
   except BlockingIOError:fd.close()
  time.sleep(10)
def run(d,board,c,seed,phase):
 out=F/'runs'/board/(d+'_GPerturb')/(phase+'_c'+str(c)+'_s'+str(seed));out.mkdir(parents=True,exist_ok=True)
 while alive(read(out/'status.json')):time.sleep(10)
 if (out/'fit.json').exists():
  if phase=='repeat' and not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code/score_expression.py'),str(out),d,'GPerturb'],check=True)
  return read(out/'status.json')
 old=read(out/'status.json')
 if old:(out/('prior_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(old,indent=2))
 card,fd=acquire()
 try:
  command=[PY,str(F/'code/gperturb_native_trial.py'),'--dataset',d,'--board',board,'--candidate',str(c),'--seed',str(seed),'--phase',phase,'--card',str(card)]
  env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1'
  with (out/'execution.log').open('a') as log:
   child=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(command)],stdout=log,stderr=subprocess.STDOUT,env=env)
   with (out/'resource_samples.jsonl').open('a') as samples:
    while child.poll() is None:
     smi=subprocess.run(['npu-smi','info'],capture_output=True,text=True);samples.write(json.dumps(dict(unix=time.time(),npu_smi=smi.stdout))+'\n');samples.flush();time.sleep(30)
   assert child.returncode==0,read(out/'status.json')
 finally:fd.close()
 if phase=='repeat':subprocess.run([SCORE,str(F/'code/score_expression.py'),str(out),d,'GPerturb'],check=True)
 subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True)
 return read(out/'status.json')
state=dict(pid=os.getpid(),status='GPERTURB_NATIVE_HPO_RUNNING')
def save():state['updated_unix']=time.time();(F/'GPerturb_Queue_Status.json').write_text(json.dumps(state,indent=2))
def hpo(c):
 results=[]
 for board in ['budget','best']:
  for d in ['D029','D036','D045']:
   try:results.append(run(d,board,c,44089,'hpo'))
   except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e)))
 return results
save()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['hpo_results']=list(pool.map(hpo,range(3)))
selected={}
for board in ['budget','best']:
 for d in ['D029','D036','D045']:
  values=[]
  for c in range(3):
   fit=read(F/'runs'/board/(d+'_GPerturb')/('hpo_c'+str(c)+'_s44089')/'fit.json')
   if fit.get('best_validation_mse') is not None:values.append((fit['best_validation_mse'],c))
  if len(values)!=3:state.setdefault('review_required',[]).append((board,d));continue
  selected[(board,d)]=min(values)[1];(F/'configs'/('GPerturb_'+board+'_'+d+'_selected.json')).write_text(json.dumps(dict(selected_candidate=min(values)[1],validation_results=values,test_used=False),indent=2))
state['status']='GPERTURB_THREE_SEED_REFITS_RUNNING';save()
def repeats(seed):
 results=[]
 for (board,d),c in selected.items():
  try:results.append(run(d,board,c,seed,'repeat'))
  except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e)))
 return results
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['repeat_results']=list(pool.map(repeats,[11017,22039,33071]))
state['status']='GPERTURB_ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state.get('review_required') or any(x.get('status')=='REVIEW_REQUIRED' for group in state['repeat_results'] for x in group) else 'GPERTURB_BOTH_BOARDS_THREE_SEEDS_SCORED';save()
