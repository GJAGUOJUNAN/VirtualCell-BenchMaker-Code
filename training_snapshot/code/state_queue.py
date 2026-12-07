"""Persistently execute native State HPO then three independent seeds on free NPU cards."""
import concurrent.futures,fcntl,json,os,shlex,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];PY='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python';SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python'
def status(path):return json.loads(path.read_text()) if path.exists() else {}
def alive(st):
 pid=st.get('pid')
 if not pid:return False
 try:return 'state_native_trial.py' in Path('/proc',str(pid),'cmdline').read_bytes().decode(errors='replace')
 except OSError:return False
def run_trial(d,board,candidate,seed,card,phase):
 out=F/'runs'/board/(d+'_State')/(phase+'_c'+str(candidate)+'_s'+str(seed));out.mkdir(parents=True,exist_ok=True)
 while alive(status(out/'status.json')):time.sleep(15)
 if (out/'fit.json').exists():
  if phase=='repeat' and not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code/score_expression.py'),str(out),d,'State'],check=True)
  return status(out/'status.json')
 st=status(out/'status.json')
 if st.get('status')=='REVIEW_REQUIRED':
  (out/('failed_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(st,indent=2))
 cmd=[PY,str(F/'code/state_native_trial.py'),'--dataset',d,'--board',board,'--candidate',str(candidate),'--seed',str(seed),'--card',str(card),'--phase',phase]
 command='source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(cmd)
 environment=os.environ.copy();environment.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});environment['PYTHONDONTWRITEBYTECODE']='1'
 with (out/'execution.log').open('a') as log:
  child=subprocess.Popen(['bash','-lc',command],stdout=log,stderr=subprocess.STDOUT,env=environment)
  with (out/'resource_samples.jsonl').open('a') as samples:
   while child.poll() is None:
    snapshot=subprocess.run(['npu-smi','info'],capture_output=True,text=True)
    samples.write(json.dumps(dict(utc_unix=time.time(),child_pid=child.pid,npu_smi=snapshot.stdout))+'\n');samples.flush();time.sleep(30)
  rc=child.returncode
 if rc:raise RuntimeError(dict(dataset=d,board=board,phase=phase,seed=seed,candidate=candidate,exit=rc,status=status(out/'status.json')))
 if phase=='repeat':subprocess.run([SCORE,str(F/'code/score_expression.py'),str(out),d,'State'],check=True)
 return status(out/'status.json')
def hpo_worker(candidate,card):
 with (F/'protocol'/('npu_card_'+str(card)+'.lock')).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  results=[]
  for board in ['budget','best']:
   for d in ['D029','D036','D045']:
    try:results.append(run_trial(d,board,candidate,44089,card,'hpo'))
    except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e)))
  return results
state=dict(pid=os.getpid(),status='STATE_NATIVE_HPO_RUNNING',cards=[0,4,6],datasets=['D029','D036','D045'],seeds=[11017,22039,33071],test_selection=False)
def save():state['updated_unix']=time.time();(F/'State_Queue_Status.json').write_text(json.dumps(state,indent=2))
save()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 results=list(pool.map(lambda pair:hpo_worker(*pair),[(0,0),(1,4),(2,6)]))
state['hpo_results']=results;state['status']='STATE_VALIDATION_CONFIG_SELECTION';save()
selected={}
for board in ['budget','best']:
 for d in ['D029','D036','D045']:
  trials=[]
  for c in range(3):
   p=F/'runs'/board/(d+'_State')/('hpo_c'+str(c)+'_s44089')/'fit.json'
   if p.exists():
    fit=status(p);value=fit.get('best_validation_mse')
    if value is not None:trials.append((value,c))
  if len(trials)!=3:state.setdefault('review_required',[]).append(dict(board=board,dataset=d,reason='All3 configurations must finish before final selection'));continue
  choice=min(trials)[1];selected[(board,d)]=choice
  p=F/'configs'/('State_'+board+'_'+d+'_selected.json');record=dict(model='State',dataset=d,board=board,selected_candidate=choice,validation_results=trials,selection='minimum frozen validation RNA MSE',test_used=False,seeds=[11017,22039,33071]);p.write_text(json.dumps(record,indent=2))
state['status']='STATE_THREE_SEED_REFITS_RUNNING';save()
def repeat_worker(seed,card):
 with (F/'protocol'/('npu_card_'+str(card)+'.lock')).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);results=[]
  for (board,d),c in selected.items():
   try:results.append(run_trial(d,board,c,seed,card,'repeat'))
   except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e)))
  return results
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['repeat_results']=list(pool.map(lambda pair:repeat_worker(*pair),[(11017,0),(22039,4),(33071,6)]))
state['status']='STATE_ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state.get('review_required') or any(x.get('status')=='REVIEW_REQUIRED' for g in state['repeat_results'] for x in g) else 'STATE_BOTH_BOARDS_THREE_SEEDS_SCORED';save()
print(state['status'])
