"""CPU-native full matrix CellOracle,3 configs,2 boards,3 independent repeat fits."""
import concurrent.futures,json,os,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];PY='/home/gja/最终版_Benchmark_运行环境/envs/vc_celloracle/bin/python';SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def run(d,board,c,seed,phase):
 out=F/'runs'/board/(d+'_CellOracle')/(phase+'_c'+str(c)+'_s'+str(seed));out.mkdir(parents=True,exist_ok=True)
 if not (out/'fit.json').exists():
  old=read(out/'status.json')
  if old:(out/('prior_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(old,indent=2))
  cmd=[PY,str(F/'code/celloracle_native_trial.py'),'--dataset',d,'--board',board,'--candidate',str(c),'--seed',str(seed),'--phase',phase];env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1'
  with (out/'execution.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=1800 if board=='budget' else 14400)
 if phase=='repeat' and not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code/score_expression.py'),str(out),d,'CellOracle'],check=True)
 subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True)
 return read(out/'status.json')
state=dict(pid=os.getpid(),status='CELLORACLE_NATIVE_CPU_HPO_RUNNING')
def save():state['updated_unix']=time.time();(F/'CellOracle_Queue_Status.json').write_text(json.dumps(state,indent=2))
def hpo(c):
 results=[]
 for board in ['budget','best']:
  for d in ['D055','D060']:
   try:results.append(run(d,board,c,44089,'hpo'))
   except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e),dataset=d,board=board,candidate=c))
 return results
save()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['hpo_results']=list(pool.map(hpo,range(3)))
selected={}
for board in ['budget','best']:
 for d in ['D055','D060']:
  values=[]
  for c in range(3):
   fit=read(F/'runs'/board/(d+'_CellOracle')/('hpo_c'+str(c)+'_s44089')/'fit.json')
   if fit.get('best_validation_mse') is not None:values.append((fit['best_validation_mse'],c))
  if len(values)!=3:state.setdefault('review_required',[]).append((board,d));continue
  selected[(board,d)]=min(values)[1];(F/'configs'/('CellOracle_'+board+'_'+d+'_selected.json')).write_text(json.dumps(dict(selected_candidate=min(values)[1],validation_results=values,test_used=False),indent=2))
state['status']='CELLORACLE_NATIVE_CPU_THREE_SEED_REFITS';save()
def repeats(seed):
 results=[]
 for (board,d),c in selected.items():
  try:results.append(run(d,board,c,seed,'repeat'))
  except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e),dataset=d,board=board,seed=seed))
 return results
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['repeat_results']=list(pool.map(repeats,[11017,22039,33071]))
state['status']='CELLORACLE_ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state.get('review_required') or any(x.get('status')=='REVIEW_REQUIRED' for group in state['repeat_results'] for x in group) else 'CELLORACLE_BOTH_BOARDS_THREE_SEEDS_SCORED';save()
