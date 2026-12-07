"""Native CPU engines get the same candidate/seed opportunity and measured resource caps."""
import argparse,concurrent.futures,json,os,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python'
ap=argparse.ArgumentParser();ap.add_argument('model',choices=['CMonge']);a=ap.parse_args();MODEL=a.model;ENV,SCRIPT={'CMonge':('vc_cmonge','cmonge_native_trial.py')}[MODEL];PY='/home/gja/最终版_Benchmark_运行环境/envs/'+ENV+'/bin/python'
DATASETS=[x['dataset'] for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']==MODEL and x['status']=='REAL_PREDICTION_SCORED'];PANEL={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())}
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def run(d,board,c,seed,phase):
 out=F/'runs'/board/(d+'_'+MODEL)/(phase+'_c'+str(c)+'_s'+str(seed));out.mkdir(parents=True,exist_ok=True)
 if not (out/'fit.json').exists():
  old=read(out/'status.json')
  if old:(out/('prior_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(old,indent=2))
  env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1';env['NUMBA_CACHE_DIR']=str(F/'runtime/cache'/MODEL)
  cmd=[PY,str(F/'code'/SCRIPT),'--dataset',d,'--board',board,'--candidate',str(c),'--seed',str(seed),'--phase',phase]
  with (out/'execution.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=(1800 if board=='budget' else 14400)+600)
 if phase=='repeat' and not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code/score_expression.py'),str(out),d,MODEL],check=True)
 subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True);return read(out/'status.json')
state=dict(pid=os.getpid(),model=MODEL,status='NATIVE_CPU_HPO_RUNNING',datasets=DATASETS)
def save():state['updated_unix']=time.time();(F/(MODEL+'_Queue_Status.json')).write_text(json.dumps(state,indent=2))
def hpo(c):
 results=[]
 for board in ['budget','best']:
  for d in DATASETS:
   try:results.append(run(d,board,c,44089,'hpo'))
   except Exception as e:results.append(dict(status='REVIEW_REQUIRED',dataset=d,board=board,candidate=c,error=repr(e)))
 return results
save()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['hpo_results']=list(pool.map(hpo,range(3)))
selected={}
for board in ['budget','best']:
 for d in DATASETS:
  values=[];complete=[]
  for c in range(3):
   fit=read(F/'runs'/board/(d+'_'+MODEL)/('hpo_c'+str(c)+'_s44089')/'fit.json')
   if fit:complete.append(c)
   if fit.get('best_validation_mse') is not None:values.append((fit['best_validation_mse'],c))
  no_val=PANEL[d]['roles']['val']['rows']==0
  if len(complete)!=3 or (not no_val and len(values)!=3):state.setdefault('review_required',[]).append((board,d));continue
  choice=0 if no_val else min(values)[1];selected[(board,d)]=choice;(F/'configs'/(MODEL+'_'+board+'_'+d+'_selected.json')).write_text(json.dumps(dict(selected_candidate=choice,validation_results=values,test_used=False,no_validation_default=no_val),indent=2))
state['status']='NATIVE_CPU_THREE_SEED_REFITS_RUNNING';save()
def repeats(seed):
 results=[]
 for (board,d),c in selected.items():
  try:results.append(run(d,board,c,seed,'repeat'))
  except Exception as e:results.append(dict(status='REVIEW_REQUIRED',dataset=d,board=board,seed=seed,error=repr(e)))
 return results
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['repeat_results']=list(pool.map(repeats,[11017,22039,33071]))
state['status']='ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state.get('review_required') or any(x.get('status')=='REVIEW_REQUIRED' for g in state['repeat_results'] for x in g) else 'BOTH_BOARDS_THREE_SEEDS_SCORED';save()
