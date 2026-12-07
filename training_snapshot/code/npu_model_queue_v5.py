"""Shared resource queue; native adapter must pass its own real-operator parity gate."""
import argparse,concurrent.futures,fcntl,json,os,shlex,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];PY='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python';SCORE='/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python';CARDS=[7,0,4,6]
ap=argparse.ArgumentParser();ap.add_argument('model',choices=['CPA','GEARS','CellOT','scNODE','MIOFlow']);args=ap.parse_args();MODEL=args.model;SCRIPT={'CPA':'cpa_native_trial.py','GEARS':'gears_native_trial.py','CellOT':'cellot_native_trial.py','scNODE':'scnode_native_trial.py','MIOFlow':'mioflow_native_trial.py'}[MODEL]
if MODEL in ['GEARS','CellOT','scNODE','MIOFlow']:PY=str(F/'runtime/envs/npu_py310/bin/python')
DATASETS=[x['dataset'] for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']==MODEL and x['status']=='REAL_PREDICTION_SCORED'];PANEL={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())}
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
   if st.get('status') in ['NATIVE_TRAINING','NATIVE_BACKEND_PARITY'] and alive(st):active.append(st.get('card'))
  for card in CARDS:
   if card in active:continue
   fd=(F/'protocol'/('npu_card_'+str(card)+'.lock')).open('a')
   try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return card,fd
   except BlockingIOError:fd.close()
  time.sleep(10)
def run(d,board,c,seed,phase):
 out=F/'runs'/board/(d+'_'+MODEL)/(phase+'_c'+str(c)+'_s'+str(seed));out.mkdir(parents=True,exist_ok=True)
 while alive(read(out/'status.json')):time.sleep(10)
 if not (out/'fit.json').exists():
  old=read(out/'status.json')
  if old:(out/('prior_attempt_'+str(time.time_ns())+'.json')).write_text(json.dumps(old,indent=2))
  card,fd=acquire()
  try:
   cmd=[PY,str(F/'code'/SCRIPT),'--dataset',d,'--board',board,'--candidate',str(c),'--seed',str(seed),'--phase',phase,'--card',str(card)];env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1'
   with (out/'execution.log').open('a') as log:
    child=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(cmd)],stdout=log,stderr=subprocess.STDOUT,env=env)
    with (out/'resource_samples.jsonl').open('a') as samples:
     while child.poll() is None:
      smi=subprocess.run(['npu-smi','info'],capture_output=True,text=True);samples.write(json.dumps(dict(unix=time.time(),npu_smi=smi.stdout))+'\n');samples.flush();time.sleep(30)
    assert child.returncode==0,read(out/'status.json')
  finally:fd.close()
 if phase=='repeat' and not (out/'score_acceptance.json').exists():subprocess.run([SCORE,str(F/'code/score_temporal.py') if MODEL in ['scNODE','MIOFlow'] else str(F/'code/score_expression_v2.py'),str(out),d,MODEL],check=True)
 subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True);return read(out/'status.json')
state=dict(pid=os.getpid(),model=MODEL,status='NATIVE_HPO_RUNNING',datasets=DATASETS)
def save():state['updated_unix']=time.time();(F/(MODEL+'_Queue_Status.json')).write_text(json.dumps(state,indent=2))
def hpo(c):
 results=[]
 for board in ['budget','best']:
  for d in DATASETS:
   try:results.append(run(d,board,c,44089,'hpo'))
   except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e),dataset=d,board=board,candidate=c))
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
  no_validation=PANEL[d]['roles']['val']['rows']==0
  if len(complete)!=3 or (not no_validation and len(values)!=3):state.setdefault('review_required',[]).append((board,d));continue
  chosen=0 if no_validation else min(values)[1];selected[(board,d)]=chosen;(F/'configs'/(MODEL+'_'+board+'_'+d+'_selected.json')).write_text(json.dumps(dict(selected_candidate=chosen,validation_results=values,test_used=False,no_validation_precommitted_default=no_validation),indent=2))
state['status']='THREE_SEED_REFITS_RUNNING';save()
def repeats(seed):
 results=[]
 for (board,d),c in selected.items():
  try:results.append(run(d,board,c,seed,'repeat'))
  except Exception as e:results.append(dict(status='REVIEW_REQUIRED',error=repr(e),dataset=d,board=board,seed=seed))
 return results
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:state['repeat_results']=list(pool.map(repeats,[11017,22039,33071]))
state['status']='ATTEMPTS_FINISHED_REVIEW_REQUIRED' if state.get('review_required') or any(x.get('status')=='REVIEW_REQUIRED' for group in state['repeat_results'] for x in group) else 'BOTH_BOARDS_THREE_SEEDS_SCORED';save()
