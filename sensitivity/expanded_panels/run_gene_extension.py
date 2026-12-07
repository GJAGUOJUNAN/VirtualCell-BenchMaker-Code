"""Finite four-card queue for the separately authorized gene-panel extension."""
from pathlib import Path
import json,os,shlex,subprocess,time
ROOT=Path('sensitivity/expanded_panels')
PY={'GEARS':'benchmark_inputs/runtime/envs/npu_py310/bin/python','GPerturb':'external_environments/envs/vc_state_ascend/bin/python'}
jobs=json.loads((ROOT/'jobs.json').read_text());assert len(jobs)==36
cards=[0,4,6,7];running={};done=[];failed=[];pending=list(jobs)
logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
def status():
 data={'pid':os.getpid(),'status':'RUNNING' if pending or running else 'FINISHED','pending':len(pending),'running':[dict(job=v['job'],pid=v['process'].pid,card=k,elapsed_seconds=time.time()-v['start']) for k,v in running.items()],'completed':done,'failed':failed,'time_unix':time.time()}
 target=ROOT/'queue_status.json';temp=target.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(target)
while pending or running:
 for card,item in list(running.items()):
  code=item['process'].poll()
  if code is None:continue
  item['log'].close();result=dict(item['job'],exit_code=code,elapsed_seconds=time.time()-item['start'],card=card)
  (done if code==0 else failed).append(result);del running[card]
 for card in cards:
  if card in running or not pending:continue
  job=pending.pop(0);name=f"{job['dataset']}_{job['genes']}_{job['model']}_{job['seed']}";log=(logdir/(name+'.log')).open('w')
  env=os.environ.copy();env['VCB_EXTENSION_ROOT']=job['root'];env['OMP_NUM_THREADS']='8';env['OPENBLAS_NUM_THREADS']='8';env['MKL_NUM_THREADS']='8'
  command=[PY[job['model']],'-u',job['script'],'--dataset',job['dataset'],'--board','budget','--phase','repeat','--candidate',str(job['candidate']),'--seed',str(job['seed']),'--card',str(card)]
  process=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(command)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  running[card]={'job':job,'process':process,'log':log,'start':time.time()}
 status();time.sleep(5)
status();print('QUEUE_FINISHED',len(done),len(failed),flush=True)
