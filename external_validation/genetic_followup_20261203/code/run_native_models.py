"""Bounded, durable native fits in new work roots; no historical queue import."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import fcntl,hashlib,json,os,shlex,subprocess,time,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ENV=Path('/home/gja/最终版_Benchmark_运行环境/envs')
CARDS=[0,4,6,7]
MODEL_ENV={'GEARS':'vc_gears','GPerturb':'vc_state_ascend','State':'vc_state_ascend','Squidiff':'vc_squidiff','scDFM':'vc_scdfm','PerturbNet':'vc_perturbnet','CellOracle':'vc_celloracle'}

def now():return datetime.now(timezone.utc).isoformat()
def atomic(path,content):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(content,indent=2));tmp.replace(path)
def main():
    assert ROOT==Path('/data/gja/virtual_cell_genetic_followup_20261203')
    lock=(ROOT/'protocol/native_dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((ROOT/'sources/atlas_baselines_ready.json').read_text())['status']=='FROZEN_ATLAS_BASELINES_READY'
    design=json.loads((ROOT/'protocol/inherited_design.json').read_text());panel=json.loads((ROOT/'sources/Panel_Inventory.json').read_text())[0]
    assert len(panel['test_mice'])==8 and len(panel['targets'])==8
    tasks=['GEARS','GPerturb','State','Squidiff','scDFM','PerturbNet']
    prior=json.loads((ROOT/'assets/Atlas2026/CellOracle_provenance.json').read_text())
    if set(prior['supported_TF_targets'])=={'Maf','Lhx3','Myod1'}:tasks.append('CellOracle')
    state=dict(status='RUNNING_NATIVE_EXTERNAL_VALIDATION',pid=os.getpid(),started_utc=now(),models=tasks,seeds=design['seeds'],
               fixed_budget_seconds=1800,allowed_cards=CARDS,finished=[],errors=[],original_queues_started=False)
    status=ROOT/'sources/native_dispatch_status.json';atomic(status,state)
    (ROOT/'logs').mkdir(exist_ok=True)
    def invoke(model,backend,seed,phase='repeat',card=None,parity=False):
        work=ROOT/'work'/(model+'_'+backend);script=work/'code/native_external.py'
        assert script.exists();candidate=design['inherited_configurations'][model]['candidate']
        executable=ENV/('vc_state_ascend' if backend=='npu' else MODEL_ENV[model])/'bin/python'
        args=[str(executable),str(script),'--dataset',panel['dataset'],'--board','budget','--phase',phase,'--candidate',str(candidate),'--seed',str(seed)]
        if card is not None:args+=['--card',str(card)]
        if parity:args+=['--parity-only']
        pattern=phase+'_c'+str(candidate)+'_s'+str(seed)
        outroot=work/'runs/budget'/(panel['dataset']+'_'+model)
        completed=list(outroot.glob(pattern+'*/fit.json'))
        if completed:
            assert len(completed)==1
            return dict(model=model,seed=seed,backend=backend,status='ALREADY_COMPLETE',fit=str(completed[0]))
        log=ROOT/'logs'/(model+'_'+backend+'_'+str(seed)+('_parity' if parity else '')+'.log')
        assert not log.exists(),'Do not silently retry a fit or backend probe'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',NUMEXPR_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        if backend=='npu':
            env['PYTHONPATH']=str(ROOT/'runtime/npu_deps')+os.pathsep+env.get('PYTHONPATH','')
            cmd=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 && exec '+shlex.join(args)]
        else:
            env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';cmd=args
        started=time.monotonic()
        with log.open('w') as stream:
            process=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=work,start_new_session=True)
            receipt=dict(model=model,backend=backend,seed=seed,phase=phase,parity_only=parity,card=card,pid=process.pid,started_utc=now(),command=args)
            atomic(log.with_suffix('.launch.json'),receipt);exit_code=process.wait()
        outputs=list(outroot.glob(pattern+('*/backend_parity.json' if parity else '*/fit.json')))
        result=dict(model=model,backend=backend,seed=seed,card=card,exit_code=exit_code,wall_seconds=time.monotonic()-started,log=str(log),outputs=list(map(str,outputs)))
        result['status']='PARITY_COMPLETE' if parity and exit_code==0 and len(outputs)==1 else 'COMPLETE' if not parity and exit_code==0 and len(outputs)==1 else 'REVIEW_REQUIRED'
        atomic(log.with_suffix('.result.json'),result);return result
    def worker(model):
        backend='cpu';card=None;card_lock=None;results=[]
        try:
            if model in ['GPerturb','State','Squidiff','scDFM']:
                while card_lock is None:
                    for candidate in CARDS:
                        handle=(ROOT/'protocol'/('external_npu_'+str(candidate)+'.lock')).open('a')
                        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:handle.close();continue
                        card_lock=handle;card=candidate;break
                    if card_lock is None:time.sleep(2)
                probe=invoke(model,'npu',44089,'hpo',card,True);results.append(probe)
                if probe['status']=='PARITY_COMPLETE':backend='npu'
                else:
                    # A probe takes no formal optimizer steps. Keep failure and use accepted CPU source.
                    card_lock.close();card_lock=None;card=None
            for seed in design['seeds']:
                result=invoke(model,backend,seed,card=card);results.append(result)
                if result['status']=='REVIEW_REQUIRED':break
            return dict(model=model,backend=backend,results=results)
        finally:
            if card_lock is not None:card_lock.close()
    # Only one pure-Python ODE package is copied into an isolated dependency directory.
    deps=ROOT/'runtime/npu_deps';deps.mkdir(parents=True,exist_ok=True)
    package=ENV/'vc_scdfm/lib/python3.11/site-packages/torchdiffeq';target=deps/'torchdiffeq'
    if not target.exists():shutil.copytree(package,target)
    package_hash={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob('*.py')}
    (ROOT/'sources/npu_isolated_dependency.json').write_text(json.dumps(dict(source=str(package),files_sha256=package_hash,model_environment_modified=False),indent=2))
    with ThreadPoolExecutor(max_workers=7) as pool:
        futures={pool.submit(worker,model):model for model in tasks}
        for future in as_completed(futures):
            try:result=future.result();state['finished'].append(result)
            except Exception:state['errors'].append(dict(model=futures[future],error=traceback.format_exc()))
            atomic(status,state)
    state.update(status='NATIVE_QUEUE_FINISHED_REVIEW_RESULTS',completed_utc=now());atomic(status,state);print(json.dumps(state),flush=True)

if __name__=='__main__':main()
