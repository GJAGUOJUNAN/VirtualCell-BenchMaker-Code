"""Bounded new-root native jobs only. Failures wait for review; no result-based retries."""
import fcntl
import json
import os
import shlex
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
ENVS=Path('/home/gja/最终版_Benchmark_运行环境/envs')

def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def main():
    assert ROOT==Path('/data/gja/virtual_cell_native_completion_20261204')
    lock=(ROOT/'protocol/dispatcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    design=json.loads((ROOT/'protocol/design.json').read_text());jobs=[];running={};logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    for path in sorted((ROOT/'sources').glob('*_Panel_Inventory.json')):
        for panel in json.loads(path.read_text()):
            model=panel['model'];candidate=design['inherited_configurations'][model]['candidate'];work=ROOT/'work'/(model+'_cpu')
            assert (ROOT/'baselines'/panel['dataset']/'selection.json').exists()
            for seed in design['seeds']:
                name=panel['dataset']+'_'+model+'_'+str(seed);receipt=logs/(name+'.result.json')
                job=dict(name=name,model=model,dataset=panel['dataset'],seed=seed,candidate=candidate,status='PENDING',work=str(work))
                if receipt.exists():job.update(json.loads(receipt.read_text()))
                elif (logs/(name+'.launch.json')).exists():
                    # A stopped coordinator never blindly restarts an already launched native fit.
                    job.update(status='REVIEW_REQUIRED',reason='Existing launch without terminal receipt; inspect original process/checkpoint, no automatic retry')
                jobs.append(job)
    slots=[list(range(start,start+8)) for start in [64,72,80,88]]
    allowed=set(os.sched_getaffinity(0));assert all(set(s)<=allowed for s in slots)
    while True:
        for slot,(process,job,handle,began) in list(running.items()):
            code=process.poll()
            if code is None:continue
            handle.close();fits=list(Path(job['work']).glob('runs/budget/'+job['dataset']+'_'+job['model']+'/repeat_c'+str(job['candidate'])+'_s'+str(job['seed'])+'*/fit.json'))
            job.update(status='COMPLETE' if code==0 and len(fits)==1 else 'REVIEW_REQUIRED',exit_code=code,ended_utc=datetime.now(timezone.utc).isoformat(),launch_to_exit_wall_seconds=time.monotonic()-began,fit_file=str(fits[0]) if len(fits)==1 else None)
            save(logs/(job['name']+'.result.json'),job);del running[slot]
        for slot,cpus in enumerate(slots):
            if slot in running:continue
            job=next((j for j in jobs if j['status']=='PENDING'),None)
            if job is None:break
            envname='vc_celloracle' if job['model']=='CellOracle' else 'vc_state_ascend'
            args=['taskset','-c',','.join(map(str,cpus)),str(ENVS/envname/'bin/python'),str(Path(job['work'])/'code/native_external.py'),'--dataset',job['dataset'],'--candidate',str(job['candidate']),'--seed',str(job['seed']),'--board','budget','--phase','repeat']
            if job['model']=='MAP':args=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 && exec '+shlex.join(args)]
            env=dict(os.environ,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
            handle=(logs/(job['name']+'.log')).open('a');began=time.monotonic();process=subprocess.Popen(args,stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=job['work'])
            job.update(status='RUNNING',pid=process.pid,started_utc=datetime.now(timezone.utc).isoformat(),cpu_affinity=cpus,device='CPU',native_process_launched=True)
            save(logs/(job['name']+'.launch.json'),job);running[slot]=(process,job,handle,began)
            print(json.dumps(dict(status='LAUNCHED',**{k:job[k] for k in ['model','dataset','seed','pid','cpu_affinity']})),flush=True)
        counts={status:sum(j['status']==status for j in jobs) for status in ['PENDING','RUNNING','COMPLETE','REVIEW_REQUIRED']}
        save(ROOT/'sources/dispatch_status.json',dict(status='NATIVE_RUNNING' if running else 'NATIVE_FINISHED_REVIEW_RESULTS',counts=counts,jobs=jobs,updated_utc=datetime.now(timezone.utc).isoformat()))
        if not running and not counts['PENDING']:break
        time.sleep(2)

if __name__=='__main__':main()
