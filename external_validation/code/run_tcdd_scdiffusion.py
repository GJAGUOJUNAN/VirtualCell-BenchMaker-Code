"""Unchanged native three-stage scDiffusion on actual observed TCDD conditions."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
FROZEN=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
WORK=ROOT/'runs/TCDD2022_scDiffusion_v1'
PYTHON=Path('/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python')


def main():
    path=ROOT/'tcdd_scdiffusion_run_status.json';assert not path.exists()
    design=json.loads((ROOT/'protocol/design.json').read_text());assert not design['external_hpo']
    for name in ('code','sources','protocol'):(WORK/name).mkdir(parents=True,exist_ok=True)
    source=FROZEN/'code/scdiffusion_native_trial_v2.py';code=WORK/'code/scdiffusion_external.py'
    code.write_bytes(source.read_bytes())
    lease=(ROOT/'runs/temporal_native_v1/code/resource_lease.py').read_text()
    assert 'GLOBAL_PROTOCOL' in lease and ".open('r')" in lease
    (WORK/'code/resource_lease.py').write_text(lease)
    ready=json.loads((ROOT/'sources/TCDD2022_panel_ready.json').read_text())
    (WORK/'sources/Panel_Inventory.json').write_text(json.dumps(ready['folds'],indent=2))
    (WORK/'protocol/effective_protocol.json').write_text(json.dumps(dict(training_budget_seconds=1800)))
    (WORK/'sources/adapter_provenance.json').write_text(json.dumps(dict(
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        external_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),source_changed=False,
        task='Generate RNA distributions for actual observed drug-dose condition labels in held-out mice; no unseen-gene causal intervention claim',
        query='Native conditional generator receives test control cell count, not test stimulated RNA. The same control RNA is permitted to all methods, but this native path does not use its values.',
        devices=[0,4,6,7],preserved_Qwen_devices=[1,2,3,5]),indent=2))
    status=dict(status='FORMAL_TRAINING',model='scDiffusion',planned_fits=9,completed=[],seeds=[11017,22039,33071],
                folds=3,started_unix=time.time(),test_scores_opened=False,devices=[0,4,6,7])
    path.write_text(json.dumps(status,indent=2));cards=queue.Queue()
    for card in status['devices']:cards.put(card)
    candidate=design['inherited_configurations']['scDiffusion']['candidate']
    def worker(fold,seed):
        card=cards.get();lock=(ROOT/'protocol'/f'external_npu_{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            dataset=f'EVC_TCDD2022_F{fold}';out=WORK/'runs/budget'/(dataset+'_scDiffusion')/f'repeat_c{candidate}_s{seed}'
            out.mkdir(parents=True,exist_ok=True)
            cmd=[str(PYTHON),str(code),'--dataset',dataset,'--board','budget','--phase','repeat','--candidate',str(candidate),'--seed',str(seed),'--card',str(card)]
            cmd=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(cmd)]
            env=os.environ.copy();env.update({name:'8' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
            started=time.time()
            with (out/'execution.log').open('a') as log:
                p=subprocess.Popen(cmd,cwd=WORK,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                (out/'process.json').write_text(json.dumps(dict(pid=p.pid,command=cmd,started_unix=started)))
                exit_=p.wait()
            return dict(fold=fold,seed=seed,card=card,exit_code=exit_,wall_seconds=time.time()-started,
                        status='PREDICTION_COMPLETE' if exit_==0 and (out/'fit.json').exists() and (out/'predictions.npz').exists() else 'FAILED_REVIEW_REQUIRED')
        finally:lock.close();cards.put(card)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for future in as_completed([executor.submit(worker,f,s) for s in status['seeds'] for f in range(3)]):
            result=future.result();status['completed'].append(result);path.write_text(json.dumps(status,indent=2));print(json.dumps(result),flush=True)
    status['status']='PREDICTIONS_COMPLETE' if all(r['status']=='PREDICTION_COMPLETE' for r in status['completed']) else 'REVIEW_REQUIRED'
    path.write_text(json.dumps(status,indent=2))
    if status['status']=='PREDICTIONS_COMPLETE':subprocess.run([str(PYTHON),str(ROOT/'code/score_tcdd_scdiffusion.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
