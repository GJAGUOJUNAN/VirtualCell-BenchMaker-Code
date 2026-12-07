"""Shared scheduling only: nine fixed native mouse fits and the unchanged scorer."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
FROZEN=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
ENVS=Path('/home/gja/最终版_Benchmark_运行环境/envs')


def run(model, slug, frozen_name, adapter_function, change):
    path=ROOT/f'tcdd_{slug}_run_status.json'
    assert not path.exists(), 'Inspect existing experiment rather than reset state'
    assert (ROOT/f'protocol/TCDD2022_{model}_task.json').exists()
    design=json.loads((ROOT/'protocol/design.json').read_text());assert not design['external_hpo']
    ready=json.loads((ROOT/'sources/TCDD2022_panel_ready.json').read_text())
    work=ROOT/f'runs/TCDD2022_{model}_v1'
    for name in ('code','sources','protocol'):(work/name).mkdir(parents=True,exist_ok=True)
    source=FROZEN/'code'/frozen_name;original=source.read_text()
    adapted=adapter_function(original);compile(adapted,f'{slug}_external.py','exec')
    code=work/f'code/{slug}_external.py';code.write_text(adapted)
    lease=(ROOT/'runs/temporal_native_v1/code/resource_lease.py').read_text()
    assert 'GLOBAL_PROTOCOL' in lease and ".open('r')" in lease
    (work/'code/resource_lease.py').write_text(lease)
    (work/'sources/Panel_Inventory.json').write_text(json.dumps(ready['folds'],indent=2))
    (work/'protocol/effective_protocol.json').write_text(json.dumps(dict(training_budget_seconds=1800)))
    (work/'sources/adapter_provenance.json').write_text(json.dumps(dict(model=model,source=str(source),
        frozen_sha256=hashlib.sha256(original.encode()).hexdigest(),external_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        changes=change,source_study_development_exposure='TCDD original study was used in scVIDR development; no absence from all other pretraining sources is asserted',
        chemical_inputs=json.loads((ROOT/'assets/TCDD2022/receipt.json').read_text())),indent=2))
    candidate=design['inherited_configurations'][model]['candidate']
    status=dict(status='FORMAL_TRAINING',model=model,planned_fits=9,completed=[],seeds=[11017,22039,33071],
                folds=3,started_unix=time.time(),test_scores_opened=False)
    path.write_text(json.dumps(status,indent=2))
    python=ENVS/f'vc_{slug}'/'bin/python'
    def worker(fold,seed):
        dataset=f'EVC_TCDD2022_F{fold}'
        out=work/'runs/budget'/(dataset+'_'+model)/f'repeat_c{candidate}_s{seed}'
        out.mkdir(parents=True,exist_ok=True)
        cmd=[str(python),str(code),'--dataset',dataset,'--board','budget','--phase','repeat','--candidate',str(candidate),'--seed',str(seed)]
        env=os.environ.copy();env.update({name:'8' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
        started=time.time()
        with (out/'execution.log').open('a') as log:
            p=subprocess.Popen(cmd,cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (out/'process.json').write_text(json.dumps(dict(pid=p.pid,command=cmd,started_unix=started)))
            exit_=p.wait()
        return dict(fold=fold,seed=seed,exit_code=exit_,wall_seconds=time.time()-started,
                    status='PREDICTION_COMPLETE' if exit_==0 and (out/'fit.json').exists() and (out/'predictions.npz').exists() else 'FAILED_REVIEW_REQUIRED')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(worker,f,s) for s in status['seeds'] for f in range(3)]):
            result=future.result();status['completed'].append(result);path.write_text(json.dumps(status,indent=2));print(json.dumps(result),flush=True)
    status['status']='PREDICTIONS_COMPLETE' if all(r['status']=='PREDICTION_COMPLETE' for r in status['completed']) else 'REVIEW_REQUIRED'
    path.write_text(json.dumps(status,indent=2))
    if status['status']=='PREDICTIONS_COMPLETE':subprocess.run([str(python),str(ROOT/f'code/score_tcdd_{slug}.py')],cwd=ROOT,check=True)
