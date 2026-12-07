"""Native CPA on actual TCDD doses, fixed inherited configuration, available Ascend devices."""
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
WORK=ROOT/'runs/TCDD2022_CPA_v2'
PYTHON=Path('/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python')


def main():
    ready=json.loads((ROOT/'sources/TCDD2022_panel_ready.json').read_text())
    design=json.loads((ROOT/'protocol/design.json').read_text());assert design['external_hpo'] is False
    if (ROOT/'tcdd_cpa_v2_run_status.json').exists():raise RuntimeError('Existing CPA experiment: inspect rather than reset status')
    for name in ['code','sources','protocol']:(WORK/name).mkdir(parents=True,exist_ok=True)
    (WORK/'sources/Panel_Inventory.json').write_text(json.dumps(ready['folds'],indent=2))
    (WORK/'protocol/effective_protocol.json').write_text(json.dumps(dict(training_budget_seconds=1800)))
    original=(FROZEN/'code/cpa_native_trial.py').read_text()
    start="symbols=sorted({v for label in tr['label'] if label!='control' for v in str(label).lower().split('+')});pos={v:i for i,v in enumerate(symbols)}"
    assert original.count(start)==1
    adapted=original.replace(start,"symbols=['tcdd'];pos={'tcdd':0}")
    before="for s in str(label).lower().split('+'):ar[i,pos[s]]+=1"
    assert adapted.count(before)==1
    adapted=adapted.replace(before,"assert str(label).startswith('TCDD_');ar[i,0]=float(str(label).split('_',1)[1])")
    check="if label=='control' or any(s not in pos for s in str(label).lower().split('+')):continue"
    assert adapted.count(check)==1;adapted=adapted.replace(check,"if label=='control':continue")
    adapted=adapted.replace('actual stimulus/component encodings from training labels','Actual one-compound TCDD identity with measured mg/kg dose; unchanged native sigmoid doser')
    compile(adapted,'cpa_external.py','exec');code=WORK/'code/cpa_external.py';code.write_text(adapted)
    lease=(ROOT/'runs/temporal_native_v1/code/resource_lease.py').read_text()
    assert 'GLOBAL_PROTOCOL' in lease and ".open('r')" in lease
    lease=lease.replace("str(F/'protocol'/('cpu_block_'","str(GLOBAL_PROTOCOL/('cpu_block_'")
    compile(lease,'resource_lease.py','exec');(WORK/'code/resource_lease.py').write_text(lease)
    (WORK/'sources/adapter_provenance.json').write_text(json.dumps(dict(
        frozen_sha256=hashlib.sha256(original.encode()).hexdigest(),adapted_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        change='Input encoding only: one true compound and numeric measured doses. Native network, Gaussian loss, alternating updates, sigmoid doser, optimizer, validation and budget unchanged.',
        devices=[0,4,6,7],preserved_Qwen_devices=[1,2,3,5]),indent=2))
    candidate=design['inherited_configurations']['CPA']['candidate'];cards=queue.Queue()
    for card in [0,4,6,7]:cards.put(card)
    status=dict(status='FORMAL_TRAINING',model='CPA',planned_fits=9,completed=[],seeds=[11017,22039,33071],
                folds=3,test_scores_opened=False,started_unix=time.time(),devices=[0,4,6,7])
    path=ROOT/'tcdd_cpa_v2_run_status.json';path.write_text(json.dumps(status,indent=2))

    def worker(fold,seed):
        card=cards.get();lock=(ROOT/'protocol'/f'external_npu_{card}.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            dataset=f'EVC_TCDD2022_F{fold}';out=WORK/'runs/budget'/(dataset+'_CPA')/f'repeat_c{candidate}_s{seed}'
            out.mkdir(parents=True,exist_ok=True)
            command=[str(PYTHON),str(code),'--dataset',dataset,'--board','budget','--phase','repeat',
                     '--candidate',str(candidate),'--seed',str(seed),'--card',str(card)]
            env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
            command=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(command)]
            started=time.time()
            with (out/'execution.log').open('a') as log:
                p=subprocess.Popen(command,cwd=WORK,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                (out/'process.json').write_text(json.dumps(dict(pid=p.pid,command=command,started_unix=started)))
                exit_code=p.wait()
            return dict(fold=fold,seed=seed,card=card,exit_code=exit_code,wall_seconds=time.time()-started,
                        status='PREDICTION_COMPLETE' if exit_code==0 and (out/'fit.json').exists() and (out/'predictions.npz').exists() else 'FAILED_REVIEW_REQUIRED')
        finally:lock.close();cards.put(card)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for f in as_completed([executor.submit(worker,fold,seed) for seed in status['seeds'] for fold in range(3)]):
            result=f.result();status['completed'].append(result);path.write_text(json.dumps(status,indent=2));print(json.dumps(result),flush=True)
    status['status']='PREDICTIONS_COMPLETE' if all(x['status']=='PREDICTION_COMPLETE' for x in status['completed']) else 'REVIEW_REQUIRED'
    path.write_text(json.dumps(status,indent=2))
    if status['status']=='PREDICTIONS_COMPLETE':
        result=subprocess.run([str(PYTHON),str(ROOT/'code/score_tcdd_cpa.py')],cwd=ROOT)
        if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
