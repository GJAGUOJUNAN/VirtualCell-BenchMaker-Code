"""Bounded full-panel preparation followed by the single prespecified CRISP experiment."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'runs/Fergusson2025_CRISP_v1'
PYTHON='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python'


def main():
    path=ROOT/'fergusson_crisp_pipeline_status.json';assert not path.exists()
    gate=json.loads((ROOT/'sources/CRISP_scGPT_npu_gate_v4.json').read_text());assert gate['status']=='PASS'
    state=dict(status='PREPARING_FULL_PANELS',started_unix=time.time(),completed_features=[],test_expression_loaded=False)
    path.write_text(json.dumps(state,indent=2));env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
    subprocess.run([PYTHON,str(ROOT/'code/prepare_fergusson_crisp_panels.py')],cwd=ROOT,env=env,check=True)
    state['status']='FULL_NATIVE_SCGPT_ENCODING';path.write_text(json.dumps(state,indent=2))
    def prepare(fold,card):
        lock=(ROOT/'protocol'/f'external_npu_{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            command=[PYTHON,str(ROOT/'code/prepare_crisp_human_features.py'),'--fold',str(fold),'--card',str(card)]
            command=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join(command)]
            started=time.time()
            with (ROOT/f'logs/crisp_full_features_fold{fold}.log').open('a') as log:
                p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                process=dict(pid=p.pid,command=command,started_unix=started,scope='Owned feature process group only; no model optimization yet')
                (ROOT/f'sources/crisp_features_fold{fold}_process.json').write_text(json.dumps(process,indent=2))
                try:exit_=p.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    # Only the dedicated session created above, never old model jobs.
                    assert os.getpgid(p.pid)==p.pid
                    os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=30)
                    return dict(fold=fold,card=card,status='PREPARATION_BUDGET_EXCEEDED',elapsed_seconds=time.time()-started,termination='SIGTERM owned feature group only')
            receipt=WORK/f'runtime/cache/CRISP_scGPT/EVB_Fergusson2025_F{fold}/receipt.json'
            return dict(fold=fold,card=card,status='FEATURES_COMPLETE' if exit_==0 and receipt.exists() else 'FEATURES_FAILED_REVIEW_REQUIRED',exit_code=exit_,wall_seconds=time.time()-started)
        finally:lock.close()
    with ThreadPoolExecutor(max_workers=3) as executor:
        for future in as_completed([executor.submit(prepare,f,c) for f,c in [(0,0),(1,4),(2,6)]]):
            result=future.result();state['completed_features'].append(result);path.write_text(json.dumps(state,indent=2));print(json.dumps(result),flush=True)
    if not all(r['status']=='FEATURES_COMPLETE' for r in state['completed_features']):
        state.update(status='STOPPED_PREPARATION_REVIEW_REQUIRED',model_fits_started=False);path.write_text(json.dumps(state,indent=2));return
    state['status']='NATIVE_CRISP_FITTING';path.write_text(json.dumps(state,indent=2))
    run=subprocess.run(['/home/gja/最终版_Benchmark_运行环境/envs/vc_crisp/bin/python',str(ROOT/'code/run_fergusson_crisp.py')],cwd=ROOT,env=env)
    state.update(status='COMPLETE' if run.returncode==0 else 'STOPPED_NATIVE_REVIEW_REQUIRED',completed_unix=time.time());path.write_text(json.dumps(state,indent=2))


if __name__=='__main__':main()
