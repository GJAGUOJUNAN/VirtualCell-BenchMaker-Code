"""Launch the new human CRISP pipeline once, independently of the old frozen study."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    assert not (ROOT/'fergusson_crisp_pipeline_status.json').exists()
    assert json.loads((ROOT/'sources/CRISP_scGPT_npu_gate_v4.json').read_text())['status']=='PASS'
    script=str(ROOT/'code/run_fergusson_crisp_pipeline.py')
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            if script.encode() in (p/'cmdline').read_bytes().split(b'\0'):raise SystemExit('Existing new CRISP pipeline active')
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
    with (ROOT/'logs/fergusson_crisp_pipeline.log').open('a') as log:
        p=subprocess.Popen(['python3','-u',script],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=p.pid,script=script,started_unix=time.time(),scope='New full-panel CRISP preparation/fitting only; old CMonge study read-only')
    (ROOT/'sources/fergusson_crisp_process.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))


if __name__=='__main__':main()
