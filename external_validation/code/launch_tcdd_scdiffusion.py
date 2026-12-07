"""Start the new scDiffusion comparison once, leaving existing CPU models and Qwen untouched."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=str(ROOT/'code/run_tcdd_scdiffusion.py')


def main():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            args=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            if SCRIPT in args:raise SystemExit('Existing owned scDiffusion scheduler remains active')
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    if (ROOT/'tcdd_scdiffusion_run_status.json').exists():raise SystemExit('scDiffusion experiment already has state; inspect it')
    python='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python'
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    with (ROOT/'logs/tcdd_scdiffusion.log').open('a') as log:
        p=subprocess.Popen([python,'-u',SCRIPT],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=p.pid,started_unix=time.time(),script=SCRIPT,scope='External scDiffusion9 fits only; four unused Ascend devices, no Qwen changes')
    (ROOT/'sources/tcdd_scdiffusion_process.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))


if __name__=='__main__':main()
