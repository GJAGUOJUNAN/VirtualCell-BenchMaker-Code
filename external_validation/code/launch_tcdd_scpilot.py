"""Start the new scPILOT comparison once, leaving existing CPU models and Qwen untouched."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=str(ROOT/'code/run_tcdd_scpilot.py')


def main():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            args=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            if SCRIPT in args:raise SystemExit('Existing owned scPILOT scheduler remains active')
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    if (ROOT/'tcdd_scpilot_run_status.json').exists():raise SystemExit('scPILOT experiment already has state; inspect it')
    python='/home/gja/最终版_Benchmark_运行环境/envs/vc_scpilot/bin/python'
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    with (ROOT/'logs/tcdd_scpilot.log').open('a') as log:
        p=subprocess.Popen([python,'-u',SCRIPT],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=p.pid,started_unix=time.time(),script=SCRIPT,scope='External scPILOT9 fits only; four CPU workers with global8-core leases, no Qwen changes')
    (ROOT/'sources/tcdd_scpilot_process.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))


if __name__=='__main__':main()
