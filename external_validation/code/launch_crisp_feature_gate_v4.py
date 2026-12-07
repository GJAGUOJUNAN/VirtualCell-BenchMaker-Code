"""Durably launch the new exact-mapping feature gate; no fitting or queue resumption."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'code/probe_crisp_scgpt_npu_v4.py'


def main():
    assert not (ROOT/'sources/CRISP_scGPT_npu_gate_v4.json').exists()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            argv=(proc/'cmdline').read_bytes().split(b'\0')
            if str(SCRIPT).encode() in argv:raise SystemExit('Existing exact-mapping feature gate is active')
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    python='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python'
    command=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+shlex.join([python,'-u',str(SCRIPT)])]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
    with (ROOT/'logs/crisp_feature_gate_v4.log').open('a') as log:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=p.pid,command=command,started_unix=time.time(),scope='32 existing training cells, native CPU/Ascend feature gate only; no CRISP model fitting')
    (ROOT/'sources/crisp_feature_gate_process.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))


if __name__=='__main__':main()
