"""Start only a named new native chemical-model scheduler, once."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['cmonge','chemcpa','prnet','dspin'],required=True);args=parser.parse_args()
    script=str(ROOT/f'code/run_tcdd_{args.model}.py')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            argv=[s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
            if script in argv:raise SystemExit('Existing owned scheduler remains active')
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    assert not (ROOT/f'tcdd_{args.model}_run_status.json').exists()
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    with (ROOT/f'logs/tcdd_{args.model}.log').open('a') as log:
        p=subprocess.Popen(['python3','-u',script],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=p.pid,script=script,started_unix=time.time(),scope='New external-only9 fits; native CPU/global8-core leases; no frozen queue or Qwen changes')
    (ROOT/f'sources/tcdd_{args.model}_process.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))


if __name__=='__main__':main()
