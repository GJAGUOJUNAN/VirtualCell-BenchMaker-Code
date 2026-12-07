"""Durable single-stage launcher, confined to new follow-up scripts."""
import argparse,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--script',required=True);parser.add_argument('--python',default='/home/gja/最终版_Benchmark_运行环境/envs/vc_scnode/bin/python');args=parser.parse_args()
    script=(ROOT/'code'/args.script).resolve();script.relative_to((ROOT/'code').resolve());assert script.exists()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:assert str(script) not in (p/'cmdline').read_bytes().decode().split('\0'),f'Existing owned stage{p.name}'
        except OSError:continue
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
    with (ROOT/'logs'/(script.stem+'.log')).open('a') as log:
        p=subprocess.Popen([args.python,'-u',str(script)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    row=dict(pid=p.pid,script=str(script),python=args.python,started_unix=time.time())
    (ROOT/'sources'/(script.stem+'_process.json')).write_text(json.dumps(row,indent=2));print(json.dumps(row))

if __name__=='__main__':main()
