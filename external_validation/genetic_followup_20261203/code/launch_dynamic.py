"""One authorized scheduler handoff, retaining the live native processes."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'code/run_native_dynamic.py';assert source.exists()
    prior=json.loads((ROOT/'sources/run_native_models_process.json').read_text());pid=prior['pid']
    assert str(ROOT/'code/run_native_models.py') in Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:assert str(source) not in (path/'cmdline').read_bytes().decode().split('\0'),'Dynamic dispatcher already running'
        except OSError:continue
    log=ROOT/'logs/run_native_dynamic.log';assert not log.exists()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
    python='/home/gja/最终版_Benchmark_运行环境/envs/vc_scnode/bin/python'
    with log.open('w') as stream:p=subprocess.Popen([python,'-u',str(source),'--handoff-pid',str(pid)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    receipt=dict(pid=p.pid,script=str(source),handoff_from=pid,started_unix=time.time());(ROOT/'sources/native_dynamic_process.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
