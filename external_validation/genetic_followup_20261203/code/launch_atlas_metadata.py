"""Start one isolated metadata-only process, using existing PyArrow without environment edits."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=str(ROOT/'code/inspect_atlas_coverage.py')
PYTHON='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python'

def main():
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:assert SCRIPT not in (p/'cmdline').read_bytes().decode().split('\0'),f'Existing metadata process{p.name}'
        except OSError:continue
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'logs/atlas_metadata.log').open('a') as log:
        p=subprocess.Popen([PYTHON,'-u',SCRIPT],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    row=dict(pid=p.pid,script=SCRIPT,started_unix=time.time(),scope='Metadata-only no RNA data or model fitting')
    (ROOT/'sources/atlas_metadata_process.json').write_text(json.dumps(row,indent=2));print(json.dumps(row))

if __name__=='__main__':main()
