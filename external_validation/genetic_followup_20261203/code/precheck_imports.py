"""Import-only precheck in the isolated NPU dependency path; zero model fitting."""
import argparse,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];ENV=Path('/home/gja/最终版_Benchmark_运行环境/envs')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',default=['GPerturb','State','Squidiff','scDFM']);args=ap.parse_args()
    deps=ROOT/'runtime/npu_deps';deps.mkdir(parents=True,exist_ok=True);target=deps/'torchdiffeq'
    if not target.exists():shutil.copytree(ENV/'vc_scdfm/lib/python3.11/site-packages/torchdiffeq',target)
    env=os.environ.copy();env.update(PYTHONPATH=str(deps)+os.pathsep+str(ROOT/'adapters'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
    results=[]
    for model in args.models:
        file=ROOT/'adapters'/(model+'_npu.py')
        code='import runpy;runpy.run_path('+repr(str(file))+',run_name="__import_precheck__");print("NATIVE_IMPORT_PASS")'
        result=subprocess.run([str(ENV/'vc_state_ascend/bin/python'),'-c',code],env=env,capture_output=True,text=True,timeout=90)
        row=dict(model=model,exit_code=result.returncode,stdout=result.stdout[-2000:],stderr=result.stderr[-3000:],optimizer_updates=0)
        results.append(row);print(json.dumps(row),flush=True)
    output='native_import_precheck_'+args.models[0]+'.json' if len(args.models)==1 else 'native_import_precheck.json'
    (ROOT/'sources'/output).write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
