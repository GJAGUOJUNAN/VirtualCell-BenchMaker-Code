"""Read environment/prior compatibility without fitting any model."""
import importlib.util,json,pickle,subprocess
from pathlib import Path

def main():
    environments=Path('/home/gja/最终版_Benchmark_运行环境/envs')
    for name in ['vc_scnode','vc_state_ascend','vc_gears','vc_gperturb','vc_perturbnet','vc_squidiff','vc_scdfm','vc_celloracle']:
        path=environments/name/'bin/python'
        if not path.exists():continue
        code="import importlib.util,json,sys;print(json.dumps(dict(version=sys.version.split()[0],available={x:bool(importlib.util.find_spec(x)) for x in ['numpy','scipy','anndata','pyarrow','fsspec']})))"
        result=subprocess.run([str(path),'-c',code],capture_output=True,text=True,timeout=30)
        print(json.dumps(dict(environment=name,exit_code=result.returncode,output=result.stdout.strip())),flush=True)
    prior=Path('/home/gja/最终版_Benchmark_运行环境/data/auxiliary/GEARS/gene2go_all.pkl')
    if prior.exists():
        with prior.open('rb') as f:data=pickle.load(f)
        targets=['Trem2','Rraga','Flcn','Fasn','Olig2','Gfap','Clu','Dpp6','Tbk1','C9orf72','Cfap410','Stk39','Lrrk2','Ndufaf2','Sh3gl2','Srf','Rbfox3']
        print(json.dumps(dict(existing_gears_prior_keys=len(data),exact_mouse_targets=[g for g in targets if data.get(g)],
                              case_conversion_used=False)),flush=True)

if __name__=='__main__':main()
