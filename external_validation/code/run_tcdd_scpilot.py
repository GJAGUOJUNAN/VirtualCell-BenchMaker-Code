"""Apply each observed condition through the native scPILOT EGD/latent-OT path."""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('external_scvidr_dispatch',ROOT/'code/run_tcdd_scvidr.py')
dispatch=importlib.util.module_from_spec(spec);spec.loader.exec_module(dispatch)
dispatch.WORK=ROOT/'runs/TCDD2022_scPILOT_v1'
dispatch.PYTHON=Path('/home/gja/最终版_Benchmark_运行环境/envs/vc_scpilot/bin/python')


def adapt(_):
    source=(dispatch.FROZEN/'code/scpilot_native_cpu_trial_v3.py').read_text()
    old="assert len(treatments)==1 and set(map(str,panel['roles']['test']['labels']))==set(treatments)"
    assert source.count(old)==1
    source=source.replace(old,"assert len(treatments)==5 and set(map(str,panel['roles']['test']['labels']))==set(treatments)")
    old="'context':d['group'].astype(str)"
    assert source.count(old)==1
    source=source.replace(old,"'context':np.repeat('hepatocyte',len(d['x']))")
    old="  def prediction(source):\n   query=anndata(source);model.module.eval();p,_=model.predict_new(cell_label_key='context',cond_key='condition',ctrl_key='control',stim_key=treatments[0],adata_to_predict=query,sub_key=None,cov_key=None,use_adaptive_weighting=True,use_leiden=False,use_latent_ot=True);assert set(p.obs_names)==set(query.obs_names);return np.asarray(p[query.obs_names].X)"
    new="""  def prediction(source):
   query=anndata(source);model.module.eval();result=[]
   for treatment in treatments:
    p,_=model.predict_new(cell_label_key='context',cond_key='condition',ctrl_key='control',stim_key=treatment,adata_to_predict=query.copy(),sub_key=None,cov_key=None,use_adaptive_weighting=True,use_leiden=False,use_latent_ot=True);assert set(p.obs_names)==set(query.obs_names);result.append(np.asarray(p[query.obs_names].X))
   return np.asarray(result)"""
    assert source.count(old)==1;source=source.replace(old,new)
    old="   truth=val['x'][val['label']==treatments[0]]\n   if not len(truth):return None\n"
    assert source.count(old)==1;source=source.replace(old,'')
    old="return float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2))"
    new="return float(np.mean([np.mean((p[i].astype(np.float64).mean(0)-val['x'][val['label']==s].astype(np.float64).mean(0))**2) for i,s in enumerate(treatments)]))"
    assert source.count(old)==1;source=source.replace(old,new)
    assert source.count('pred=p[None]')==1;source=source.replace('pred=p[None]','pred=p')
    compile(source,'scpilot_external.py','exec')
    return source


def main():
    # Reuse scheduler machinery only. Override exact model/path tokens in its
    # source so global status, provenance and output naming are model-specific.
    original=(ROOT/'code/run_tcdd_scvidr.py').read_text()
    start=original.index('def main():')
    body=original[start:original.index("\n\nif __name__",start)]
    body=body.replace('scvidr','scpilot').replace('scVIDR','scPILOT')
    body=body.replace('The source TCDD study was used in scPILOT development; this is not a developer-blind replication',
                      'The source TCDD study was used in scVIDR development; absence from every model development source is not established')
    body=body.replace('Enable official continuous-dose prediction AST and five observed dose endpoints; unchanged native VAE, optimizer, validation interval/stopping and training cap',
                      'Enable five observed native condition-specific predict_new calls; actual hepatocyte lineage context, not mouse ID as cell type. Full native EGD800/100, two optimizers, adaptive weighting and latent OT retained.')
    scope=dict(dispatch.__dict__,adapt=adapt)
    exec(compile(body,'model_specific_scpilot_dispatch','exec'),scope)
    scope['main']()


if __name__=='__main__':main()
