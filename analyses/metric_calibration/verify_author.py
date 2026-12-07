"""Meaningful numerical parity checks against pinned author/Scanpy functions."""
from pathlib import Path
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,json,ast,types,importlib.util,contextlib,io
import scanpy as sc,anndata as ad
from calibration_core import ROOT,de,weights,AUTHOR_WMSE,AUTHOR_DRF,drf,partition

def main():
 rng=np.random.default_rng(7001);a=rng.normal(1,1,(31,256));ref=rng.normal(0,1.5,(27,256));a[:,0]=ref[:,0]=0
 ours_score,ours_p=de(a,ref)
 data=ad.AnnData(np.concatenate([a,ref]));data.obs['condition']=pd.Categorical(['target']*len(a)+['control']*len(ref));data.var_names=[f'g{i}' for i in range(256)]
 sc.tl.rank_genes_groups(data,'condition',groups=['target'],reference='control',method='t-test_overestim_var',n_genes=256)
 res=sc.get.rank_genes_groups_df(data,group='target').set_index('names').reindex(data.var_names)
 score_error=float(np.max(np.abs(res['scores']-ours_score)));p_error=float(np.max(np.abs(res['pvals_adj']-ours_p)))
 assert score_error<1e-5 and p_error<1e-10,(score_error,p_error)
 # Invoke the author's actual class method on a minimal compatible state.
 author=ROOT/'author_source/Miller';tree=ast.parse((author/'cellsimbench/core/data_manager.py').read_text())
 fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_precompute_deg_weights')
 ns={'np':np,'pd':pd,'tqdm':lambda x,**kwargs:x};exec(compile(ast.Module(body=[fn],type_ignores=[]),'author_weights','exec'),ns)
 state=types.SimpleNamespace(deg_scores_dict={'target':ours_score},deg_names_dict={'target':list(data.var_names)},pert_normalized_abs_scores_vsrest={},adata=data)
 ns['_precompute_deg_weights'](state);author_w=state.pert_normalized_abs_scores_vsrest['target'];our_w=weights(ours_score)
 assert np.array_equal(author_w,our_w)
 p=rng.normal(size=256);q=rng.normal(size=256);assert abs(AUTHOR_WMSE(p,q,our_w)-np.average((p-q)**2,weights=our_w))<1e-14
 for j in range(6):
  for neg,pos in ([(.2,.8),(-.5,.1),(.9,-.8)] if j in [2,3,5] else [(1,.5),(1,4),(1e-9,0)]):
   actual=drf(neg,pos,j);assert actual['drf_author']==float(AUTHOR_DRF(neg,pos,{'higher_better':j in [2,3,5],'perfect':1 if j in [2,3,5] else 0}))
 # Invoke the original interpolation function with its genuine AnnData interface.
 fixture=ad.AnnData(np.zeros((2,256)));fixture.var_names=data.var_names;fixture.obs['condition']=['target','control'];fixture.obs['split_fold_0']=['test','train']
 target='fixture_target';td=rng.normal(2,1,256);mean=rng.normal(1,1,256);padj=ours_p
 fixture.uns['technical_duplicate_second_half_baseline']=pd.DataFrame([td],index=[target],columns=data.var_names)
 fixture.uns['pvals_adj_df_dict']={target:padj};fixture.uns['names_df_dict']={target:np.asarray(data.var_names)}
 fixture.uns['split_fold_0_mean_baseline']=pd.DataFrame([mean],index=['fixture'],columns=data.var_names)
 dest=ROOT/'receipts/fixture';dest.mkdir(parents=True,exist_ok=True);path=dest/'test.h5ad';fixture.write_h5ad(path)
 spec=importlib.util.spec_from_file_location('original_interpolation',author/'data/add_interpolated_baseline.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 with contextlib.redirect_stdout(io.StringIO()):module.add_interpolated_baseline_to_adata(path,force=True)
 result=ad.read_h5ad(path).uns['interpolated_duplicate_baseline'].loc[target].to_numpy();alpha=1-padj;expected=alpha*td+(1-alpha)*mean
 assert np.array_equal(result,expected)
 # All original cells belong to exactly one part; source-group balancing adds no cells.
 groups=np.array(['a']*11+['b']*9+['c']*3)
 for k in [2,3]:
  parts=partition(np.arange(23),groups,k,rng);flat=np.concatenate(parts);assert len(set(flat))==23 and sorted(flat)==list(range(23));assert max(map(len,parts))-min(map(len,parts))<=1
 receipt={'author_commit':'15361aec8392fb45a75c8c9da88ca5e6510fca97','scanpy_score_max_abs_error':score_error,'scanpy_adjusted_p_max_abs_error':p_error,'actual_author_interpolation_called':True,'interpolation_bitwise_equal':True,'actual_author_weight_method_called':True,'wmse_equal':True,'actual_author_drf_helper_reused':True,'cell_partitions_disjoint_and_complete':True}
 (ROOT/'receipts/author_parity.json').write_text(json.dumps(receipt,indent=2));print('AUTHOR_PARITY_PASSED',json.dumps(receipt),flush=True)

if __name__=='__main__':main()
