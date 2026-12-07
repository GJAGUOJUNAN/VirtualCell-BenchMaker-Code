"""Native CPU CellOracle; validation-selected ridge, frozen WT input and prior."""
import argparse,hashlib,json,os,resource,time,traceback
from pathlib import Path
import anndata as ad,numpy as np,pandas as pd
from sklearn.decomposition import PCA
import celloracle
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1')
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SOURCE_SHA=sha(Path(__file__))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--candidate',type=int,default=0);ap.add_argument('--seed',type=int,default=44089);ap.add_argument('--board',choices=['best','budget'],default='budget');ap.add_argument('--phase',choices=['hpo','repeat'],default='hpo');a=ap.parse_args()
 out=F/'runs'/a.board/(a.dataset+'_CellOracle')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_lease_v2');out.mkdir(parents=True,exist_ok=True)
 if (out/'fit.json').exists():raise SystemExit('Completed trial immutable')
 lease,lease_lock=acquire_cpu_block(8)
 st=dict(cpu_resource_lease=lease,trial_version='lease_v2',model='CellOracle',dataset=a.dataset,candidate=a.candidate,seed=a.seed,board=a.board,pid=os.getpid(),status='NATIVE_TRAINING',backend='CPU',cpu_threads=8)
 def save(**kw):st.update(kw);(out/'status.json').write_text(json.dumps(st,indent=2))
 save();beg=time.monotonic();cpu_beg=time.process_time()
 try:
  np.random.seed(a.seed);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);frozen_tr=read(panel['roles']['train']['path']);frozen_q=read(panel['roles']['query']['path']);val=read(panel['roles']['val']['path'])
  tr=frozen_tr;q=frozen_q;prior=Path(panel['CellOracle_prior']);targets=['Maf','Lhx3','Myod1'];assert set(targets)<=set(panel['targets'])
  ids=np.flatnonzero(tr['label']=='control');x=tr['x'][ids];genes=tr['genes'];assert set(tr['cell_id'][ids]).issubset(frozen_tr['cell_id']) and len(x)>=20 and np.array_equal(q['cell_id'],frozen_q['cell_id'])
  tf=json.loads(prior.read_text());assert all(any(t in regs for regs in tf.values()) for t in targets)
  projection=np.asarray([{str(g):i for i,g in enumerate(genes)}[str(g)] for g in frozen_tr['genes']]);alpha=[10.,1.,100.][a.candidate]
  def ann(values,ids):return ad.AnnData(values.copy(),obs=pd.DataFrame({'context':pd.Categorical(['WT']*len(values))},index=ids),var=pd.DataFrame(index=genes))
  data=ann(x,tr['cell_id'][ids]);pca=PCA(n_components=10,random_state=a.seed);data.obsm['X_frozen_pca']=pca.fit_transform(x)[:,:2];native=celloracle.Oracle();native.import_anndata_as_normalized_count(data,cluster_column_name='context',embedding_name='X_frozen_pca',test_mode=True);native.high_var_genes=genes[x.var(0)>0];native.import_TF_data(TFdict=tf);native.perform_PCA(n_components=10);native.knn_imputation(k=5,n_pca_dims=10,balanced=False,n_jobs=8);native.fit_GRN_for_simulation(GRN_unit='whole',alpha=alpha,verbose_level=0)
  coefficient=native.coef_matrix.copy();assert np.isfinite(coefficient.to_numpy()).all();coefficient.to_csv(out/'native_coefficient_matrix.csv');training_seconds=time.monotonic()-beg
  def predict(values,cell_ids,target):
   query=ann(values,cell_ids);query.layers['imputed_count']=values.copy();query.layers['normalized_count']=values.copy();query.obsm['X_frozen_pca']=pca.transform(values)[:,:2];native.adata=query;native.simulate_shift(perturb_condition={target:0},GRN_unit='whole',n_propagation=3);prediction=np.asarray(native.adata.layers['simulated_count'],dtype=np.float32)[:,projection];assert np.isfinite(prediction).all() and np.array_equal(native.coef_matrix.to_numpy(),coefficient.to_numpy());return prediction
  validation_start=time.monotonic();vm=None
  errors=[]
  for animal in sorted(set(map(str,val['mouse']))):
   mask=(val['mouse']==animal)&(val['label']=='control');assert mask.sum()==32
   for target in targets:
    truth=(val['mouse']==animal)&(val['label']==target);assert truth.sum()==32
    pred=predict(val['x'][mask],val['cell_id'][mask],target)
    errors.append(float(np.mean((pred.astype(np.float64).mean(0)-val['x'][truth].astype(np.float64).mean(0))**2)))
  vm=float(np.mean(errors))
  record=dict(st,configuration=dict(alpha=alpha,pca_components=10,knn_k=5,n_propagation=3,input_genes=len(genes),output_genes=len(frozen_tr['genes']),training_WT_cells=len(ids)),training_seconds=training_seconds,validation_seconds=time.monotonic()-validation_start,best_validation_mse=vm,epochs=None,steps=None,stop_reason='native_ridge_solver_returned',convergence_claim='Native ridge fit completed; epoch/gradient plateau not applicable to this CPU analytic/statistical method.',precision='native NumPy/sklearn floating point; output FP32',training_seed=a.seed,prior_path=str(prior),prior_sha256=sha(prior),adapter_sha256=SOURCE_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False,training_cell_ids=tr['cell_id'][ids].tolist(),limits='Native CPU CellOracle with public mm10 promoter motif prior, training animals controls only; known single TF interventions in held-out animals, one Flexpool. Three TF targets; compare TF-matched baseline only.')
  if a.phase=='repeat':
   tic=time.monotonic();outputs=[]
   for target in targets:
    prediction=np.empty_like(q['x'],dtype=np.float32)
    for animal in sorted(set(map(str,q['mouse']))):
     mask=q['mouse']==animal;prediction[mask]=predict(q['x'][mask],q['cell_id'][mask],target)
    outputs.append(prediction)
   np.savez_compressed(out/'predictions.npz',pred=np.asarray(outputs),labels=np.asarray(targets),genes=frozen_tr['genes'],query_control=frozen_q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  cap=budget_for_board(a.board);record['budget_cap_seconds']=cap;assert record['total_seconds']<=cap,'Native fit exceeded declared resource budget; retain artifact, do not silently accept in capped leaderboard'
  (out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=vm)
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
