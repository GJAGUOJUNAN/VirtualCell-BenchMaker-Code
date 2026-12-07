"""Native CPU D-SPIN pseudolikelihood/Gibbs,3 native sparsity choices."""
import argparse,hashlib,json,os,resource,time,traceback
from pathlib import Path
import anndata as ad,numpy as np,pandas as pd
from dspin import GeneDSPIN
from dspin.compute import sample_states_mcmc
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1]
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['D055','D060'],required=True);ap.add_argument('--candidate',type=int,default=0);ap.add_argument('--seed',type=int,default=44089);ap.add_argument('--board',choices=['best','budget'],default='budget');ap.add_argument('--phase',choices=['hpo','repeat'],default='hpo');a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_D-SPIN')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
 if (out/'fit.json').exists():raise SystemExit('Completed fit immutable')
 state=dict(model='D-SPIN',dataset=a.dataset,candidate=a.candidate,seed=a.seed,board=a.board,pid=os.getpid(),status='NATIVE_TRAINING',backend='CPU',cpu_threads=8)
 def save(**kw):state.update(kw);p=out/'status.json.tmp';p.write_text(json.dumps(state,indent=2));p.replace(out/'status.json')
 lease,cpu_lock=acquire_cpu_block(8);state['cpu_resource_lease']=lease;save();beg=time.monotonic();cpu_beg=time.process_time()
 try:
  np.random.seed(a.seed);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);q=read(panel['roles']['query']['path']);targets=panel['manifest']['test_target'];x=tr['x'].astype(np.float64)
  low,high=np.quantile(x,[1/3,2/3],axis=0);states=np.where(x>high,1,np.where(x>low,0,-1)).astype(np.float64);data=ad.AnnData(x,obs=pd.DataFrame({'condition':tr['label']},index=tr['cell_id']),var=pd.DataFrame(index=tr['genes']));native=GeneDSPIN(data,str(out/'native_fit'),x.shape[1],discretize_params={'use_default_discretize':False});native._onmf_rep_tri=states
  parameters=dict(num_epoch=2000,seed=a.seed,save_log=False,lambda_l1_j=[.01,.005,.02][a.candidate]);native.network_inference(sample_id_key='condition',method='pseudo_likelihood',params=parameters);j=native.network;h=native.responses;assert np.isfinite(j).all() and np.isfinite(h).all();training_seconds=time.monotonic()-beg
  decoder=np.empty((3,x.shape[1]))
  for s in [-1,0,1]:
   for g in range(x.shape[1]):
    values=x[states[:,g]==s,g];decoder[s+1,g]=values.mean() if len(values) else x[:,g].mean()
  names=list(native._samp_list)
  def predict(target,n,seed):
   assert target in names;sampled=sample_states_mcmc(j,h[:,names.index(target)],sample_size=n,mixing_time=20000,samp_gap=256,seed=seed);assert sampled.shape==(x.shape[1],n);prediction=np.column_stack([decoder[sampled[g].astype(int)+1,g] for g in range(x.shape[1])]);assert np.isfinite(prediction).all();return prediction.astype(np.float32)
  validation_start=time.monotonic();errors=[]
  for target in targets:
   mask=val['label']==target
   if mask.any():pred=predict(target,min(128,len(q['x'])),77129);errors.append(float(np.mean((pred.astype(np.float64).mean(0)-val['x'][mask].astype(np.float64).mean(0))**2)))
  vm=float(np.mean(errors)) if errors else None;gradient=np.asarray(native.train_log['network_gradient']);finite_gradient=gradient[np.isfinite(gradient)]
  record=dict(state,configuration=parameters,training_seconds=training_seconds,validation_seconds=time.monotonic()-validation_start,best_validation_mse=vm,epochs_attempted=int(len(finite_gradient)),native_network_gradient_min=float(finite_gradient.min()),native_network_gradient_last=float(finite_gradient[-1]),native_gradient_trace=finite_gradient.tolist(),stop_reason='native_optimizer_finished_with_its_backtracking_rule',convergence_claim='Native gradient/backtracking trace retained; do not infer convergence solely from2000-epoch cap.',precision='native float64 statistics/Gibbs; RNA outputFP32',test_expression_loaded=False,query_controls_used_for_hpo=False,adapter_sha256=sha(Path(__file__)),native_source_sha256=sha(Path(__import__('dspin.compute',fromlist=['compute']).__file__)),scope='Native pseudolikelihood and native Gibbs. Frozen256 genes and train-only ternary RNA decoder retained; observed KO fields, not an unseen-intervention forecast. Optimizer may be deterministic; seed variability includes native MCMC.')
  np.savez_compressed(out/'native_checkpoint.npz',network=j,fields=h,low=low,high=high,rna_decoder=decoder,condition_names=np.asarray(names))
  if a.phase=='repeat':
   tic=time.monotonic();prediction=np.asarray([predict(t,len(q['x']),a.seed) for t in targets]);np.savez_compressed(out/'predictions.npz',pred=prediction,labels=np.asarray(targets),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);cap=budget_for_board(a.board);record['budget_cap_seconds']=cap;assert record['total_seconds']<=cap,'Recorded native run exceeds common budget, not accepted as capped result'
  (out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=vm)
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
