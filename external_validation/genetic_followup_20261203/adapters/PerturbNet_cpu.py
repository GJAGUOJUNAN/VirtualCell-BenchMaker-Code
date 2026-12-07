"""Native PerturbNet counts/GenotypeVAE/full20-flow; unchanged frozen training set, CPU backend."""
import argparse,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');E=Path('/home/gja/最终版_Benchmark_运行环境');sys.path.insert(0,str(R/'runners'))
from resource_lease import acquire_cpu_block,budget_for_board

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 import numpy as np
 with np.load(p,allow_pickle=False) as z:return dict(z)
class StageBudget(Exception):pass

def main():
 ap=argparse.ArgumentParser()
 for n in ['dataset','board','phase']:ap.add_argument('--'+n,required=True)
 for n,v in [('candidate',0),('seed',44089)]:ap.add_argument('--'+n,type=int,default=v)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_PerturbNet')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);beg=time.monotonic();cpu_beg=time.process_time();cap=budget_for_board(a.board);state=dict(model='PerturbNet',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),cpu_resource_lease=lease,backend='native CPU',budget_cap_seconds=cap)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_TRAINING',stage='IMPORT_AND_COUNTS_VERIFICATION')
 try:
  import numpy as np,torch,anndata as ad
  from scipy import sparse
  from perturbnet_genetic_adapter import load
  repo=E/'models/repos/PerturbNet/repo';compat=load(repo)
  from perturbnet.cinn.flow import Net2NetFlow_scVIGenoFlow
  from perturbnet.cinn.flow_generate import SCVIZ_CheckNet2Net
  from perturbnet.genotypevae.genotypeVAE import GenotypeVAE_Customize,vae_loss
  from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
  from perturbnet.pytorch_scvi.scvi_generate_z import scvi_predictive_z
  from scvi.model import SCVI
  from scvi.data import setup_anndata
  from scvi.core.trainers import UnsupervisedTrainer
  torch.set_num_threads(8);torch.manual_seed(a.seed);np.random.seed(a.seed);rng=np.random.default_rng(a.seed);factor=[1.,.5,2.][a.candidate]
  panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);requested=list(map(str,panel['roles']['test']['labels']));cr=Path(panel['native_counts']);cm=json.loads((cr/'manifest.json').read_text())
  for role in ['train','query']:
   assert sha(Path(panel['roles'][role]['path']))==cm['roles'][role]['panel_sha256'];assert sha(cr/(role+'_counts.npz'))==cm['roles'][role]['counts_sha256']
  counts=sparse.load_npz(cr/'train_counts.npz');identity=read(cr/'train_identity.npz');assert np.array_equal(identity['cell_id'],tr['cell_id']);assert (counts.data>=0).all() and np.array_equal(counts.data,np.rint(counts.data));columns=identity['selected_columns'];labels=tr['label'].astype(str);genes=sorted({g for s in set(labels)|set(requested) for g in s.split('+') if g!='control'});gi={g:i for i,g in enumerate(genes)}
  def condition(ls):
   ar=np.zeros((len(ls),len(gi)),np.float32)
   for i,s in enumerate(ls):
    for g in str(s).split('+'):
     if g!='control':ar[i,gi[g]]=1
   return torch.tensor(ar)
  onehot=condition(labels);data=ad.AnnData(counts.copy());setup_anndata(data);scvi=SCVI(data,n_hidden=128,n_latent=10,n_layers=1,gene_likelihood='nb',use_cuda=False)
  trainer=UnsupervisedTrainer(scvi.model,data,train_size=1.,test_size=0.,use_cuda=False,batch_size=128,n_epochs_kl_warmup=400,metrics_to_monitor=[],silent=True,seed=a.seed)
  import types
  native_loop=trainer.on_training_loop
  def budget_loop(self,tensors_dict):
   if time.monotonic()-beg>=cap*.45:raise StageBudget()
   native_loop(tensors_dict)
  trainer.on_training_loop=types.MethodType(budget_loop,trainer)
  assert len(trainer.train_set.indices)==len(labels)
  for loader in trainer._scvi_data_loaders.values():loader.to_monitor=[]
  scvi.trainer=trainer;scvi.train_indices_=trainer.train_set.indices;scvi.test_indices_=trainer.test_set.indices;scvi.validation_indices_=trainer.validation_set.indices
  save(stage='SCVI',native_max_epochs=500)
  try:trainer.train(n_epochs=500,lr=1e-3*factor)
  except StageBudget:pass
  scvi.model.eval();scvi.is_trained_=True;scvi.history_=trainer.history;scvi_steps=getattr(trainer,'n_iter',None);scvi_epochs=getattr(trainer,'epoch',0)+1;assert scvi_steps is None or scvi_steps>0
  genotype=GenotypeVAE_Customize(len(gi),10);gopt=torch.optim.Adam(genotype.parameters(),lr=1e-4*factor);gs=0
  save(stage='GENOTYPE_VAE',native_max_epochs=500,scvi_epochs=scvi_epochs)
  for ge in range(500):
   genotype.train()
   for ix in torch.randperm(len(onehot)).split(128):
    if time.monotonic()-beg>=cap*.55:break
    if len(ix)<2:continue
    batch=onehot[ix];decoded,mean,logvar,_=genotype(batch);loss=vae_loss(decoded,batch,mean,logvar);assert torch.isfinite(loss);gopt.zero_grad();loss.backward();gopt.step();gs+=1
   if time.monotonic()-beg>=cap*.55:break
  assert gs>0;genotype.eval();flow=ConditionalFlatCouplingFlow(in_channels=10,conditioning_dim=10,embedding_dim=10,hidden_dim=1024,hidden_depth=2,n_flows=20,conditioning_depth=2,activation='none',conditioner_use_bn=True);net=Net2NetFlow_scVIGenoFlow(flow,labels,genotype,scvi,{s:i for i,s in enumerate(labels)},onehot.numpy());opt=net.configure_flow_optimizers(4.5e-6*factor);fs=0;history=[]
  save(stage='NATIVE20_FLOW',genotype_steps=gs,native_max_epochs=45)
  for fe in range(45):
   flow.train();losses=[]
   for ix in torch.randperm(len(labels)).split(128):
    if time.monotonic()-beg>=cap*.92:break
    if len(ix)<2:continue
    with torch.no_grad():z=torch.tensor(scvi.get_latent_representation(indices=ix.numpy(),give_mean=False)).float();con=net.encode_con(onehot[ix])
    loss,_=net.shared_step(z.unsqueeze(-1).unsqueeze(-1),con,fs);assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()));fs+=1
   history.append(dict(epoch=fe+1,loss=float(np.mean(losses)) if losses else None,elapsed_seconds=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(flow_epochs=fe+1,steps=fs)
   if time.monotonic()-beg>=cap*.92:break
  assert fs>0;flow.eval();net.training=False;decoder=SCVIZ_CheckNet2Net(net,torch.device('cpu'),scvi_predictive_z(scvi));ctrl=np.flatnonzero(labels=='control');assert len(ctrl)
  # Native learned log-library posterior sampled from training controls only.
  library=scvi.get_latent_library_size(indices=ctrl,give_mean=False)
  def predict(target,n):
   with torch.no_grad():encoded=net.encode_con(condition([target]*n)).numpy();lib=library[rng.choice(len(library),n,replace=True)];_,raw=decoder.sample_data(encoded,lib,batch_size=min(64,n))
   raw=np.asarray(raw,np.float32);tot=np.maximum(raw.sum(1,keepdims=True),1.);return np.log1p(raw/tot*10000.)[:,columns]
  tic=time.monotonic();errors=[]
  for animal in sorted(set(map(str,val['mouse']))):
   for target in sorted(set(map(str,val['label']))-{'control'}):
    p=predict(target,32);truth=val['x'][(val['mouse']==animal)&(val['label']==target)];assert len(truth)==32;errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
  vm=float(np.mean(errors)) if errors else None;val_s=time.monotonic()-tic;torch.save(dict(scvi=scvi.model.state_dict(),genotype=genotype.state_dict(),flow=flow.state_dict()),out/'last_checkpoint.pt')
  record=dict(state,scvi_epochs=scvi_epochs,genotype_epochs=ge+1,genotype_steps=gs,epochs=fe+1,steps=fs,best_validation_mse=vm,validation_seconds=val_s,stop_reason='native_max_epochs_or_predeclared_stage_budget',training_seconds=time.monotonic()-beg-val_s,adapter_sha256=sha(Path(__file__)),counts_manifest=cm,compatibility=compat,split='All frozen training cells; no native internal80/20 split',counts_transform='Native full-gene NB samples, normalize10000/log1p then frozen selected_columns',library_source='Native scVI posterior log-library from training controls only',genotype_input='Accepted native customized genetic identity representation',stage_budget_fractions=[.45,.10,.37,.08],native_caps=dict(scvi=500,genotype=500,flow=45),source_hashes={str(p.relative_to(repo)):sha(p) for p in [repo/'perturbnet/cinn/flow.py',repo/'perturbnet/genotypevae/genotypeVAE.py']},test_expression_loaded=False,query_controls_used_for_hpo=False)
  (out/'backend_parity.json').write_text(json.dumps(dict(status='NATIVE_CPU_NO_BACKEND_TRANSLATION',scope='Direct installed native SCVI trainer loss/optimizer,GenotypeVAE ELBO and native20flow NLL/Adam; no NPU equivalence claimed'),indent=2))
  if a.phase=='repeat':
   q=read(panel['roles']['query']['path']);assert np.array_equal(read(cr/'query_identity.npz')['cell_id'],q['cell_id']);tic=time.monotonic();pred=np.asarray([predict(s,len(q['x'])) for s in requested]);assert np.isfinite(pred).all();np.savez_compressed(out/'predictions.npz',pred=pred,labels=np.asarray(requested),genes=tr['genes'],query_control=q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=vm)
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
