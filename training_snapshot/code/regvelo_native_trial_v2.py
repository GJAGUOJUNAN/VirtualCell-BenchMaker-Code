"""Native REGVELOVI loss/AdamW/annealing, real U/S, native regulon block, frozen RNA adapter."""
import argparse,ast,hashlib,inspect,json,os,resource,sys,time,traceback
from pathlib import Path
from unittest.mock import patch
import anndata as ad,numpy as np,pandas as pd,torch,torch_npu
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');E=Path('/home/gja/最终版_Benchmark_运行环境');REPO=E/'models/repos/RegVelo/repo';sys.path.append(str(E/'envs/vc_regvelo_py310/lib/python3.10/site-packages'));sys.path.insert(0,str(REPO/'src'))
from regvelo import REGVELOVI
from regvelo.tools import in_silico_block_simulation
from scvi.model.base import BaseModelClass
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_RegVelo')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='RegVelo',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=a.card,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='npu:'+str(a.card);torch.npu.set_device(dev);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);extra=R/'additional_data'/a.dataset;inputs=extra/'regvelo_real_layers';acceptance=json.loads((inputs/'acceptance.json').read_text());assert acceptance['status']=='REAL_LAYERS_FROZEN_WT_MAPPING_PASS';assert sha(inputs/'train.npz')==acceptance['input_files']['train'];tr=read(inputs/'train.npz');val=read(panel['roles']['val']['path']);manifest=json.loads((Path(panel['roles']['train']['path']).parent/'manifest.json').read_text());genes=tr['genes'];index={str(g):i for i,g in enumerate(genes)};targets=[manifest['target_gene']] if a.dataset=='D055' else manifest['target_genes'];priorpath=extra/('celloracle_expanded_inputs/TFdict_D060.json' if a.dataset=='D060' else 'celloracle_prior/TFdict_D055.json');tf=json.loads(priorpath.read_text());W=np.zeros((len(genes),len(genes)),np.float32)
  for target,regulators in tf.items():
   if target in index:
    for regulator in regulators:
     if regulator in index:W[index[target],index[regulator]]=1
  assert all(t in index and W[:,index[t]].sum()>0 for t in targets)
  def data(raw):
   obj=ad.AnnData(raw['x'].copy(),obs=pd.DataFrame(index=raw['cell_id']),var=pd.DataFrame(index=genes))
   for source,dest in [('spliced','Ms'),('unspliced','Mu')]:obj.layers[dest]=np.maximum(raw[source]/raw[source+'_full_library_sum'][:,None]*10000,1e-4).astype(np.float32)
   return obj
  train=data(tr);REGVELOVI.setup_anndata(train,spliced_layer='Ms',unspliced_layer='Mu')
  def construct(device):
   m=REGVELOVI(train,W=torch.tensor(W),regulators=[g for g in genes if W[:,index[str(g)]].any()],soft_constraint=True);m.to_device(torch.device(device));m.module.max_epochs=1500;m.module.current_epoch=0;m.module.global_step=0
   if str(device).startswith('npu'):
    # Native GRN starts at exactly zero, giving constant transcription rates.
    # Use exact native CPU Pearson reductions at this numerically singular boundary.
    original=m.module.pearson_correlation_loss
    m.module.pearson_correlation_loss=lambda lhs,rhs,eps=1e-6:original(lhs.cpu(),rhs.cpu(),eps).to(device)
   return m
  torch.manual_seed(9823);cpu=construct('cpu');npu=construct(dev);npu.module.load_state_dict(cpu.module.state_dict());cpu.module.eval();npu.module.eval();batch=next(iter(cpu._make_data_loader(train,batch_size=8,shuffle=False)));native_rsample=torch.distributions.Normal.rsample
  def common_rsample(self,sample_shape=torch.Size()):return native_rsample(torch.distributions.Normal(self.loc.cpu(),self.scale.cpu()),sample_shape).to(self.loc.device)
  with patch.object(torch.distributions.Normal,'rsample',common_rsample):
   torch.manual_seed(9911);cl=cpu.module(batch,loss_kwargs={'kl_weight':0.})[-1].loss;cl.backward();torch.manual_seed(9911);nl=npu.module({k:v.to(dev) for k,v in batch.items()},loss_kwargs={'kl_weight':0.})[-1].loss;nl.backward()
  errors=[];passes=True;gradient_details=[]
  for (name,p),(_,q) in zip(cpu.module.named_parameters(),npu.module.named_parameters()):
   if p.grad is not None:
    diff=float((p.grad-q.grad.cpu()).abs().max());passed=torch.allclose(p.grad,q.grad.cpu(),rtol=.03,atol=.02);errors.append(diff);passes=passes and passed;gradient_details.append(dict(parameter=name,cpu_max_abs=float(p.grad.abs().max()),npu_max_abs=float(q.grad.abs().max()),difference_max_abs=diff,pass_check=passed))
  (out/'backend_gradient_diagnostics.json').write_text(json.dumps(gradient_details,indent=2))
  parity=dict(status='NATIVE_REGVELO_REAL_SU_LOSS_GRADIENT_PARITY_PASS',loss_cpu=float(cl),loss_npu=float(nl),gradient_max_abs=max(errors),native_module_source_sha256=sha(Path(inspect.getsourcefile(type(cpu.module)))),backend_bridge='Exact native Pearson correlation loss evaluated on CPU float32 with autograd transfers; Ascend reduction at constant initial GRN caused an observed gradient mismatch. No epsilon,loss,prior or initialization changed.',scope='Genuine frozen WT U/S, native VELOVAE full loss and GRN gradients, common latent noise/dropout-off for deterministic gate')
  assert torch.allclose(cl,nl.cpu(),rtol=.01,atol=.02) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,npu,cl,nl;torch.npu.empty_cache();torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);np.random.seed(a.seed);model=construct(dev);lr=.01*[1,.5,2][a.candidate];opt=torch.optim.AdamW(model.module.parameters(),lr=lr,weight_decay=1e-5,eps=1e-16);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];best=float('inf');bad=0;steps=0;train_s=0;val_s=0;stop='official_max1500_epochs';exhausted=False
  # Exact upstream intervention statements, without loading/saving a model for
  # each validation. The same native model is restored after every simulation.
  blocksource=Path(inspect.getsourcefile(in_silico_block_simulation));fn=next(n for n in ast.parse(blocksource.read_text()).body if isinstance(n,ast.FunctionDef));start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='perturb_GRN' for t in n.targets));end=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='adata_target_perturb' for t in n.targets));blockcode=compile(ast.Module(body=fn.body[start:end],type_ignores=[]),str(blocksource),'exec')
  def prediction(raw,anchor):
   obj=data(raw);model.module.eval();model.is_trained_=True;weight=model.module.v_encoder.fc1.weight.detach().clone();cs=torch.get_rng_state();ns=torch.npu.get_rng_state(dev);torch.manual_seed(77129);torch.npu.manual_seed_all(77129)
   with torch.no_grad():base_s,base_u=model.rgv_expression_fit(adata=obj,n_samples=30,return_numpy=True)
   scope=dict(reg_vae_perturb=model,adata=obj,TF=targets,effects=0,cutoff=1e-3,customized_GRN=None,torch=torch);exec(blockcode,scope);after=model.module.v_encoder.fc1.weight.detach().clone();torch.manual_seed(77129);torch.npu.manual_seed_all(77129)
   try:
    with torch.no_grad():ko_s,ko_u=model.rgv_expression_fit(adata=obj,n_samples=30,return_numpy=True)
   finally:model.module.v_encoder.fc1.weight.data.copy_(weight);torch.set_rng_state(cs);torch.npu.set_rng_state(ns,dev)
   assert all(np.isfinite(v).all() for v in [base_s,base_u,ko_s,ko_u]);ratio=np.maximum(ko_s,0)/np.maximum(base_s,1e-4);projection=np.asarray([index[str(g)] for g in val['genes']]);p=np.log1p(np.expm1(anchor)*ratio[:,projection]).astype(np.float32)
   evidence=dict(active_target_edges={t:int((weight[:,index[t]].abs()>1e-3).sum()) for t in targets},changed_target_columns=np.flatnonzero(np.any(weight.cpu().numpy()!=after.cpu().numpy(),axis=0)).tolist(),measurable_native_block_effect=not np.allclose(base_s,ko_s,rtol=1e-6,atol=1e-7),no_effect_policy='A learned zero or below-cutoff native effect is reported and scored as produced, never forced or discarded')
   return p,evidence,dict(base_s=base_s,base_u=base_u,blocked_s=ko_s,blocked_u=ko_u,before=weight.cpu().numpy(),after=after.cpu().numpy())
  projection=np.asarray([index[str(g)] for g in val['genes']]);anchor=tr['x'][:,projection]
  def validate():
   labels=set(map(str,panel['roles']['test']['labels']));mask=np.isin(val['label'].astype(str),list(labels));truth=val['x'][mask]
   if not len(truth):return None
   p,_,_=prediction(tr,anchor);return float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2))
  save(status='NATIVE_TRAINING',precision='FP32',learning_rate=lr,budget_cap_seconds=cap,max_epochs=1500,batch_size=len(train),genuine_SU=True)
  for epoch in range(1,1501):
   model.module.train();model.module.current_epoch=epoch-1;losses=[]
   for batch in model._make_data_loader(train,batch_size=len(train),shuffle=True):
    if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';exhausted=True;break
    model.module.global_step=steps;tic=time.monotonic();opt.zero_grad();loss=model.module({k:v.to(dev) for k,v in batch.items()},loss_kwargs={'kl_weight':min(1.,(epoch-1)/400.)})[-1].loss;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.module.parameters(),10.);opt.step();torch.npu.synchronize();train_s+=time.monotonic()-tic;steps+=1;losses.append(float(loss.detach()))
   if epoch%50==0 or exhausted:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.module.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if epoch>=500 and vm is not None and bad>=6:stop='predeclared_validation_plateau';break
   if exhausted:break
  torch.save(model.module.state_dict(),out/'last_checkpoint.pt');record=dict(state,epochs=epoch,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',learning_rate=lr,optimizer='Native AdamW,weight_decay1e-5,eps1e-16,globalnormclip10',batch_size=len(train),max_epochs=1500,kl_schedule='Native scvi400-epoch linear warmup; native RegVelo epoch/global_step fields passed explicitly',training_WT_cells=len(train),input_acceptance=acceptance,prior_sha256=sha(priorpath),source_sha256=sha(REPO/'src/regvelo/_model.py'),native_module_sha256=sha(REPO/'src/regvelo/_module.py'),block_source_sha256=sha(blocksource),adapter_sha256=SCRIPT_SHA,backend='NPU native model,exact native Pearson reduction on CPU float32 with full gradient transfer; original zero GRN initialization retained',variant='Native WT S/U RegVelo,full published default architecture and optimization,upstream regulon block statements and posterior RNA abundance-ratio adapter unchanged',validation_source='Frozen training WT genuine U/S and WT RNA anchor; frozen validation KO RNA used only for selection. No validation/test RNA enters training.',test_expression_loaded=False,query_controls_used_for_hpo=False,experimental_limits='D055 WT/KO batch confounding; D060 single-library technical cell holdout; D0601000 native input genes projected to frozen256 scoring genes')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.module.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   assert sha(inputs/'query.npz')==acceptance['input_files']['query'];q=read(inputs/'query.npz');frozen=read(panel['roles']['query']['path']);assert np.array_equal(q['cell_id'],frozen['cell_id']) and np.array_equal(q['genes'],genes);tic=time.monotonic();p,evidence,native=prediction(q,frozen['x']);assert np.isfinite(p).all();np.savez_compressed(out/'predictions.npz',pred=p[None],labels=np.asarray(panel['roles']['test']['labels'],dtype=str),genes=frozen['genes'],query_control=frozen['x']);np.savez_compressed(out/'native_reconstructions_and_block.npz',**native,genes=genes);record.update(inference_seconds=time.monotonic()-tic,native_block_evidence=evidence)
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=torch.npu.max_memory_allocated(dev));(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
