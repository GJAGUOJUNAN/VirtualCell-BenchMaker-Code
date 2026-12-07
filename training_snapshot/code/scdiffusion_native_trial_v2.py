"""Full native scDiffusion: RNA AE,latent diffusion,noisy classifier,classifier-guided sampling."""
import argparse,copy,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
import numpy as np,torch,torch_npu
from torch.nn import functional as TF
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scDiffusion/repo');sys.path.insert(0,str(REPO))
from VAE.VAE_model import VAE
from guided_diffusion.script_util import create_model_and_diffusion,model_and_diffusion_defaults,create_classifier,classifier_and_diffusion_defaults
from guided_diffusion.resample import create_named_schedule_sampler
from guided_diffusion.nn import update_ema
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_scDiffusion')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='scDiffusion',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=a.card,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='npu:'+str(a.card);torch.npu.set_device(dev);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);classes=sorted(set(map(str,tr['label'])));class_id={s:i for i,s in enumerate(classes)};requested=list(map(str,panel['roles']['test']['labels']));assert set(requested)<=set(classes);factor=[1.,.5,2.][a.candidate]
  protocol=dict(version=1,backend='Native PyTorch three-stage pipeline,Ascend only after CPU/NPU operator/gradient gates',native_max_steps=dict(AE=200000,diffusion=800000,classifier=400000),budget_fractions=dict(AE=.25,diffusion=.5,classifier=.25),native_configuration='train.sh and VAE_train.py/cell_train.py/classifier_train.py reference;AE1024x3/128-latent,Cell_Unet512/512/256/128,1000 diffusion steps,noisy classifier2(actual classes),native guidance scale2 below reverse step500',input='Already-frozen logCP10K RNA,all256 scoring genes; no second normalization/filtering. Native from-scratch AE branch, no mismatched human pretrained gene-space padding.',early_stopping='AE validation reconstruction every1000,min10000/patience10;diffusion validation noise MSE every2000,min20000/patience10;classifier validation CE every1000,min10000/patience10. Native objectives unchanged. Final HPO choice uses full-pipeline frozen validation mean RNA MSE only.',budgets='Predeclared stage ceilings; unused earlier allowance rolls into later stages. Native stage must perform actual updates. No test-based allocation.',output='Native full1000-step ancestral classifier-guided latent generation,then native AE ReLU decoder; actual observed condition labels,not invented cell types. Counts of generated test cells match allowed query controls.')
  pp=F/'protocol/scDiffusion_native_three_stage_v1.json'
  if pp.exists():assert json.loads(pp.read_text())==protocol
  else:pp.write_text(json.dumps(protocol,indent=2))
  def ae(device):return VAE(num_genes=len(tr['genes']),device=device,seed=a.seed,loss_ae='mse',hidden_dim=128,decoder_activation='ReLU')
  torch.manual_seed(9823);ca=ae('cpu');na=ae(dev);na.load_state_dict(ca.state_dict());x=torch.tensor(tr['x'][:32]);ca.train_step(x);na.train_step(x.to(dev));ae_error=max(float((p.detach()-q.detach().cpu()).abs().max()) for p,q in zip(ca.parameters(),na.parameters()));assert ae_error<.005
  cfg=model_and_diffusion_defaults();torch.manual_seed(9823);cb,diffusion=create_model_and_diffusion(**cfg);nb,_=create_model_and_diffusion(**cfg);nb.to(dev);nb.load_state_dict(cb.state_dict());ca.eval();na.eval()
  with torch.no_grad():latent=ca(x,return_latent=True)
  t=torch.arange(len(x),dtype=torch.long)*31;noise=torch.randn_like(latent);cl=diffusion.training_losses(cb,latent,t,noise=noise)['loss'].mean();nl=diffusion.training_losses(nb,latent.to(dev),t.to(dev),noise=noise.to(dev))['loss'].mean();cl.backward();nl.backward();d_errors=[];passes=True
  for p,q in zip(cb.parameters(),nb.parameters()):
   if p.grad is not None:d_errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.02,atol=.005)
  assert torch.allclose(cl,nl.cpu(),rtol=.01,atol=.005) and passes
  cc=create_classifier(128,[512,512,256,128],num_class=len(classes),dropout=.1);nc=create_classifier(128,[512,512,256,128],num_class=len(classes),dropout=.1).to(dev);nc.load_state_dict(cc.state_dict());cc.eval();nc.eval();y=torch.tensor([class_id[str(s)] for s in tr['label'][:32]]);noisy=diffusion.q_sample(latent,t,noise=noise);ccl=TF.cross_entropy(cc(noisy,t),y);ncl=TF.cross_entropy(nc(noisy.to(dev),t.to(dev)),y.to(dev));ccl.backward();ncl.backward();c_errors=[];passes=True
  for p,q in zip(cc.parameters(),nc.parameters()):
   if p.grad is not None:c_errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.02,atol=.005)
  assert torch.allclose(ccl,ncl.cpu(),rtol=.01,atol=.005) and passes
  parity=dict(status='NATIVE_SCDIFFUSION_ALL_THREE_STAGES_PARITY_PASS',AE_native_update_parameter_max_abs=ae_error,diffusion_loss_cpu=float(cl),diffusion_loss_npu=float(nl),diffusion_gradient_max_abs=max(d_errors),classifier_loss_cpu=float(ccl),classifier_loss_npu=float(ncl),classifier_gradient_max_abs=max(c_errors),native_configuration=cfg)
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del ca,na,cb,nb,cc,nc,cl,nl,ccl,ncl;torch.npu.empty_cache();torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);np.random.seed(a.seed);auto=ae(dev)
  for group in auto.optimizer_autoencoder.param_groups:group['lr']*=factor
  cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();x=torch.tensor(tr['x'],device=dev);vx=torch.tensor(val['x'],device=dev);y=torch.tensor([class_id[str(s)] for s in tr['label']],device=dev);vy=torch.tensor([class_id[str(s)] for s in val['label']],device=dev);history=[];stage_records=[];steps=0
  def batches(n):
   while True:
    for ids in torch.randperm(n,device=dev).split(128):
     if len(ids)==128:yield ids
  stream=batches(len(x));best=float('inf');bad=0;stage_start=time.monotonic();stage_steps=0;reason='native200000_steps'
  save(status='NATIVE_TRAINING',stage='NATIVE_RNA_AE',precision='FP32',budget_cap_seconds=cap,stage_budget_protocol_sha256=sha(pp),max_steps=200000)
  for step in range(1,200001):
   if stage_steps and time.monotonic()-beg>=.25*cap:reason='predeclared_AE_stage_budget';break
   auto.train();stats=auto.train_step(x[next(stream)]);assert np.isfinite(stats['loss_reconstruction']);stage_steps=step;steps+=1
   if step%1000==0:
    auto.eval();vm=None
    if len(vx):
     with torch.no_grad():vm=float(TF.mse_loss(auto(vx),vx))
     if vm<best:best=vm;bad=0;torch.save(auto.state_dict(),out/'AE_best.pt')
     else:bad+=1
    history.append(dict(stage='AE',step=step,training_loss=stats['loss_reconstruction'],validation_loss=vm,elapsed=time.monotonic()-beg));save(stage='NATIVE_RNA_AE',stage_step=step,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=10000 and len(vx) and bad>=10:reason='predeclared_AE_validation_plateau';break
  assert stage_steps>0;stage_records.append(dict(stage='AE',steps=stage_steps,stop_reason=reason,seconds=time.monotonic()-stage_start,best_validation_loss=best if np.isfinite(best) else None));torch.save(auto.state_dict(),out/'AE_last.pt')
  if (out/'AE_best.pt').exists():auto.load_state_dict(torch.load(out/'AE_best.pt',map_location='cpu',weights_only=True))
  auto.eval()
  with torch.no_grad():z=auto(x,return_latent=True).detach();vz=auto(vx,return_latent=True).detach() if len(vx) else torch.empty(0,128,device=dev)
  backbone,diffusion=create_model_and_diffusion(**cfg);backbone.to(dev);ema=copy.deepcopy(backbone);ema.requires_grad_(False);opt=torch.optim.AdamW(backbone.parameters(),lr=1e-4*factor,weight_decay=1e-4);schedule=create_named_schedule_sampler('uniform',diffusion);stream=batches(len(z));best=float('inf');bad=0;stage_start=time.monotonic();stage_steps=0;reason='native800000_steps'
  save(stage='NATIVE_LATENT_DIFFUSION',stage_step=0,max_steps=800000)
  for step in range(1,800001):
   if stage_steps and time.monotonic()-beg>=.75*cap:reason='predeclared_diffusion_stage_budget';break
   backbone.train();ids=next(stream);t,w=schedule.sample(len(ids),torch.device(dev));loss=(diffusion.training_losses(backbone,z[ids],t)['loss']*w).mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();update_ema(ema.parameters(),backbone.parameters(),rate=.9999)
   for group in opt.param_groups:group['lr']=1e-4*factor*(1-(step-1)/800000)
   steps+=1;stage_steps=step
   if step%2000==0:
    vm=None
    if len(vz):
     ema.eval();cs=torch.npu.get_rng_state(dev);torch.npu.manual_seed_all(77129)
     with torch.no_grad():t=torch.arange(len(vz),device=dev)%1000;vm=float(diffusion.training_losses(ema,vz,t)['loss'].mean())
     torch.npu.set_rng_state(cs,dev)
     if vm<best:best=vm;bad=0;torch.save(ema.state_dict(),out/'diffusion_best.pt')
     else:bad+=1
    history.append(dict(stage='diffusion',step=step,training_loss=float(loss.detach()),validation_loss=vm,elapsed=time.monotonic()-beg));save(stage='NATIVE_LATENT_DIFFUSION',stage_step=step,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=20000 and len(vz) and bad>=10:reason='predeclared_diffusion_validation_plateau';break
  assert stage_steps>0;stage_records.append(dict(stage='diffusion',steps=stage_steps,stop_reason=reason,seconds=time.monotonic()-stage_start,best_validation_loss=best if np.isfinite(best) else None));torch.save(backbone.state_dict(),out/'diffusion_last.pt');torch.save(ema.state_dict(),out/'diffusion_last_ema.pt')
  if (out/'diffusion_best.pt').exists():ema.load_state_dict(torch.load(out/'diffusion_best.pt',map_location='cpu',weights_only=True))
  classifier=create_classifier(128,[512,512,256,128],num_class=len(classes),dropout=.1).to(dev);opt=torch.optim.AdamW(classifier.parameters(),lr=3e-4*factor,weight_decay=0.);stream=batches(len(z));best=float('inf');bad=0;stage_start=time.monotonic();stage_steps=0;reason='native400000_steps'
  save(stage='NATIVE_NOISY_CLASSIFIER',stage_step=0,max_steps=400000)
  for step in range(1,400001):
   if stage_steps and time.monotonic()-beg>=cap:reason='predeclared_classifier_stage_budget';break
   classifier.train();ids=next(stream);t,_=schedule.sample(len(ids),torch.device(dev),start_guide_time=500);noisy=diffusion.q_sample(z[ids],t);loss=TF.cross_entropy(classifier(noisy,t),y[ids]);assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();steps+=1;stage_steps=step
   if step%1000==0:
    vm=None
    if len(vz):
     classifier.eval();cs=torch.npu.get_rng_state(dev);torch.npu.manual_seed_all(77129)
     with torch.no_grad():t=torch.arange(len(vz),device=dev)%500;vm=float(TF.cross_entropy(classifier(diffusion.q_sample(vz,t),t),vy))
     torch.npu.set_rng_state(cs,dev)
     if vm<best:best=vm;bad=0;torch.save(classifier.state_dict(),out/'classifier_best.pt')
     else:bad+=1
    history.append(dict(stage='classifier',step=step,training_loss=float(loss.detach()),validation_loss=vm,elapsed=time.monotonic()-beg));save(stage='NATIVE_NOISY_CLASSIFIER',stage_step=step,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=10000 and len(vz) and bad>=10:reason='predeclared_classifier_validation_plateau';break
  assert stage_steps>0;stage_records.append(dict(stage='classifier',steps=stage_steps,stop_reason=reason,seconds=time.monotonic()-stage_start,best_validation_loss=best if np.isfinite(best) else None));torch.save(classifier.state_dict(),out/'classifier_last.pt')
  if (out/'classifier_best.pt').exists():classifier.load_state_dict(torch.load(out/'classifier_best.pt',map_location='cpu',weights_only=True))
  auto.eval();ema.eval();classifier.eval()
  def model_fn(x,t,y=None):return ema(x,t)
  def cond_fn(x,t,y=None):
   with torch.enable_grad():
    x_in=x.detach().requires_grad_(True);log_probs=TF.log_softmax(classifier(x_in,t),dim=-1);selected=log_probs[range(len(log_probs)),y.view(-1)];return torch.autograd.grad(selected.sum(),x_in)[0]*2
  def predict(n,label):
   result=[]
   for start in range(0,n,128):
    count=min(128,n-start);condition=torch.full((count,),class_id[label],dtype=torch.long,device=dev);latent,trajectory=diffusion.p_sample_loop(model_fn,(count,128),clip_denoised=True,cond_fn=cond_fn,model_kwargs={'y':condition},device=torch.device(dev),start_time=1000,start_guide_steps=500)
    with torch.no_grad():result.append(auto(latent,return_decoded=True).cpu().numpy())
   return np.vstack(result)
  training_s=time.monotonic()-beg;tic=time.monotonic();errors=[];torch.manual_seed(77129);torch.npu.manual_seed_all(77129)
  for label in sorted(set(map(str,val['label']))-{'control'}):
   truth=val['x'][val['label']==label];p=predict(max(128,len(truth)),label);errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
  vm=float(np.mean(errors)) if errors else None;selection_seconds=time.monotonic()-tic;(out/'training_trace.json').write_text(json.dumps(history,indent=2));record=dict(state,steps=steps,training_seconds=training_s,validation_seconds=selection_seconds,best_validation_mse=vm,stop_reason='three_native_stages_completed_with_recorded_individual_stopping',stage_records=stage_records,convergence_claim=all('plateau' in x['stop_reason'] for x in stage_records),native_configuration=cfg,AE_architecture='Native1024x3 encoder/decoder,128 L2 latent,from-scratch,no unmeasured-gene padding',classifier_classes=class_id,candidate_lr_scale=factor,stage_budget_protocol_sha256=sha(pp),source_sha256=sha(REPO/'VAE/VAE_model.py'),diffusion_source_sha256=sha(REPO/'guided_diffusion/gaussian_diffusion.py'),sampling_source_sha256=sha(REPO/'classifier_sample.py'),adapter_sha256=SCRIPT_SHA,variant='Full native AE +unconditional latent diffusion +noisy classifier +native classifier guidance2 belowstep500,full1000-step ancestral sampling,nativeReLU RNA decoder',information='Observed training WT and KO RNA,actual intervention classes. Conditional distribution generation,not unseen-intervention causal prediction; input information differs from WT-only GRN methods.',test_expression_loaded=False,query_controls_used_for_hpo=False)
  if a.phase=='repeat':
   torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);q=read(panel['roles']['query']['path']);tic=time.monotonic();prediction=np.asarray([predict(len(q['x']),s) for s in requested]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=np.asarray(requested),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=torch.npu.max_memory_allocated(dev));(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=vm)
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
