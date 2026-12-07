"""Official scNODE VAE + neural ODE + native Sinkhorn dynamic regularization."""
import argparse,ast,hashlib,inspect,json,os,resource,sys,textwrap,time,traceback,types
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import numpy as np,torch
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scNODE/repo');sys.path.insert(0,str(REPO))
from optim.running import constructscNODEModel
from optim.loss_func import SinkhornLoss,MSELoss
from model.dynamic_model import scNODE
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
# Retain exact native CPU Gaussian generator, transferring only sampled noise.
# Retain native vaeReconstruct, replacing its CPU-only FloatTensor constructor.
def bridge(model):
 source=textwrap.dedent(inspect.getsource(scNODE._sampleGaussian)).replace('r = d.sample(mean.size()).squeeze(-1)','r = d.sample(mean.size()).squeeze(-1).to(mean.device)')
 vae=textwrap.dedent(inspect.getsource(scNODE.vaeReconstruct)).replace('torch.FloatTensor(t_data)','t_data.to(dtype=torch.float32)')
 scope=dict(scNODE._sampleGaussian.__globals__);exec(compile(source+'\n'+vae,'phase15_device_only_bridge','exec'),scope)
 model._sampleGaussian=types.MethodType(scope['_sampleGaussian'],model);model.vaeReconstruct=types.MethodType(scope['vaeReconstruct'],model);return model
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_scNODE')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();assert (F/'protocol/temporal_scoring_v1.json').exists()
 lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='scNODE',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='Native CPU VAE/ODE/Sinkhorn capacity dispatch; no new NPU equivalence claim',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);times=np.unique(tr['label']).astype(float)
  # Native published zebrafish interpolation / wot forecasting reference architecture.
  decoder=None if a.dataset=='D027' else [50]
  def construct(device,adapt=True):
   m=constructscNODEModel(len(tr['genes']),50,None,decoder,[50,50],ode_method='euler').to(device);return bridge(m) if adapt else m
  torch.manual_seed(9823);cpu=construct('cpu',False);reference=construct(dev);reference.load_state_dict(cpu.state_dict());small=[torch.tensor(tr['x'][tr['label']==t][:32]) for t in times[:2]];tp=torch.tensor(times[:2]-times[0],dtype=torch.float32)
  def objective(m,data,tps):
   recon,_,_,latent=m(data,tps,batch_size=16);encoded=[m.vaeReconstruct([x[:16]])[0][0] for x in data];ot=SinkhornLoss(data,recon,blur=.05,scaling=.5,batch_size=24);dr=SinkhornLoss(encoded,latent,blur=.05,scaling=.5,batch_size=None);return ot+dr,recon
  torch.manual_seed(9911);np.random.seed(9911);cl,cp=objective(cpu,small,tp);cl.backward();torch.manual_seed(9911);np.random.seed(9911);nl,npred=objective(reference,[x.to(dev) for x in small],tp.to(dev));nl.backward();gradmax=0;passes=True
  for c,n in zip(cpu.parameters(),reference.parameters()):
   if c.grad is not None:gradmax=max(gradmax,float((c.grad-n.grad.cpu()).abs().max()));passes=passes and torch.allclose(c.grad,n.grad.cpu(),rtol=.02,atol=.01)
  parity=dict(status='NATIVE_SCNODE_CPU_ODE_SINKHORN_GRADIENT_PASS',prediction_max_abs=float((cp.detach()-npred.detach().cpu()).abs().max()),loss_cpu=float(cl),loss_reference_cpu=float(nl),gradient_max_abs=gradmax,device_bridge='Only Gaussian noise tensor placement and vaeReconstruct CPU-only tensor constructor; same native RNG, reparameterization, ODE, losses, derivatives')
  assert torch.allclose(cp,npred.cpu(),rtol=.005,atol=.005) and torch.allclose(cl,nl.cpu(),rtol=.01,atol=.01) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cl,nl,cp,npred;torch.manual_seed(a.seed);np.random.seed(a.seed);model=construct(dev);data=[torch.tensor(tr['x'][tr['label']==t],device=dev) for t in times];tps=torch.tensor(times-times[0],dtype=torch.float32,device=dev);all_data=torch.cat(data);lr=.001*[1,.5,2][a.candidate];cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];train_s=0;val_s=0;steps=0;best=float('inf');stop='official_200_pretrain_plus_1000_dynamic_steps';exhausted=False
  # Validation donor day0 controls are allowed inputs; test donor controls are never used in HPO.
  val_query=read(panel['roles']['query']['path']) if a.dataset=='D065' and len(val['x']) else None
  def trajectory(source,requested):
   relative=np.asarray(requested,dtype=float)-times[0];assert np.all(relative>=0),'Frozen temporal bound check requires forward/initial endpoints'
   grid=np.unique(np.r_[0.,relative]);indices=np.searchsorted(grid,relative);ts=torch.tensor(grid,dtype=torch.float32,device=dev)
   with torch.no_grad():_,_,pred=model.predict(torch.tensor(source,device=dev),ts,n_cells=max(256,len(source)))
   return pred[:,indices,:].detach().cpu().numpy().transpose(1,0,2)
  def validate():
   if not len(val['x']):return None
   errors=[]
   for t in sorted(set(val['label'])):
    donors=sorted(set(val['group'][val['label']==t].astype(str))) if a.dataset=='D065' else ['']
    for donor in donors:
     mask=val['label']==t
     if donor:mask&=val['group'].astype(str)==donor
     source=val_query['x'][val_query['group'].astype(str)==donor] if donor else tr['x'][tr['label']==times[0]];assert len(source)
     # Fixed validation random stream; restore training RNG so validation does not alter training sampling.
     ts=torch.get_rng_state();ns=np.random.get_state();torch.manual_seed(77129);np.random.seed(77129)
     p=trajectory(source,[t])[0];torch.set_rng_state(ts);np.random.set_state(ns);errors.append(float(np.mean((p.astype(np.float64).mean(0)-val['x'][mask].astype(np.float64).mean(0))**2)))
   return float(np.mean(errors))
  save(status='NATIVE_TRAINING',precision='FP32',budget_cap_seconds=cap,learning_rate=lr,latent_dim=50,pretrain_steps=200,dynamic_steps=1000,batch_size=32)
  preopt=torch.optim.Adam(list(model.latent_encoder.parameters())+list(model.obs_decoder.parameters()),lr=lr,betas=(.95,.99))
  for step in range(1,201):
   if time.monotonic()-beg>=cap:exhausted=True;stop='wall_time_budget_reached_during_vae_pretraining';break
   tic=time.monotonic();preopt.zero_grad();mu,std=model.latent_encoder(all_data);sample=model._sampleGaussian(mu,std);recon=model.obs_decoder(sample);loss=MSELoss(all_data,recon);assert torch.isfinite(loss);loss.backward();preopt.step();train_s+=time.monotonic()-tic
   if step%20==0:history.append(dict(stage='vae_pretrain',step=step,loss=float(loss.detach())));save(stage='vae_pretrain',step=step,elapsed_seconds=time.monotonic()-beg)
  pretrain_done=step if not exhausted else step-1;optimizer=torch.optim.Adam(model.parameters(),lr=lr,betas=(.95,.99))
  if not exhausted:
   for step in range(1,1001):
    if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';break
    model.train();tic=time.monotonic();optimizer.zero_grad();recon,_,_,latent=model(data,tps,batch_size=32);encoded=[model.vaeReconstruct([each[np.random.choice(len(each),32,replace=len(each)<32)]])[0][0] for each in data];ot=SinkhornLoss(data,recon,blur=.05,scaling=.5,batch_size=200);dr=SinkhornLoss(encoded,latent,blur=.05,scaling=.5,batch_size=None);loss=ot+dr;assert torch.isfinite(loss);loss.backward();optimizer.step();train_s+=time.monotonic()-tic;steps+=1
    if step%50==0:
     model.eval();tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
     if vm is not None and vm<best:best=vm;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     history.append(dict(stage='dynamic',step=step,loss=float(loss.detach()),ot=float(ot.detach()),dynamic_reg=float(dr.detach()),validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(stage='dynamic',steps=steps,elapsed_seconds=time.monotonic()-beg)
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,steps=steps,pretrain_steps_completed=pretrain_done,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=False,latent_dim=50,encoder_hidden=None,decoder_hidden=decoder,drift_hidden=[50,50],ode_method='euler',latent_regularization_coefficient=1.,learning_rate=lr,batch_size=32,official_schedule='200 full-training VAE steps +10epochs*100 dynamic steps',source_sha256=sha(REPO/'optim/running.py'),native_model_sha256=sha(REPO/'model/dynamic_model.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,test_query_controls_used_for_hpo=False,validation_source='D065: validation donor day0 only; other datasets: first training stage',backend_note='Native CPU VAE/ODE/Sinkhorn with native CPU Gaussian generator; no new NPU equivalence claim')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=float);preds=[];labels=[];donors=[];tic=time.monotonic()
   if a.dataset=='D065':
    # Test donor identities are frozen metadata, never test RNA.
    old=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']=='scNODE' and x['dataset']==a.dataset);oldpred=read(Path(old['run_path'])/'predictions.npz');testdonors=sorted(set(oldpred['donors'].astype(str)))
    sources=[(d,q['x'][q['group'].astype(str)==d]) for d in testdonors]
   else:sources=[('',q['x'] if len(q['x']) else tr['x'][tr['label']==times[0]])]
   for donor,source in sources:
    ar=trajectory(source,requested);preds.extend(ar);labels.extend(requested);donors.extend([donor]*len(requested))
   arrays=dict(pred=np.asarray(preds),labels=np.asarray(labels),genes=tr['genes'])
   if a.dataset=='D065':arrays['donors']=np.asarray(donors,dtype=str)
   assert np.isfinite(arrays['pred']).all();np.savez_compressed(out/'predictions.npz',**arrays);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
