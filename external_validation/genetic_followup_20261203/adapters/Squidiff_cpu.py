"""Native full-width Squidiff, 1000 diffusion steps, official AdamW/EMA/annealing."""
import argparse,copy,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import numpy as np,torch
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/Squidiff/repo');sys.path.insert(0,str(REPO))
from Squidiff.MLPModel import MLPModel
from Squidiff.script_util import create_gaussian_diffusion
from Squidiff.nn import update_ema
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_Squidiff')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_trainclock_v3');out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='Squidiff',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);labels=tr['label'].astype(str);groups=tr['group'].astype(str);controls=np.flatnonzero(labels=='control');metadata=list(map(str,panel['roles']['test']['labels']))+list(map(str,panel['roles']['val']['labels']));atoms=sorted({g for s in set(labels)|set(metadata) for g in s.split('+') if g!='control'});pos={g:i for i,g in enumerate(atoms)}
  def encode(ls):
   v=np.zeros((len(ls),len(atoms)),np.float32)
   for i,s in enumerate(ls):
    for g in str(s).split('+'):
     if g!='control':v[i,pos[g]]=1
   return v
  def construct(device):return MLPModel(gene_size=len(tr['genes']),output_dim=len(tr['genes']),num_layers=3,use_encoder=True,use_drug_structure=True,drug_dimension=len(atoms),comb_num=2).to(device)
  diffusion=create_gaussian_diffusion(steps=1000,learn_sigma=False,noise_schedule='linear',use_kl=False,predict_xstart=False,rescale_timesteps=False,rescale_learned_sigmas=False,timestep_respacing='',use_encoder=True)
  torch.manual_seed(9823);cpu=construct('cpu');reference=construct(dev);reference.load_state_dict(cpu.state_dict());ids=np.random.default_rng(712).choice(len(labels),16,replace=False);x=torch.tensor(tr['x'][ids]);control=torch.tensor(tr['x'][controls[:16]]);dose=torch.tensor(encode(labels[ids]));t=torch.arange(16,dtype=torch.long)*61;noise=torch.randn_like(x);kw=dict(group=labels[ids],drug_dose=dose,control_feature=control)
  cl=diffusion.training_losses(cpu,x,t,model_kwargs=kw,noise=noise)['loss'].mean();nl=diffusion.training_losses(reference,x.to(dev),t.to(dev),model_kwargs={k:v.to(dev) if isinstance(v,torch.Tensor) else v for k,v in kw.items()},noise=noise.to(dev))['loss'].mean();cl.backward();nl.backward();errors=[];passes=True
  for p,q in zip(cpu.parameters(),reference.parameters()):
   if p.grad is not None:errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.02,atol=.005)
  parity=dict(backend='Two native CPU instances, no new NPU equivalence claim',status='NATIVE_SQUIDIFF_CPU_FULL_WIDTH_NOISE_LOSS_GRADIENT_PASS',loss_cpu=float(cl),loss_reference_cpu=float(nl),gradient_max_abs=max(errors),hidden_sizes=cpu.hidden_sizes,diffusion_steps=diffusion.num_timesteps)
  assert torch.allclose(cl,nl.cpu(),rtol=.01,atol=.005) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cl,nl;torch.manual_seed(a.seed);np.random.seed(a.seed);rng=np.random.default_rng(a.seed);model=construct(dev);ema=copy.deepcopy(model);ema.requires_grad_(False);lr=1e-4*[1,.5,2][a.candidate];opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.);beg=time.monotonic();cpu_beg=time.process_time();cap=budget_for_board(a.board);history=[];steps=0;best=float('inf');bad=0;train_s=0;val_s=0;stop='official_100000_steps';control_by_group={}
  for group in sorted(set(groups[labels!='control'])):
   candidates=controls[groups[controls]==group];control_by_group[group]=int(rng.choice(candidates if len(candidates) else controls))
  def predict(source,label):
   ema.eval();result=[]
   with torch.no_grad():
    for start in range(0,len(source),64):
     ar=torch.tensor(source[start:start+64],device=dev);condition=torch.tensor(encode([label]*len(ar)),device=dev);semantic=ema.encoder(ar,label=None,drug_dose=condition,control_feature=ar);p=diffusion.ddim_sample_loop(ema,shape=(len(ar),len(tr['genes'])),model_kwargs={'z_mod':semantic},device=torch.device(dev),clip_denoised=False);result.append(p.cpu().numpy())
   return np.vstack(result)
  def external_predict(source,label):return predict(source,label)
  def external_query_prediction(data, labels):
   # These native models act on independent cells. Batch rows for throughput;
   # their sampler and per-cell conditions are unchanged. State never uses this.
   source=np.tile(data['x'],(len(labels),1));condition=np.repeat(np.asarray(labels),len(data['x']))
   output=external_predict_labeled(source,condition)
   return output.reshape(len(labels),len(data['x']),len(tr['genes']))
  def external_predict_labeled(source,labels):
   ema.eval();result=[];limit=256 if next(ema.parameters()).device.type=='npu' else 64
   with torch.no_grad():
    for start in range(0,len(source),limit):
     ar=torch.tensor(source[start:start+limit],device=dev);condition=torch.tensor(encode(labels[start:start+limit]),device=dev)
     semantic=ema.encoder(ar,label=None,drug_dose=condition,control_feature=ar)
     p=diffusion.ddim_sample_loop(ema,shape=(len(ar),len(tr['genes'])),model_kwargs={'z_mod':semantic},device=torch.device(dev),clip_denoised=False);result.append(p.cpu().numpy())
   return np.vstack(result)
  def validate():
   model.eval();errors=[];cs=torch.get_rng_state()
   actual_device=next(model.parameters()).device
   ns=torch.npu.get_rng_state(actual_device) if actual_device.type=='npu' else None
   try:
    torch.manual_seed(77129)
    if ns is not None:torch.npu.manual_seed_all(77129)
    anchors=val['label']=='control';validation_labels=sorted(set(map(str,val['label']))-{'control'})
    anchor_data={'x':val['x'][anchors],'mouse':val['mouse'][anchors]}
    estimates=external_query_prediction(anchor_data,validation_labels)
    for animal in sorted(set(map(str,val['mouse']))):
     anchor=anchor_data['mouse']==animal;assert anchor.sum()==32
     for index,label in enumerate(validation_labels):
      truth=(val['mouse']==animal)&(val['label']==label)
      assert truth.sum()==32
      p=estimates[index,anchor]
      assert p.shape==anchor_data['x'][anchor].shape and np.isfinite(p).all()
      errors.append(float(np.mean((p.astype(np.float64).mean(0)-val['x'][truth].astype(np.float64).mean(0))**2)))
   finally:
    torch.set_rng_state(cs)
    if ns is not None:torch.npu.set_rng_state(ns,actual_device)
   assert len(errors)==16
   return float(np.mean(errors))
  save(status='NATIVE_TRAINING',precision='FP32',hidden_sizes=2048,time_embed_dim=2048,num_layers=3,diffusion_steps=1000,budget_cap_seconds=cap,learning_rate=lr,official_steps=100000,batch_size=64)
  for step in range(1,100001):
   if train_s>=cap:stop='synchronized_training_budget_reached';break
   model.train();tic=time.monotonic();ids=rng.choice(len(labels),64,replace=len(labels)<64);control_ids=np.asarray([int(rng.choice(controls)) if labels[i]=='control' else control_by_group[groups[i]] for i in ids]);x=torch.tensor(tr['x'][ids],device=dev);kw=dict(group=labels[ids],drug_dose=torch.tensor(encode(labels[ids]),device=dev),control_feature=torch.tensor(tr['x'][control_ids],device=dev));t=torch.randint(0,1000,(len(ids),),device=dev);loss=diffusion.training_losses(model,x,t,model_kwargs=kw)['loss'].mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();update_ema(ema.parameters(),model.parameters(),rate=.9999)
   # Exact native TrainLoop annealing order (after update, native zero-based step).
   for group in opt.param_groups:group['lr']=lr*(1-(step-1)/100000)
   # EMA helpers update parameters; copy native running-stat buffers for inference.
   for b,mb in zip(ema.buffers(),model.buffers()):b.copy_(mb)
   train_s+=time.monotonic()-tic;steps=step
   if step%1000==0:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(ema.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(step=step,loss=float(loss.detach()),validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=10000 and vm is not None and bad>=6:stop='predeclared_validation_plateau';break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');torch.save(ema.state_dict(),out/'last_ema_checkpoint.pt');record=dict(state,backend='Native CPU full-width Squidiff original stochastic diffusion/EMA/full1000-step DDIM, no algorithm replacement',steps=steps,budget_cap_seconds=cap,budget_clock_scope='Synchronous native CPU optimizer update seconds; validation separately measured and excluded from training cap',training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',hidden_sizes=2048,time_embed_dim=2048,num_layers=3,latent_dim=60,batch_size=64,learning_rate=lr,weight_decay=0.,ema_rate=.9999,reverse_sampler='Native full1000-step DDIM; accepted RNA-space clip_denoised=False, no posthoc clipping',validation_policy='All frozen validation truth cells and conditions; fixed first64 available validation or training controls for native generated validation samples. Full test query restored, no test-cell cap.',input_adapter='Same accepted gene-identity additive condition vectors into native condition interface; no chemical structure claim for genetic perturbations',control_pairing='Seeded training control per actual group; native synthetic unpaired input adapter',source_sha256=sha(REPO/'Squidiff/MLPModel.py'),diffusion_source_sha256=sha(REPO/'Squidiff/diffusion.py'),official_training_source_sha256=sha(REPO/'Squidiff/train_util.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False)
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():ema.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=str);tic=time.monotonic();prediction=external_query_prediction(q,requested);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=requested,genes=tr['genes'],query_control=q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
