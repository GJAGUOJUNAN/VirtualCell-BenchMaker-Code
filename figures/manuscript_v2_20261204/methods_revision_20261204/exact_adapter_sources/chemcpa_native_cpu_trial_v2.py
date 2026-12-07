"""Exact chemCPA native Lightning method bodies with device-neutral optimizer facade."""
import argparse,ast,hashlib,importlib.util,json,os,resource,time,traceback,types
from pathlib import Path
import numpy as np,torch
from torch import nn
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/chemCPA/repo')
spec=importlib.util.spec_from_file_location('phase15_native_chemcpa',REPO/'chemCPA/model.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native);ComPert=native.ComPert
class CountedOptimizer:
 def __init__(self,opt,owner):self.opt=opt;self.owner=owner
 @property
 def param_groups(self):return self.opt.param_groups
 def zero_grad(self,*args,**kwargs):return self.opt.zero_grad(*args,**kwargs)
 def step(self,*args,**kwargs):
  result=self.opt.step(*args,**kwargs);self.owner.global_step+=1;return result
class Facade(nn.Module):
 def __init__(self,model):
  super().__init__();self.model=model;self.global_step=0;self.trainer=types.SimpleNamespace(is_last_batch=False);self.stats={};configured=self.configure_optimizers();self._optimizers=[CountedOptimizer(x['optimizer'],self) for x in configured];self._schedulers=[x['lr_scheduler']['scheduler'] for x in configured]
 @property
 def device(self):return next(self.model.parameters()).device
 def optimizers(self):return self._optimizers
 def lr_schedulers(self):return self._schedulers
 def manual_backward(self,loss):loss.backward()
 def clip_gradients(self,optimizer,gradient_clip_val,gradient_clip_algorithm):
  assert gradient_clip_algorithm=='norm';torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']],gradient_clip_val)
 def log(self,key,value,*args,**kwargs):self.stats[key]=float(value.detach())
tree=ast.parse((REPO/'chemCPA/lightning_module.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ChemCPA');nodes=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['forward','training_step','configure_optimizers']];scope=dict(torch=torch,F=torch.nn.functional);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(REPO/'chemCPA/lightning_module.py'),'exec'),scope)
for name in ['forward','training_step','configure_optimizers']:setattr(Facade,name,scope[name])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_chemCPA')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_initseed_v2');out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='chemCPA',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='native CPU fallback after unchanged NPU parity failed',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);requested=list(map(str,panel['roles']['test']['labels']));names=['dacinostat','dasatinib','panobinostat'] if a.dataset=='D007' else ['lps4' if a.dataset=='D015' else 'quinestrol' if a.dataset=='D054' else 'panobinostat' if a.dataset=='D012' else 'belinostat'];descriptor=None;asset=None
  if a.dataset!='D015':
   asset=R/('additional_data/D054/quinestrol_embedding.npz' if a.dataset=='D054' else 'chemical_assets/matched_drug_embeddings.npz');z=read(asset);available={k.lower():v for k,v in z.items()};descriptor=np.stack([available[n] for n in names]);assert np.isfinite(descriptor).all()
  def encode(labels,device):
   matrix=np.zeros((len(labels),len(names)),np.float32)
   for i,label in enumerate(labels):
    if label=='control':continue
    atoms=str(label).lower().split('+') if a.dataset=='D007' else names
    for atom in atoms:matrix[i,names.index(atom)]+=1
   return torch.tensor(matrix,device=device)
  def construct(device):
   hp=dict(ComPert.defaults());factor=[1.,.5,2.][a.candidate]
   for key in ['autoencoder_lr','adversary_lr','dosers_lr']:hp[key]*=factor
   embedding=None if descriptor is None else nn.Embedding.from_pretrained(torch.tensor(descriptor),freeze=True);torch.manual_seed(a.seed);np.random.seed(a.seed);m=ComPert(len(tr['genes']),len(names),[1],device=device,drug_embeddings=embedding,seed=a.seed,hparams=hp);return Facade(m.to(device))
  cpu=construct('cpu');npu=construct(dev);npu.model.load_state_dict(cpu.model.state_dict());x=torch.tensor(tr['x'][:32]);d=encode(tr['label'][:32],'cpu');batch=(x,d,torch.empty(len(x),0),torch.ones(len(x),1));nb=tuple(v.to(dev) for v in batch)
  for step in range(4):cpu.training_step(batch,step);npu.training_step(nb,step)
  cpu.eval();npu.eval();maximum=max(float((p.detach().cpu()-npu.model.state_dict()[name].detach().cpu()).abs().max()) for name,p in cpu.model.state_dict().items() if p.dtype.is_floating_point);parity=dict(backend_scope='Both comparison instances run native CPU; no NPU parity claim',status='NATIVE_CHEMCPA_FOUR_ALTERNATING_SECOND_ORDER_UPDATES_PARITY_PASS',parameter_max_abs=maximum,cpu_stats=cpu.stats,npu_stats=npu.stats,cpu_global_optimizer_steps=cpu.global_step,npu_global_optimizer_steps=npu.global_step,native_hparams=cpu.model.hparams,orchestration='Exact native forward/training_step/configure_optimizers bodies. Lightning manual optimizer-step counter increases1 for adversary and2 for AE+doser,unchanged schedule.')
  assert maximum<.01 and cpu.global_step==npu.global_step and np.isclose(cpu.stats['reconstruction_loss'],npu.stats['reconstruction_loss'],atol=.01,rtol=.01),parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,npu;None;module=construct(dev);model=module.model;initialization_sha=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest();torch.manual_seed(a.seed);None;np.random.seed(a.seed);x=torch.tensor(tr['x'],device=dev);d=encode(tr['label'],dev);cov=torch.ones(len(x),1,device=dev);degs=torch.empty(len(x),0,device=dev);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];best=float('inf');bad=0;steps=0;train_s=0;val_s=0;stop='official_reference201_epochs';exhausted=False
  def predict(source,label):
   result=[]
   with torch.no_grad():
    for start in range(0,len(source),256):
     ar=source[start:start+256];p=model.predict(torch.tensor(ar,device=dev),drugs=encode([label]*len(ar),dev),covariates=[torch.ones(len(ar),1,device=dev)])[0][:,:len(tr['genes'])];result.append(p.cpu().numpy())
   return np.vstack(result)
  def validate():
   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][tr['label']=='control'];errors=[]
   for label in sorted(set(map(str,val['label']))-{'control'}):
    p=predict(source[:512],label);truth=val['x'][val['label']==label];errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors)) if errors else None
  save(status='NATIVE_TRAINING',precision='FP32 native CPU',budget_cap_seconds=cap,hparams=model.hparams,official_epochs=201)
  for epoch in range(1,202):
   module.train();ids=torch.randperm(len(x),device=dev);batches=[v for v in ids.split(128) if len(v)==128];assert batches;losses=[]
   for i,ix in enumerate(batches):
    if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';exhausted=True;break
    tic=time.monotonic();module.trainer.is_last_batch=i==len(batches)-1;module.training_step((x[ix],d[ix],degs[ix],cov[ix]),i);assert all(np.isfinite(v) for v in module.stats.values());None;train_s+=time.monotonic()-tic;steps+=1;losses.append(module.stats['reconstruction_loss'])
   if epoch%10==0 or exhausted or epoch==201:
    module.eval();tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,optimizer_steps=module.global_step,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if epoch>=100 and vm is not None and bad>=8:stop='predeclared_validation_plateau';break
   if exhausted:break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,initialization_seed=a.seed,initialization_state_sha256=initialization_sha,trial_version='initseed_v2',epochs=epoch,steps=steps,optimizer_steps=module.global_step,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',hparams=model.hparams,official_epochs=201,source_sha256=sha(REPO/'chemCPA/model.py'),training_source_sha256=sha(REPO/'chemCPA/lightning_module.py'),adapter_sha256=SCRIPT_SHA,descriptor_asset_sha256=sha(asset) if asset else None,condition_scope='Native initialized LPS identity embedding and trainable native embedding encoder; unchanged optimizer parameter selection,no chemical structure claimed' if a.dataset=='D015' else 'Frozen accepted native RDKit descriptors,actual drug identities and additive combination encoding',native_optimizer_counter='Lightning manual-step semantics exactly retained; adversary1 step,AE+doser2 steps; native StepLR45/gamma.9',test_expression_loaded=False,query_controls_used_for_hpo=False)
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();q=read(panel['roles']['query']['path']);tic=time.monotonic();prediction=np.asarray([predict(q['x'],s) for s in requested]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=np.asarray(requested),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
