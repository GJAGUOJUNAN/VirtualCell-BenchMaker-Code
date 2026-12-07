"""scVIDR native800/100 VAE and binary global-delta prediction; device-only scvi facade."""
import argparse,ast,collections,functools,hashlib,importlib.util,json,os,resource,time,traceback,types
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import anndata as ad,numpy as np,pandas as pd,scanpy as sc,torch
from scipy import sparse,stats
from torch import nn
from torch.distributions import Normal,kl_divergence as kl
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scVIDR/repo')
spec=importlib.util.spec_from_file_location('phase15_vidr_layers',REPO/'vidr/modules.py');layers=importlib.util.module_from_spec(spec);spec.loader.exec_module(layers)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def move_data(fn):
 @functools.wraps(fn)
 def call(self,*args,**kwargs):
  dev=next(self.parameters()).device
  return fn(self,*[v.to(dev) if isinstance(v,torch.Tensor) else v for v in args],**{k:v.to(dev) if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()})
 return call
def module(device,genes):
 tree=ast.parse((REPO/'vidr/vidr_model.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VIDRModel');cls.bases=[ast.Attribute(value=ast.Name(id='nn',ctx=ast.Load()),attr='Module',ctx=ast.Load())]
 def loss_record(loss,*args,**kwargs):return types.SimpleNamespace(loss=loss)
 scope=dict(torch=torch,nn=nn,np=np,Normal=Normal,kl=kl,VIDREncoder=layers.VIDREncoder,VIDRDecoder=layers.VIDRDecoder,auto_move_data=move_data,BaseModuleClass=nn.Module,LossRecorder=loss_record,_CONSTANTS=types.SimpleNamespace(X_KEY='X'),device=torch.device(device))
 exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(REPO/'vidr/vidr_model.py'),'exec'),scope)
 return scope['VIDRModel'](input_dim=genes,hidden_dim=800,latent_dim=100,n_hidden_layers=2,linear_decoder=False,kl_weight=5e-5,nca_loss=False).to(device)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_scVIDR')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='scVIDR',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='Native CPU FP32 capacity dispatch; unchanged native scVIDR CPU reference; no new NPU equivalence claim',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);treatments=sorted(set(map(str,tr['label']))-{'control'});assert set(treatments)=={'TCDD_0.1','TCDD_0.3','TCDD_1','TCDD_10','TCDD_30'} and set(map(str,panel['roles']['test']['labels']))==set(treatments);doses=[0.,.1,.3,1.,10.,30.];maximum_treatment='TCDD_30'
  torch.manual_seed(9823);cpu=module('cpu',len(tr['genes']));reference=module(dev,len(tr['genes']));reference.load_state_dict(cpu.state_dict());cpu.eval();reference.eval();x=torch.tensor(tr['x'][:32]);eps=torch.randn(32,100)
  def fixed_loss(m,device):
   mu,var,_=m.encoder(x.to(device));z=mu+eps.to(device)*var.sqrt();px=m.generative(z)['px'];return m.loss({'X':x.to(device)},{'qz_m':mu,'qz_v':var},{'px':px}).loss,px
  cl,cp=fixed_loss(cpu,'cpu');nl,npred=fixed_loss(reference,dev);cl.backward();nl.backward();errors=[];passes=True
  for p,q in zip(cpu.parameters(),reference.parameters()):
   if p.grad is not None:errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.02,atol=.01)
  parity=dict(status='NATIVE_SCVIDR_CPU_FIXED_LATENT_VAE_LOSS_GRADIENT_PASS',loss_cpu=float(cl),loss_reference_cpu=float(nl),prediction_max_abs=float((cp.detach()-npred.detach().cpu()).abs().max()),gradient_max_abs=max(errors),compatibility='Two actual CPU instances; no new NPU equivalence claim. Native neural class/method AST unchanged; nn.Module base and original auto-move-data semantics replace version-bound scvi orchestration only. Native loss scalar retained; common latent noise/dropout-off for deterministic gate.')
  assert torch.allclose(cp,npred.cpu(),atol=.005,rtol=.005) and torch.allclose(cl,nl.cpu(),atol=.01,rtol=.005) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cp,npred,cl,nl;torch.manual_seed(a.seed);np.random.seed(a.seed);model=module(dev,len(tr['genes']));x=torch.tensor(tr['x'],device=dev);lr=.001*[1,.5,2][a.candidate];opt=torch.optim.Adam(model.parameters(),lr=lr,eps=.01,weight_decay=1e-6);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();best=float('inf');bad=0;history=[];steps=0;train_s=0;val_s=0;stop='native_scvi_default_max400_epochs';exhausted=False
  data=ad.AnnData(tr['x'].copy(),obs=pd.DataFrame({'condition':tr['label'],'background':'pooled'},index=tr['cell_id']),var=pd.DataFrame(index=tr['genes']))
  scope=dict(np=np,numpy=np,pd=pd,sc=sc,torch=torch,sparse=sparse,stats=stats,AnnData=ad.AnnData,Counter=collections.Counter)
  utils_tree=ast.parse((REPO/'vidr/utils.py').read_text());sample=next(n for n in utils_tree.body if isinstance(n,ast.FunctionDef) and n.name=='random_sample');vclass=next(n for n in ast.parse((REPO/'vidr/vidr.py').read_text()).body if isinstance(n,ast.ClassDef) and n.name=='VIDR');predict=next(n for n in vclass.body if isinstance(n,ast.FunctionDef) and n.name=='predict');exec(compile(ast.Module(body=[sample,predict],type_ignores=[]),'native_vidr_binary_prediction','exec'),scope)
  def latent(adata):
   result=[]
   with torch.no_grad():
    for start in range(0,len(adata),128):result.append(model.inference(torch.tensor(np.asarray(adata.X[start:start+128]),dtype=torch.float32,device=dev))['qz_m'].cpu().numpy())
   return np.vstack(result)
  facade=types.SimpleNamespace(is_trained_=True,adata=data,module=model,get_latent_representation=latent,scvi_setup_dict_={'categorical_mappings':{'_scvi_labels':{'original_key':'background'},'_scvi_batch':{'original_key':'condition'}}})
  dose_step=next(n for n in ast.walk(predict) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='treat_pred_dict' for t in n.targets))
  assert isinstance(dose_step.value,ast.DictComp) and 'np.log1p(d)' in ast.unparse(dose_step)
  dose_code=compile(ast.Module(body=[dose_step],type_ignores=[]),'official_scvidr_continuous_dose_assignment','exec')
  def prediction(source):
   _,delta=scope['predict'](facade,ctrl_key='control',treat_key=maximum_treatment,cell_type_to_predict='pooled',regression=False,continuous=True,doses=doses);ar=ad.AnnData(source);z=latent(ar)
   dose_scope=dict(np=np,delta=delta,latent_cd=z,doses=doses);exec(dose_code,dose_scope)
   with torch.no_grad():p=np.asarray([model.generative(torch.tensor(dose_scope['treat_pred_dict'][float(s.split('_',1)[1])],dtype=torch.float32,device=dev))['px'].cpu().numpy() for s in treatments])
   return p
  def validate():
   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][tr['label']=='control'];cs=torch.get_rng_state();rs=np.random.get_state();torch.manual_seed(77129);np.random.seed(77129);p=prediction(source[:512]);torch.set_rng_state(cs);np.random.set_state(rs);return float(np.mean([np.mean((p[i].astype(np.float64).mean(0)-val['x'][val['label']==s].astype(np.float64).mean(0))**2) for i,s in enumerate(treatments)]))
  save(status='NATIVE_TRAINING',precision='FP32',hidden_dim=800,latent_dim=100,batch_size=128,learning_rate=lr,budget_cap_seconds=cap,max_epochs=400)
  for epoch in range(1,401):
   model.train();losses=[]
   for ids in torch.randperm(len(x),device=dev).split(128):
    if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';exhausted=True;break
    if len(ids)<2:continue
    tic=time.monotonic();opt.zero_grad();inf=model.inference(x[ids]);gen=model.generative(inf['z']);loss=model.loss({'X':x[ids]},inf,gen).loss;assert torch.isfinite(loss);loss.backward();opt.step();train_s+=time.monotonic()-tic;steps+=1;losses.append(float(loss.detach()))
   if epoch%10==0 or exhausted:
    model.eval();tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if epoch>=100 and vm is not None and bad>=8:stop='predeclared_validation_plateau';break
   if exhausted:break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,epochs=epoch,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',hidden_dim=800,latent_dim=100,n_hidden_layers=2,kl_weight=5e-5,linear_decoder=False,learning_rate=lr,batch_size=128,optimizer='Native scvi reference Adam,eps.01,weight_decay1e-6',variant='Native continuous-dose global-delta, regression=False, pooled hepatocyte background. Exact author predict() interpolation AST and actual mg/kg doses; held-out query latent cells. Same native balancing and posterior-mean latent arithmetic.',source_sha256=sha(REPO/'vidr/vidr_model.py'),layer_source_sha256=sha(REPO/'vidr/modules.py'),prediction_source_sha256=sha(REPO/'vidr/vidr.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False)
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();q=read(panel['roles']['query']['path']);tic=time.monotonic();p=prediction(q['x']);assert np.isfinite(p).all();np.savez_compressed(out/'predictions.npz',pred=p,labels=np.asarray(treatments),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
