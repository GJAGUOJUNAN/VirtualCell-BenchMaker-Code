"""Native full scPILOT800/100 EGD, separate optimizers, adaptive latent OT."""
import argparse,ast,hashlib,inspect,json,os,resource,sys,time,traceback,types,typing
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
from unittest.mock import patch
import anndata as ad,numpy as np,pandas as pd,scanpy as sc,torch,ot
from scipy import stats
from scipy.spatial.distance import cdist
from torch.utils.data import Dataset,DataLoader
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scPILOT/repo');sys.path.insert(0,str(REPO))
from scpilot.egd_network import EGD_network
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
scope=dict(torch=torch,np=np,pd=pd,sc=sc,ad=ad,ot=ot,stats=stats,cdist=cdist,os=os,inspect=inspect,AnnData=ad.AnnData,EGD_network=EGD_network,DataLoader=DataLoader,Dataset=Dataset,**{k:getattr(typing,k) for k in ['Optional','Literal','Union','Sequence','Callable']})
tree=ast.parse((REPO/'scpilot/ann_data_splitter.py').read_text());nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AnnDataset'];tree=ast.parse((REPO/'scpilot/egd_model.py').read_text());nodes += [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0);exec(compile(ast.fix_missing_locations(ast.Module(body=[future]+nodes,type_ignores=[])),'native_scpilot_model_without_lightning_frontend','exec'),scope);EGD_model=scope['EGD_model']
def place(m,dev):
 m.to_device(dev);m.device=torch.device(dev)
 for child in m.module.modules():
  if hasattr(child,'device'):child.device=torch.device(dev)
 return m
def gradients(model,loss):
 vae=list(model.z_encoder.parameters())+list(model.generator.parameters());dis=list(model.discriminator.parameters());vg=torch.autograd.grad(loss['VAE_loss'],vae,retain_graph=True,allow_unused=True);dg=torch.autograd.grad(loss['dl'],dis,allow_unused=True);return vae,vg,dis,dg
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_scPILOT')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='scPILOT',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='Native CPU FP32 EGD capacity dispatch; original CPU POT latent OT; no new NPU equivalence claim',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);treatments=sorted(set(map(str,tr['label']))-{'control'});assert len(treatments)==1 and set(map(str,panel['roles']['test']['labels']))==set(treatments)
  def anndata(d):return ad.AnnData(d['x'].copy(),obs=pd.DataFrame({'condition':d['label'],'context':d['group'].astype(str)},index=d['cell_id']),var=pd.DataFrame(index=d['genes']))
  data=anndata(tr)
  def construct(device):return place(EGD_model(data.copy(),n_latent=100,n_layers=2,n_hidden=800,dropout_rate=.2,use_discriminator=True),device)
  torch.manual_seed(9823);cpu=construct('cpu');reference=construct(dev);reference.module.load_state_dict(cpu.module.state_dict());cpu.module.eval();reference.module.eval();x=torch.tensor(tr['x'][:16]);native_rsample=torch.distributions.Normal.rsample
  def common_rsample(self,sample_shape=torch.Size()):return native_rsample(torch.distributions.Normal(self.loc.cpu(),self.scale.cpu()),sample_shape).to(self.loc.device)
  with patch.object(torch.distributions.Normal,'rsample',common_rsample):
   torch.manual_seed(9911);cl=cpu.module(x)[-1];cpars,cg,dpars,dg=gradients(cpu.module,cl);torch.manual_seed(9911);nl=reference.module(x.to(dev))[-1];npars,ng,ndpars,ndg=gradients(reference.module,nl)
  errors=[];passes=True
  for p,q in zip(list(cg)+list(dg),list(ng)+list(ndg)):
   if p is not None:errors.append(float((p-q.cpu()).abs().max()));passes=passes and torch.allclose(p,q.cpu(),rtol=.02,atol=.01)
  parity=dict(status='NATIVE_SCPILOT_CPU_FULL_EGD_TWO_OBJECTIVE_GRADIENT_PASS',vae_loss_cpu=float(cl['VAE_loss']),vae_loss_reference_cpu=float(nl['VAE_loss']),discriminator_loss_cpu=float(cl['dl']),discriminator_loss_reference_cpu=float(nl['dl']),gradient_max_abs=max(errors),scope='Two actual CPU instances; no new NPU equivalence claim. Native full EGD forward and losses, all encoder/generator and discriminator gradients, common latent noise/dropout-off for gate only')
  assert torch.allclose(cl['VAE_loss'],nl['VAE_loss'].cpu(),rtol=.01,atol=.01) and torch.allclose(cl['dl'],nl['dl'].cpu(),rtol=.01,atol=.005) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cl,nl,cg,dg,ng,ndg;torch.manual_seed(a.seed);np.random.seed(a.seed);model=construct(dev);vae=list(model.module.z_encoder.parameters())+list(model.module.generator.parameters());dis=list(model.module.discriminator.parameters());lr=.001*[1,.5,2][a.candidate];ov=torch.optim.Adam(vae,lr=lr,eps=.01,weight_decay=1e-6);od=torch.optim.Adam(dis,lr=lr,eps=.01,weight_decay=1e-6);x=torch.tensor(tr['x'],device=dev);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();best=float('inf');bad=0;history=[];steps=0;train_s=0;val_s=0;stop='official_default400_epochs';exhausted=False
  def prediction(source):
   query=anndata(source);model.module.eval();p,_=model.predict_new(cell_label_key='context',cond_key='condition',ctrl_key='control',stim_key=treatments[0],adata_to_predict=query,sub_key=None,cov_key=None,use_adaptive_weighting=True,use_leiden=False,use_latent_ot=True);assert set(p.obs_names)==set(query.obs_names);return np.asarray(p[query.obs_names].X)
  def validate():
   truth=val['x'][val['label']==treatments[0]]
   if not len(truth):return None
   mask=val['label']=='control';source={k:v[mask] if k in ['x','label','group','cell_id'] else v for k,v in val.items()}
   if not len(source['x']):
    mask=tr['label']=='control';source={k:v[mask] if k in ['x','label','group','cell_id'] else v for k,v in tr.items()}
   cs=torch.get_rng_state();rs=np.random.get_state();torch.manual_seed(77129);np.random.seed(77129);p=prediction(source);torch.set_rng_state(cs);np.random.set_state(rs);return float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2))
  save(status='NATIVE_TRAINING',precision='FP32',hidden_dim=800,latent_dim=100,batch_size=32,learning_rate=lr,budget_cap_seconds=cap,max_epochs=400,use_discriminator=True)
  for epoch in range(1,401):
   model.module.train();losses=[]
   for ids in torch.randperm(len(x),device=dev).split(32):
    if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';exhausted=True;break
    if len(ids)<2:continue
    tic=time.monotonic();loss=model.module(x[ids])[-1];assert torch.isfinite(loss['VAE_loss']) and torch.isfinite(loss['dl']);ov.zero_grad(set_to_none=True);od.zero_grad(set_to_none=True);vp,vg,dp,dg=gradients(model.module,loss)
    for p,g in zip(vp,vg):p.grad=g
    for p,g in zip(dp,dg):p.grad=g
    ov.step();od.step();train_s+=time.monotonic()-tic;steps+=1;losses.append(float(loss['VAE_loss'].detach()))
   if epoch%10==0 or exhausted:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.module.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(epoch=epoch,vae_loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if epoch>=100 and vm is not None and bad>=8:stop='predeclared_validation_plateau';break
   if exhausted:break
  torch.save(model.module.state_dict(),out/'last_checkpoint.pt');record=dict(state,epochs=epoch,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',hidden_dim=800,latent_dim=100,n_layers=2,batch_size=32,learning_rate=lr,use_discriminator=True,optimizer='Native encoder+generator Adam and separate discriminator Adam,eps.01,weight_decay1e-6',graph_lifetime_compatibility='Compute the two native gradients on their disjoint native optimizer parameter sets before stepping either optimizer. This retains the original same-forward objectives and intended parameter gradients while avoiding a second backward through freed/modified tensors. No loss term removed or changed.',prediction='Native predict_new,adaptive weighting and latent OT,actual source context labels,use_leiden=False as accepted RNA endpoint branch',source_sha256=sha(REPO/'scpilot/egd_network.py'),training_plan_sha256=sha(REPO/'scpilot/egd_training_plan.py'),prediction_source_sha256=sha(REPO/'scpilot/egd_model.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False,backend='Native CPU full EGD; original CPU POT solve in native latent OT inference; no new NPU equivalence claim')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.module.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);tic=time.monotonic();p=prediction(q);assert np.isfinite(p).all();np.savez_compressed(out/'predictions.npz',pred=p[None],labels=np.asarray(treatments),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
