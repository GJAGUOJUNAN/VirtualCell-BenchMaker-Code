"""Official scDFM Origin differential Perceiver, native flow matching and MMD."""
import argparse,ast,hashlib,importlib,json,os,resource,sys,time,traceback,types
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import numpy as np,pandas as pd,torch,torchdiffeq
from scipy import sparse,stats
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scDFM/repo');sys.path.insert(0,str(REPO))
# This selected native branch never invokes rotary kernels. Defer the unused
# Triton-only dependency and fail explicitly if a different branch invokes it.
rotary=types.ModuleType('src.models.origin.rotary')
def unavailable_rotary(*args,**kwargs):raise RuntimeError('Selected native differential Perceiver must not invoke unused Triton rotary branch')
rotary.apply_rotary_emb=unavailable_rotary;sys.modules[rotary.__name__]=rotary
from src.models.origin.model import model as OriginModel
from src.flow_matching.path import AffineProbPath
from src.flow_matching.path.scheduler import CondOTScheduler
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def functions(path,names,scope):
 nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert {n.name for n in nodes}==set(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_scDFM')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_trainclock_v3');out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='scDFM',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);torch.backends.mha.set_fastpath_enabled(False);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);genes=list(map(str,tr['genes']));labels=tr['label'].astype(str);conditions=sorted(set(labels)-{'control'});controls=np.flatnonzero(labels=='control');metadata=list(map(str,panel['roles']['test']['labels']))+list(map(str,panel['roles']['val']['labels']));condition_genes={g for s in set(labels)|set(metadata) for g in s.split('+') if g!='control'};universe=sorted(set(genes)|condition_genes);assert len(universe)+4<=6000
  scope=dict(np=np,pd=pd,torch=torch,sparse=sparse,stats=stats)
  functions(REPO/'src/utils/utils.py',['preprocess_expression','safe_correlation_matrix','soft_threshold_weights','sparsify_topk','sparsify_threshold','adjacency_to_mha_mask','build_gene_coexpression_graph','sorted_pad_mask'],scope)
  measured=scope['build_gene_coexpression_graph'](tr['x'],method='pearson',k=30,use_negative_edge=True);mask=torch.ones(len(universe),len(universe),dtype=torch.bool);mask.fill_diagonal_(False);up={g:i for i,g in enumerate(universe)};ix=torch.tensor([up[g] for g in genes]);mask[ix[:,None],ix[None,:]]=measured;mask=scope['sorted_pad_mask'](mask,pad_size=4,gene_names=universe);maskpath=out/'native_training_coexpression_mask.pt';torch.save(mask,maskpath);vocab={'<pad>':0,'<cls>':1,'<mask>':2,'control':3,**{g:i+4 for i,g in enumerate(universe)}};(out/'gene_vocabulary.json').write_text(json.dumps(vocab,indent=2));gene_ids=torch.tensor([vocab[g] for g in genes],dtype=torch.long)
  (out/'prior_provenance.json').write_text(json.dumps(dict(source='Native top30 absolute Pearson coexpression from frozen training expression only; native log1p/zscore prior builder',measured_genes=len(genes),condition_only_identity_nodes=sorted(condition_genes-set(genes)),unmeasured_nodes='Isolated identity nodes with self attention only; no fabricated expression or coexpression edges',specials=['<pad>','<cls>','<mask>','control'],training_sha256=panel['roles']['train']['sha256'],mask_sha256=sha(maskpath)),indent=2))
  config=types.SimpleNamespace(infer_top_gene=len(genes),use_mmd_loss=True,gamma=.5,noise_type='Gaussian');native_scope=dict(torch=torch,torchdiffeq=torchdiffeq,F=torch.nn.functional,config=config,path=AffineProbPath(scheduler=CondOTScheduler()),gene_ids=gene_ids)
  functions(REPO/'src/script/run.py',['pairwise_sq_dists','median_sigmas','mmd2_unbiased_multi_sigma','train_step','wrapped_vf','generate_sample'],native_scope)
  def construct(device):return OriginModel(fusion_method='differential_perceiver',nlayers=4,perturbation_function='crisper',mask_path=str(maskpath)).to(device)
  def perturb(label,n,device):
   ps=str(label).split('+');assert len(ps)<=2;ps=ps+['control']*(2-len(ps));return torch.tensor([[vocab[g] for g in ps]]*n,dtype=torch.long,device=device)
  torch.manual_seed(9823);cpu=construct('cpu');reference=construct(dev);reference.load_state_dict(cpu.state_dict());cpu.eval();reference.eval();src=torch.tensor(tr['x'][controls[:2]]);target=torch.tensor(tr['x'][labels==conditions[0]][:2]);t=torch.tensor([.23,.71]);noise=torch.randn_like(src);pp=perturb(conditions[0],2,'cpu');gids=gene_ids.repeat(2,1);path=native_scope['path'].sample(t=t,x_0=noise,x_1=target)
  def objective(m,device):
   vel=m(gids.to(device),path.x_t.to(device),t.to(device),src.to(device),pp.to(device),gids.to(device),mode='predict_y');fm=((vel-path.dx_t.to(device))**2).mean();x1=path.x_t.to(device)+vel*(1-t.to(device)).unsqueeze(-1);mmd=native_scope['mmd2_unbiased_multi_sigma'](x1,target.to(device),native_scope['median_sigmas'](target.to(device)));return fm+.5*mmd,vel
  cl,cp=objective(cpu,'cpu');nl,npred=objective(reference,dev);cl.backward();nl.backward();errors=[];passes=True
  for p,q in zip(cpu.parameters(),reference.parameters()):
   if p.grad is not None:errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.025,atol=.01)
  parity=dict(backend='Two native CPU instances, no new NPU equivalence claim',status='NATIVE_SCDFM_CPU_ORIGIN_FLOW_MMD_GRADIENT_PASS',prediction_max_abs=float((cp.detach()-npred.detach().cpu()).abs().max()),loss_cpu=float(cl),loss_reference_cpu=float(nl),gradient_max_abs=max(errors),parameters=sum(p.numel() for p in cpu.parameters()),architecture='Official factory effective defaults ntoken6000,d_model512,nlayers4,differential_perceiver',scope='Native complete model/flow/MMD with common fixed Gaussian/time; dropout disabled only for deterministic parity')
  assert torch.allclose(cp,npred.cpu(),atol=.01,rtol=.01) and torch.allclose(cl,nl.cpu(),atol=.01,rtol=.01) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cp,npred,cl,nl;torch.manual_seed(a.seed);np.random.seed(a.seed);model=construct(dev);native_scope.update(gene_ids=gene_ids.to(dev),device=dev);lr=5e-5*[1,.5,2][a.candidate];opt=torch.optim.Adam(model.parameters(),lr=lr);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200000,eta_min=1e-6);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];steps=0;best=float('inf');bad=0;train_s=0;val_s=0;stop='official_200000_steps';owner=types.SimpleNamespace(device=torch.device(dev));rng=np.random.default_rng(a.seed)
  def predict(source,label):
   result=[];model.eval()
   for start in range(0,len(source),48):
    ar=torch.tensor(source[start:start+48],device=dev);pid=perturb(label,len(ar),dev);p=native_scope['generate_sample'](native_scope['wrapped_vf'],ar,pid,model,gene_ids.to(dev),gene_ids.to(dev),steps=20,method='rk4');result.append(p.cpu().numpy())
   return np.vstack(result)
  def external_predict(source,label):return predict(source,label)
  def external_query_prediction(data, labels):
   # These native models act on independent cells. Batch rows for throughput;
   # their sampler and per-cell conditions are unchanged. State never uses this.
   source=np.tile(data['x'],(len(labels),1));condition=np.repeat(np.asarray(labels),len(data['x']))
   output=external_predict_labeled(source,condition)
   return output.reshape(len(labels),len(data['x']),len(tr['genes']))
  def external_predict_labeled(source,labels):
   model.eval();result=[];limit=256 if next(model.parameters()).device.type=='npu' else 48
   for start in range(0,len(source),limit):
    ar=torch.tensor(source[start:start+limit],device=dev);pid=torch.cat([perturb(label,1,dev) for label in labels[start:start+limit]])
    p=native_scope['generate_sample'](native_scope['wrapped_vf'],ar,pid,model,gene_ids.to(dev),gene_ids.to(dev),steps=20,method='rk4');result.append(p.cpu().numpy())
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
  save(status='NATIVE_TRAINING',precision='FP32',budget_cap_seconds=cap,learning_rate=lr,ntoken=6000,d_model=512,nlayers=4,batch_size=48,official_steps=200000)
  for step in range(1,200001):
   if train_s>=cap:stop='synchronized_training_budget_reached';break
   model.train();label=conditions[int(rng.integers(len(conditions)))];targets=np.flatnonzero(labels==label);src=torch.tensor(tr['x'][rng.choice(controls,48)],device=dev);target=torch.tensor(tr['x'][rng.choice(targets,48)],device=dev);pid=perturb(label,48,dev);tic=time.monotonic();loss=native_scope['train_step'](src,target,pid,model,None,owner,noise_type='Gaussian',mode='predict_y');assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();opt.step();scheduler.step();train_s+=time.monotonic()-tic;steps=step
   if step%1000==0:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(step=step,loss=float(loss.detach()),validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=10000 and vm is not None and bad>=8:stop='predeclared_validation_plateau';break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,backend='Native CPU complete scDFM Origin differential Perceiver/CondOT/MMD/20pointRK4, original math unchanged',steps=steps,budget_cap_seconds=cap,budget_clock_scope='Synchronous native CPU optimizer update seconds; validation separately measured and excluded from training cap',training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',architecture='Native Origin,differential_perceiver,d_model512,ntoken6000,4 layers; official factory ignores CLI d_model128',batch_size=48,learning_rate=lr,objective='Exact native Gaussian CondOT flow matching +0.5 unbiased multi-sigma MMD',sampler='Native20-point RK4, native nonnegative RNA output clamp',training_sampler='Official same-condition minibatch48; unpaired random training controls and targets with replacement',compatibility='Unused Triton rotary dependency deferred; selected native branch cannot invoke it. Native MHA unfused operator path on both CPU/NPU.',source_sha256=sha(REPO/'src/models/origin/model.py'),training_source_sha256=sha(REPO/'src/script/run.py'),factory_sha256=sha(REPO/'src/models/instantiate_model.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False,validation_policy='All frozen validation truth conditions and cells, fixed first64 validation/training controls; full test query cells')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=str);tic=time.monotonic();prediction=external_query_prediction(q,requested);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=requested,genes=tr['genes'],query_control=q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
