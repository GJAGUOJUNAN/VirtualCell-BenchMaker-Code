import os,sys
from pathlib import Path
if sys.version_info[:2]!=(3,11):
 _native_py='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python'
 os.execv(_native_py,[_native_py,str(Path(__file__).resolve()),*sys.argv[1:]])
"""Native GPerturb Gaussian likelihood/decoder, official example capacity, Ascend port."""
import argparse,contextlib,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
from unittest.mock import patch
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import numpy as np,torch
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/GPerturb/repo');sys.path.insert(0,str(REPO))
from GPerturb import GPerturb_Gaussian,Gaussian_estimates
SCRIPT_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',default='D029');ap.add_argument('--candidate',type=int,default=0);ap.add_argument('--seed',type=int,default=44089);ap.add_argument('--board',choices=['best','budget'],default='budget');ap.add_argument('--card',type=int,default=7);ap.add_argument('--phase',choices=['hpo','repeat'],default='hpo');a=ap.parse_args()
 out=F/'runs'/a.board/(a.dataset+'_GPerturb')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_lease_v2');out.mkdir(parents=True,exist_ok=True)
 if (out/'fit.json').exists():raise SystemExit('Completed fit immutable')
 lease,lease_lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK
 state=dict(cpu_resource_lease=lease,trial_version='lease_v2',model='GPerturb',dataset=a.dataset,seed=a.seed,candidate=a.candidate,board=a.board,pid=os.getpid(),card=None,phase=a.phase)
 def save(**kw):state.update(kw);(out/'status.json').write_text(json.dumps(state,indent=2))
 try:
  torch.set_num_threads(8);torch.manual_seed(a.seed);np.random.seed(a.seed);device=torch.device('cpu')
  panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);query=read(panel['roles']['query']['path'])
  genes=sorted({g for label in tr['label'] if label!='control' for g in str(label).split('+')});pos={g:i for i,g in enumerate(genes)}
  def encode(labels,dev):
   z=torch.zeros((len(labels),len(genes)),device=dev)
   for i,label in enumerate(labels):
    if label!='control':
     for g in str(label).split('+'):z[i,pos[g]]=1
   return z
  cfg=dict(conditioner_dim=len(genes),output_dim=len(tr['genes']),base_dim=0,data_size=len(tr['x']),hidden_node=1000,hidden_layer_1=4,hidden_layer_2=4)
  def construct(dev):return GPerturb_Gaussian(**cfg,tau=torch.tensor(1.,device=dev)).to(dev)
  # Test-only common random numbers: native stochastic likelihood unchanged in formal training.
  @contextlib.contextmanager
  def common_noise():
   gen=torch.Generator(device='cpu').manual_seed(9876)
   def normal(x,*args,**kw):return torch.randn(x.shape,generator=gen,dtype=x.dtype,device='cpu').to(x.device)
   def gumbel(logits,tau=1,hard=False,eps=1e-10,dim=-1):
    assert not hard;noise=-torch.empty(logits.shape,device='cpu',dtype=logits.dtype).exponential_(generator=gen).log();return torch.nn.functional.softmax((logits+noise.to(logits.device))/tau,dim)
   with patch('torch.randn_like',normal),patch('torch.nn.functional.gumbel_softmax',gumbel):yield
  probe=construct('cpu');x=torch.tensor(tr['x'][:32]);c=encode(tr['label'][:32],'cpu')
  with common_noise():loss=probe.normal_loss(x,c,None,1.,.1,1.,.1,1.,.1)
  loss.backward();cpu_loss=float(loss.detach());cpu_grad=next(probe.parameters()).grad.clone();cpu_output=[z.detach().clone() for z in probe(c)];probe.zero_grad();probe.to(device);probe.tau=probe.tau.to(device)
  with common_noise():nloss=probe.normal_loss(x.to(device),c.to(device),None,1.,.1,1.,.1,1.,.1)
  nloss.backward();noutput=[z.detach().cpu() for z in probe(c.to(device))];ngrad=next(probe.parameters()).grad.detach().cpu()
  parity=dict(backend='Two native CPU evaluations with original common-noise gate; no new NPU equivalence claim',cpu_loss=cpu_loss,reference_cpu_loss=float(nloss.detach().cpu()),max_forward_abs=max(float((u-v).abs().max()) for u,v in zip(cpu_output,noutput)),max_gradient_abs=float((cpu_grad-ngrad).abs().max()),parameter_device=str(next(probe.parameters()).device),native_source_sha256=sha(REPO/'GPerturb/GPerturb_model.py'),randomness='Test-only common Gaussian/Gumbel noise, distribution and native likelihood equation retained. Formal training uses native random operators.',tolerance=dict(rtol=.003,atol=.003))
  assert np.isclose(cpu_loss,parity['reference_cpu_loss'],rtol=.003,atol=.003) and all(torch.allclose(u,v,rtol=.003,atol=.003) for u,v in zip(cpu_output,noutput)) and torch.allclose(cpu_grad,ngrad,rtol=.003,atol=.003),parity
  parity['status']='NATIVE_CPU_CPU_FORWARD_LOSS_GRADIENT_PASS';(out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del probe,loss,nloss
  torch.manual_seed(a.seed);model=construct(device);learning_rate=[1e-3,5e-4,2e-3][a.candidate];optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate);x=torch.tensor(tr['x'],device=device);c=encode(tr['label'],device)
  batch_size=100;max_epochs=300;minimum_epochs=50;patience_checks=10;cap=budget_for_board(a.board);best=float('inf');stale=0;history=[];steps=0;beg=time.monotonic();cpu_beg=time.process_time();train_s=0;validation_s=0;stop='official_300_epochs';epoch=0
  def predicted(labels,anchor):
   with torch.no_grad():result=Gaussian_estimates(model,torch.zeros((len(labels),len(tr['genes'])),device=device),encode(labels,device),None)
   return result['pert_effect']+anchor
  def external_predict(source,label):return predicted([label],np.zeros(len(tr['genes']),dtype=np.float32))[0]+source
  def external_query_prediction(data, labels):
   result=[]
   for label in labels:
    prediction=np.empty_like(data['x'],dtype=np.float32)
    for animal in sorted(set(map(str,data['mouse']))):
     mask=data['mouse']==animal
     prediction[mask]=external_predict(data['x'][mask],label)
    result.append(prediction)
   return np.asarray(result)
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
  save(status='NATIVE_TRAINING',configuration=cfg,learning_rate=learning_rate,precision='FP32',cpu_threads=8,budget_cap_seconds=cap,epoch=0)
  exhausted=False
  for epoch in range(1,max_epochs+1):
   model.train();losses=[]
   for ids in torch.randperm(len(x),device=device).split(batch_size):
    if time.monotonic()-beg>=cap:exhausted=True;stop='wall_time_budget_reached';break
    tic=time.monotonic();optimizer.zero_grad();loss=model.normal_loss(x[ids],c[ids],None,1.,.1,1.,.1,1.,.1);assert torch.isfinite(loss);loss.backward();optimizer.step();train_s+=time.monotonic()-tic;steps+=1;losses.append(float(loss.detach().cpu()))
   if losses:history.append(dict(epoch=epoch,steps=steps,loss=float(np.mean(losses)),elapsed=time.monotonic()-beg));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg,last_training_loss=float(np.mean(losses)))
   if exhausted:break
   if epoch%5==0:
    model.eval();tic=time.monotonic();metric=validate();validation_s+=time.monotonic()-tic
    if metric is not None:
     history.append(dict(epoch=epoch,validation_mean_rna_mse=metric))
     if metric<best-1e-6:best=metric;stale=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:stale+=1
     if epoch>=minimum_epochs and stale>=patience_checks:stop='validation_plateau';break
   (out/'training_trace.json').write_text(json.dumps(history,indent=2))
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,backend='Native CPU official GPerturb Gaussian likelihood and Gaussian_estimates, exact original stochastic training branch',steps=steps,epochs=epoch,history=history,training_seconds=train_s,validation_seconds=validation_s,total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='validation_plateau',official_source=str(REPO/'simulations/BSAPR_LUHMES_train.py'),official_source_sha256=sha(REPO/'simulations/BSAPR_LUHMES_train.py'),adapter_sha256=SCRIPT_SHA,native_source_sha256=sha(REPO/'GPerturb/GPerturb_model.py'),test_expression_loaded=False,scope='Native Gaussian likelihood and Gaussian_estimates; official1000-wide4-layer example capacity,300epochs. Frozen no-cell-covariate branch retained; native perturbation effect anchored to allowed query control as in historical accepted adapter.')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();tic=time.monotonic();labels=np.asarray(panel['roles']['test']['labels'],dtype=str);prediction=external_query_prediction(query,labels);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=labels,genes=tr['genes'],query_control=query['x'],query_cell_id=query['cell_id'],query_mouse=query['mouse']);record.update(inference_seconds=time.monotonic()-tic,prediction_sha256=sha(out/'predictions.npz'))
  (out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'],stop_reason=stop)
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
