import os,sys
from pathlib import Path
if sys.version_info[:2]!=(3,11):
 _native_py='/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python'
 os.execv(_native_py,[_native_py,str(Path(__file__).resolve()),*sys.argv[1:]])
"""Actual native State training on Ascend; validation only, sealed test truth."""
import argparse,copy,datetime,hashlib,json,os,resource,time,traceback
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import numpy as np,torch,yaml
from state.tx.models.state_transition import StateTransitionPerturbationModel
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1]
SCRIPT_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',default='D029');ap.add_argument('--seed',type=int,default=44089);ap.add_argument('--candidate',type=int,default=0);ap.add_argument('--board',choices=['best','budget'],default='budget');ap.add_argument('--card',type=int,default=0);ap.add_argument('--phase',choices=['hpo','repeat'],default='hpo');ap.add_argument('--parity-only',action='store_true');a=ap.parse_args()
 out=F/'runs'/a.board/(a.dataset+'_State')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_lease_v2');out.mkdir(parents=True,exist_ok=True)
 if (out/'fit.json').exists():raise SystemExit('Completed trial is immutable; choose a new trial ID')
 lease,lease_lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK
 state=dict(cpu_resource_lease=lease,trial_version='lease_v2',status='INITIALIZING',dataset=a.dataset,model='State',seed=a.seed,candidate=a.candidate,board=a.board,pid=os.getpid(),card=None,phase=a.phase)
 def update(**x):state.update(x);(out/'status.json').write_text(json.dumps(state,indent=2))
 try:
  torch.set_num_threads(8);torch.manual_seed(a.seed);np.random.seed(a.seed);rng=np.random.default_rng(a.seed)
  device=torch.device('cpu')
  inv=json.loads((F/'sources/Panel_Inventory.json').read_text());panel=next(x for x in inv if x['dataset']==a.dataset)
  tr=load(panel['roles']['train']['path']);val=load(panel['roles']['val']['path']);q=load(panel['roles']['query']['path'])
  # Test RNA is deliberately never opened by this process.
  repo=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/State/repo');official=repo/'src/state/configs/model/state.yaml';training=repo/'src/state/configs/training/default.yaml'
  cfg=yaml.safe_load(official.read_text())['kwargs'];tcfg=yaml.safe_load(training.read_text());tcfg['lr']=float(tcfg['lr']);cfg=copy.deepcopy(cfg)
  cfg['transformer_backbone_kwargs']['max_position_embeddings']=cfg['cell_set_len'];cfg['transformer_backbone_kwargs']['hidden_size']=cfg['hidden_dim']
  # Official Llama backbone/loss/depth/width retained. Batch sets reduced for FP32 HBM.
  cfg.update(input_dim=len(tr['genes']),output_dim=len(tr['genes']),gene_dim=len(tr['genes']),output_space='gene',gene_names=tr['genes'].tolist(),embed_key=None,control_pert='control',lr=[tcfg['lr'],tcfg['lr']*.5,tcfg['lr']*2][a.candidate])
  vocabulary=sorted({g for label in tr['label'] if label!='control' for g in str(label).split('+')});pos={g:i for i,g in enumerate(vocabulary)};cfg['pert_dim']=len(vocabulary)
  controls=tr['x'][tr['label']=='control'];conditions=sorted(set(tr['label']));by={c:tr['x'][tr['label']==c] for c in conditions}
  def encode(label,n,dev):
   z=torch.zeros(len(vocabulary),device=dev)
   if label!='control':
    for g in str(label).split('+'):z[pos[g]]+=1
   return z.expand(n,-1)
  def batch_for(label,size,dev,gen):
   source=controls[gen.choice(len(controls),size,replace=len(controls)<size)];target=by[label][gen.choice(len(by[label]),size,replace=len(by[label])<size)]
   return dict(ctrl_cell_emb=torch.tensor(source,device=dev),pert_cell_emb=torch.tensor(target,device=dev),pert_emb=encode(label,size,dev),pert_name=[str(label)]*size)
  # Real RNA batch, same native class, same initial parameters: forward, loss and gradient parity.
  paritycfg=copy.deepcopy(cfg);paritycfg['cell_set_len']=32;paritycfg['transformer_backbone_kwargs']['max_position_embeddings']=32
  native=StateTransitionPerturbationModel(**paritycfg).eval();localrng=np.random.default_rng(77881);label=next(c for c in conditions if c!='control');cpu_batch=batch_for(label,32,'cpu',localrng)
  loss=native.training_step(cpu_batch,0);loss.backward();cpu_loss=float(loss.detach());cpu_grad=next(native.parameters()).grad.detach().clone();cpu_pred=native.predict_step({k:v for k,v in cpu_batch.items() if k!='pert_cell_emb'},0,padded=False)['preds'].detach().reshape(-1,len(tr['genes']))
  native.zero_grad();native.to(device);reference_cpu_batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cpu_batch.items()};reference_cpu_loss=native.training_step(reference_cpu_batch,0);reference_cpu_loss.backward();ngrad=next(native.parameters()).grad.detach().cpu();reference_cpu_pred=native.predict_step({k:v for k,v in reference_cpu_batch.items() if k!='pert_cell_emb'},0,padded=False)['preds'].detach().cpu().reshape(-1,len(tr['genes']))
  parity=dict(backend='Two native CPU evaluations; original32cell compatibility gate, no new NPU equivalence claim',cpu_loss=cpu_loss,reference_cpu_loss=float(reference_cpu_loss.detach().cpu()),prediction_max_abs=float((cpu_pred-reference_cpu_pred).abs().max()),gradient_max_abs=float((cpu_grad-ngrad).abs().max()),rtol=.003,atol=.003,native_source_sha256=sha(Path(__import__('inspect').getsourcefile(StateTransitionPerturbationModel))),native_official_config_sha256=sha(official),actual_parameter_device=str(next(native.parameters()).device),actual_loss_device=str(reference_cpu_loss.device),scope='Real32-cell compatibility probe; unchanged native768-width8-layer Llama, native distributional loss and gradient. Main training retains official512-cell sets.')
  assert np.isclose(cpu_loss,parity['reference_cpu_loss'],rtol=.003,atol=.003) and torch.allclose(cpu_pred,reference_cpu_pred,rtol=.003,atol=.003) and torch.allclose(cpu_grad,ngrad,rtol=.003,atol=.003),parity
  parity['status']='NATIVE_CPU_CPU_FORWARD_BACKWARD_PASS';(out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del native,loss,reference_cpu_loss
  if a.parity_only:update(status='PARITY_PASS');return
  torch.manual_seed(a.seed);model=StateTransitionPerturbationModel(**cfg).to(device);optimizer=model.configure_optimizers();assert isinstance(optimizer,torch.optim.Optimizer)
  set_size=cfg['cell_set_len'];sets_per_batch=4;max_steps=int(tcfg['max_steps']);cap=budget_for_board(a.board)
  minimum_steps=1000;val_interval=200;patience_checks=8;best=np.inf;stale=0;history=[];beg=time.monotonic();cpu_beg=time.process_time();train_seconds=0;validation_seconds=0
  update(status='NATIVE_TRAINING',configuration=cfg,step=0,official_source_config=str(official),cpu_threads=8,precision='FP32',budget_cap_seconds=cap,parameter_count=sum(p.numel() for p in model.parameters()))
  def predict(control,label):
   result=[]
   for start in range(0,len(control),set_size):
    ar=control[start:start+set_size];batch=dict(ctrl_cell_emb=torch.tensor(ar,device=device),pert_emb=encode(label,len(ar),device),pert_name=[str(label)]*len(ar))
    with torch.no_grad():p=model.predict_step(batch,0,padded=False)['preds'].reshape(-1,len(tr['genes']))
    result.append(p.detach().cpu().numpy())
   return np.vstack(result)
  def external_predict(source,label):return predict(source,label)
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
  stopped='max_steps';last_step=0
  for step in range(1,max_steps+1):
   if time.monotonic()-beg>=cap:stopped='wall_time_budget_reached';break
   model.train();tic=time.monotonic();selected=rng.choice(conditions,sets_per_batch);parts=[batch_for(c,set_size,device,rng) for c in selected]
   batch={k:torch.cat([x[k] for x in parts]) if k!='pert_name' else sum([x[k] for x in parts],[]) for k in parts[0]}
   optimizer.zero_grad();loss=model.training_step(batch,step);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(tcfg['gradient_clip_val']));optimizer.step();train_seconds+=time.monotonic()-tic;last_step=step
   if step==1 or step%20==0:
    entry=dict(step=step,training_loss=float(loss.detach().cpu()),elapsed=time.monotonic()-beg,peak_npu_allocated=int(0));history.append(entry);(out/'training_trace.json').write_text(json.dumps(history));update(step=step,last_training_loss=entry['training_loss'],elapsed_seconds=entry['elapsed'])
   if step%val_interval==0:
    tic=time.monotonic();vm=validate();validation_seconds+=time.monotonic()-tic
    if vm is not None:
     history.append(dict(step=step,validation_mean_rna_mse=vm))
     if vm<best-1e-6:best=vm;stale=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:stale+=1
     if step>=minimum_steps and stale>=patience_checks:stopped='validation_plateau';break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,backend='Native CPU official State768wide8layer Llama/distributional loss, full512cell sets and4sets per update',configuration=cfg,official_config=str(official),official_config_sha256=sha(official),official_training_config=str(training),official_training_config_sha256=sha(training),training_seconds=train_seconds,validation_seconds=validation_seconds,total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0,steps=last_step,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stopped,convergence_claim=stopped=='validation_plateau',training_seed=a.seed,sets_per_batch=sets_per_batch,history=history,test_expression_loaded=False,query_controls_used_for_hpo=False,scope='Native official State gene-input ST, not pretrained SE. Backend transport only; no core algorithm/loss replacement. HPO trial does not emit test predictions or test scores.')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();tic=time.monotonic();labels=np.asarray(panel['roles']['test']['labels'],dtype=str);outputs=external_query_prediction(q,labels);inference_seconds=time.monotonic()-tic
   assert all(np.isfinite(x).all() for x in outputs)
   np.savez_compressed(out/'predictions.npz',pred=np.asarray(outputs),labels=labels,genes=tr['genes'],query_control=q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse'])
   record.update(inference_seconds=inference_seconds,prediction_sha256=sha(out/'predictions.npz'),test_sha256=panel['roles']['test']['sha256'],query_sha256=panel['roles']['query']['sha256'])
  record['adapter_sha256']=SCRIPT_SHA;record['parameter_dtype']=str(next(model.parameters()).dtype)
  (out/'fit.json').write_text(json.dumps(record,indent=2));update(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',stop_reason=stopped,best_validation_mse=record['best_validation_mse'],steps=last_step)
 except Exception:
  update(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
