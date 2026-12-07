"""Native scChronos default256 head/12-block temporal encoder; exact double OT on CPU."""
import argparse,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
import numpy as np,torch,torch_npu
# Native SDPA math backend preserves attention equations and avoids unsupported Ascend flash mask.
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
# Ascend SDPA dispatch ignores CUDA backend flags. Preserve actual native CPU SDPA
# and autograd transfers for attention only, without modifying masks or equations.
_native_sdpa = torch.nn.functional.scaled_dot_product_attention
def _native_sdpa_hybrid(query, key, value, *args, **kwargs):
 if query.device.type != 'npu':return _native_sdpa(query,key,value,*args,**kwargs)
 args=tuple(x.cpu() if isinstance(x,torch.Tensor) else x for x in args)
 kwargs={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()}
 return _native_sdpa(query.cpu(),key.cpu(),value.cpu(),*args,**kwargs).to(query.device)
torch.nn.functional.scaled_dot_product_attention = _native_sdpa_hybrid
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scChronos/repo');sys.path.insert(0,str(REPO))
from scchronos.data import make_gene_tokens
from scchronos.train_utils import sample_episode,build_eval_context
from scchronos.model import ScChronos
from scchronos.losses import weighted_ot,SamplesLoss
assert SamplesLoss is not None,'Native GeomLoss required; do not use fallback nearest-neighbor loss'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_scChronos')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='scChronos',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=a.card,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='npu:'+str(a.card);torch.npu.set_device(dev);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);days=tr['label'].astype(int);assert np.array_equal(days,tr['label']);train_days=sorted(np.unique(days).tolist());vocab={'<pad>':0,'<unk>':1,**{str(g):i+2 for i,g in enumerate(tr['genes'])}};tokens=make_gene_tokens(tr['x'],tr['genes'].tolist(),vocab,0,1,len(tr['genes']))[:3];task='remove_recovery' if a.dataset=='D027' else 'two_forecasting';mode='bidirectional' if a.dataset=='D027' else 'past'
  def construct(device):return ScChronos(vocab_size=len(vocab),pad_id=0,n_genes=len(tr['genes']),hidden_dim=256,pred_cells=128,encode_chunk_size=8).to(device)
  def objective(model,batch):
   losses=[]
   for i,t in enumerate(batch['target_day']):
    pred,*_=model(batch['context_idx'],batch['context_val'],batch['context_total'],batch['context_days'],t.reshape(1),mean_correction_scale=0.)
    # Native weighted_ot explicitly uses float64. Ascend910B has no native
    # double-precision path: CPU transfer retains the exact objective/gradients.
    losses.append(weighted_ot(pred[0].cpu(),batch['target_expr'][i].cpu(),batch['target_weight'][i].cpu(),.05))
   return torch.stack(losses).mean()
  torch.manual_seed(9823);cpu=construct('cpu')
  # Probe-only nonzero native decoder weights exercise temporal encoder gradients.
  with torch.no_grad():cpu.decoder[-1].weight.normal_(0,.01)
  npu=construct(dev);npu.load_state_dict(cpu.state_dict());cpu.eval();npu.eval();batch=sample_episode(tokens,tr['x'],days,task,train_days,mode,2,32,1,128,128,np.random.default_rng(9911),torch.device('cpu'),None,target_source='cells',context_source='cells')
  def move(v):
   if isinstance(v,torch.Tensor):return v.to(dev)
   if isinstance(v,list):return [move(x) for x in v]
   if isinstance(v,dict):return {k:move(x) for k,x in v.items()}
   return v
  cl=objective(cpu,batch);nl=objective(npu,move(batch));cl.backward();nl.backward();errors=[];passes=True
  for p,q in zip(cpu.parameters(),npu.parameters()):
   if p.grad is not None:errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.02,atol=.005)
  parity=dict(status='NATIVE_SCCHRONOS_ENCODER_HEAD_DOUBLE_OT_GRADIENT_PARITY_PASS',loss_cpu=float(cl),loss_hybrid=float(nl),gradient_max_abs=max(errors),encoder_blocks=len(cpu.encoder.blocks),head_hidden_dim=256,backend='NPU FP32 network plus exact native CPU float64 Sinkhorn,including autograd transfer; native double loss not downcast',probe_initialization='Only parity fixture decoder weights made nonzero to exercise encoder gradients; formal fits use untouched native initialization',pretraining='Official from-scratch branch; no pretrained encoder checkpoint supplied or claimed')
  assert torch.allclose(cl,nl,rtol=.01,atol=.01) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,npu,cl,nl;torch.npu.empty_cache();torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);np.random.seed(a.seed);rng=np.random.default_rng(a.seed);model=construct(dev);lr=2e-5*[1,.5,2][a.candidate];opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.03);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];steps=0;best=float('inf');bad=0;train_s=0;val_s=0;stop='official_default2000_steps';valq=read(panel['roles']['query']['path']) if a.dataset=='D065' and len(val['x']) else None
  def predict(target,source=None):
   model.eval();values,eval_days,eval_tokens=tr['x'],days,tokens
   if source is not None:
    keep=days!=min(train_days);values=np.vstack([tr['x'][keep],source]);eval_days=np.r_[days[keep],np.repeat(min(train_days),len(source))];eval_tokens=make_gene_tokens(values,tr['genes'].tolist(),vocab,0,1,len(tr['genes']))[:3]
   context=build_eval_context(eval_tokens,values,eval_days,task,train_days,int(target),mode,2,32,np.random.default_rng(77129),torch.device(dev),None,context_source='cells')
   with torch.no_grad():p,*_=model(context['context_idx'],context['context_val'],context['context_total'],context['context_days'],context['target_day'],mean_correction_scale=0.)
   return p[0].cpu().numpy()
  def validate():
   if not len(val['x']):return None
   errors=[]
   for t in sorted(set(val['label'])):
    donors=sorted(set(val['group'][val['label']==t].astype(str))) if a.dataset=='D065' else ['']
    for donor in donors:
     mask=val['label']==t
     if donor:mask&=val['group'].astype(str)==donor
     source=valq['x'][valq['group'].astype(str)==donor] if donor else None;p=predict(t,source);truth=val['x'][mask];errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors))
  save(status='NATIVE_TRAINING',precision='FP32 NPU network/native CPU SDPA/FP64 CPU OT',budget_cap_seconds=cap,learning_rate=lr,head_hidden_dim=256,encoder_blocks=12,context_cells=32,predicted_cells=128,official_steps=2000)
  for step in range(1,2001):
   if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';break
   model.train();tic=time.monotonic();opt.zero_grad(set_to_none=True);batch=sample_episode(tokens,tr['x'],days,task,train_days,mode,2,32,1,128,128,rng,torch.device(dev),None,target_source='cells',context_source='cells');loss=objective(model,batch);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();torch.npu.synchronize();train_s+=time.monotonic()-tic;steps=step
   if step%100==0:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(step=step,weighted_ot=float(loss.detach()),validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=1000 and vm is not None and bad>=8:stop='predeclared_validation_plateau';break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');(out/'gene_vocabulary.json').write_text(json.dumps(vocab,indent=2));record=dict(state,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',learning_rate=lr,weight_decay=.03,grad_clip=1.,head_hidden_dim=256,native_foundation='12 native128-wide temporal encoder blocks,from scratch,no pretrained foundation claim',context_len=2,context_cells=32,predicted_cells=128,task=task,context_mode=mode,training_loss='Exact native weighted_ot FP64 Sinkhorn; native default target_weight1,optional recon_weight0 and cell_recon_weight0. No mean-correction extrapolation added.',context_source='Native cells branch,all frozen RNA genes tokenized; source cohorts and D065 donor-day0 mapping retained',source_sha256=sha(REPO/'scchronos/model.py'),loss_source_sha256=sha(REPO/'scchronos/losses.py'),training_source_sha256=sha(REPO/'scripts/train_scchronos.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,test_query_controls_used_for_hpo=False,backend='Hybrid NPU FP32 neural operations and CPU FP64 native OT with exact gradient transfer,CPU cost included')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=float);preds=[];labels=[];donors=[];tic=time.monotonic()
   if a.dataset=='D065':
    old=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']=='scChronos' and x['dataset']==a.dataset);oldpred=read(Path(old['run_path'])/'predictions.npz');sources=[(d,q['x'][q['group'].astype(str)==d]) for d in sorted(set(oldpred['donors'].astype(str)))]
   else:sources=[('',None)]
   for donor,source in sources:
    for t in requested:preds.append(predict(t,source));labels.append(t);donors.append(donor)
   arrays=dict(pred=np.asarray(preds),labels=np.asarray(labels),genes=tr['genes'])
   if a.dataset=='D065':arrays['donors']=np.asarray(donors,dtype=str)
   assert np.isfinite(arrays['pred']).all();np.savez_compressed(out/'predictions.npz',**arrays);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=torch.npu.max_memory_allocated(dev));(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
