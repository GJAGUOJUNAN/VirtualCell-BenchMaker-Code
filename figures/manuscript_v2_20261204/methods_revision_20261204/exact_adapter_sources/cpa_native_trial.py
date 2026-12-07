"""Native CPA alternating adversarial optimization,official defaults,Ascend parity gate."""
import argparse,hashlib,importlib.util,json,os,resource,time,traceback
from pathlib import Path
import numpy as np,torch
import torch_npu
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/CPA/repo');SOURCE=REPO/'cpa/model.py';spec=importlib.util.spec_from_file_location('phase15_native_cpa',SOURCE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);CPA=module.CPA
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--candidate',type=int,default=0);ap.add_argument('--seed',type=int,default=44089);ap.add_argument('--board',choices=['best','budget'],default='budget');ap.add_argument('--phase',choices=['hpo','repeat'],default='hpo');ap.add_argument('--card',type=int,required=True);a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_CPA')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
 if (out/'fit.json').exists():raise SystemExit('Completed fit immutable')
 lease,cpu_lock=acquire_cpu_block(8);state=dict(model='CPA',dataset=a.dataset,seed=a.seed,candidate=a.candidate,board=a.board,pid=os.getpid(),card=a.card,phase=a.phase,cpu_resource_lease=lease)
 def save(**kw):state.update(kw);temp=out/'status.json.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);device=torch.device('npu:'+str(a.card));torch.npu.set_device(device);torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);np.random.seed(a.seed)
  panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);query=read(panel['roles']['query']['path']);symbols=sorted({v for label in tr['label'] if label!='control' for v in str(label).lower().split('+')});pos={v:i for i,v in enumerate(symbols)}
  def encode(labels,dev):
   ar=np.zeros((len(labels),len(symbols)),np.float32)
   for i,label in enumerate(labels):
    if label!='control':
     for s in str(label).lower().split('+'):ar[i,pos[s]]+=1
   return torch.tensor(ar,device=dev)
  factor=[1.,.5,2.][a.candidate];hparams=dict(autoencoder_lr=3e-4*factor,adversary_lr=3e-4*factor,dosers_lr=4e-3*factor)
  def construct(dev):return CPA(len(tr['genes']),len(symbols),[1],device=str(dev),seed=a.seed,patience=20,loss_ae='gauss',doser_type='sigm',hparams=hparams)
  torch.manual_seed(9823);cpu=construct('cpu');torch.manual_seed(9823);npu=construct(device);rng=np.random.default_rng(762);ids=rng.choice(len(tr['x']),32,replace=False);cx=torch.tensor(tr['x'][ids]);cd=encode(tr['label'][ids],'cpu');cov=torch.ones(len(cx),1);errors=[]
  for step in range(4):
   cpu.train();npu.train();cs=cpu.update(cx,cd,[cov]);ns=npu.update(cx.to(device),cd.to(device),[cov.to(device)]);errors.append(max(abs(float(cs[k])-float(ns[k])) for k in cs))
  cpu.eval();npu.eval()
  with torch.no_grad():cp=cpu.predict(cx,cd,[cov]);npred=npu.predict(cx.to(device),cd.to(device),[cov.to(device)]).cpu()
  difference=max(float((p.detach().cpu()-npu.state_dict()[name].detach().cpu()).abs().max()) for name,p in cpu.state_dict().items() if p.dtype.is_floating_point)
  parity=dict(status='NATIVE_CPA_CPU_NPU_ALTERNATING_UPDATE_PARITY_PASS',four_update_stat_max_errors=errors,max_parameter_abs=difference,max_prediction_abs=float((cp-npred).abs().max()),source_sha256=sha(SOURCE),native_steps='4 actual native update calls,covering autoencoder/doser and adversarial second-order gradient penalties',parameter_device=str(next(npu.parameters()).device))
  assert torch.allclose(cp,npred,rtol=.005,atol=.005) and difference<.005,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,npu;torch.npu.empty_cache();torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);model=construct(device);x=torch.tensor(tr['x'],device=device);doses=encode(tr['label'],device);cov=torch.ones((len(x),1),device=device);batch_size=model.hparams['batch_size'];cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();best=np.inf;history=[];train_s=0;validation_s=0;steps=0;stopped='official_2000_epochs';vm=None
  def predict(controls,label):
   predictions=[]
   for start in range(0,len(controls),256):
    ar=controls[start:start+256]
    with torch.no_grad():p=model.predict(torch.tensor(ar,device=device),encode([label]*len(ar),device),[torch.ones((len(ar),1),device=device)])[:,:len(tr['genes'])]
    predictions.append(p.cpu().numpy())
   return np.vstack(predictions)
  def validate():
   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][tr['label']=='control'];source=source[:512];metrics=[]
   for label in sorted(set(val['label'])):
    if label=='control' or any(s not in pos for s in str(label).lower().split('+')):continue
    p=predict(source,label);truth=val['x'][val['label']==label];metrics.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(metrics)) if metrics else None
  save(status='NATIVE_TRAINING',precision='FP32',configuration=model.hparams,budget_cap_seconds=cap,cpu_threads=8)
  exhausted=False
  for epoch in range(1,2001):
   model.train();losses=[]
   for ids in torch.randperm(len(x),device=device).split(batch_size):
    if time.monotonic()-beg>=cap:exhausted=True;stopped='wall_time_budget_reached';break
    if len(ids)<2:continue
    tic=time.monotonic();stats=model.update(x[ids],doses[ids],[cov[ids]]);value=float(stats['loss_reconstruction']);assert np.isfinite(value);losses.append(value);steps+=1;torch.npu.synchronize();train_s+=time.monotonic()-tic
   history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,elapsed=time.monotonic()-beg));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
   if exhausted:break
   if epoch%20==0:
    model.eval();tic=time.monotonic();vm=validate();validation_s+=time.monotonic()-tic
    if vm is not None:
     history.append(dict(epoch=epoch,validation_mean_rna_mse=vm))
     if vm<best:best=vm;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     native_stop=model.early_stopping(-vm)
     if epoch>=120 and native_stop:stopped='native_validation_early_stopping';break
   (out/'training_trace.json').write_text(json.dumps(history,indent=2))
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,training_seconds=train_s,validation_seconds=validation_s,epochs=epoch,steps=steps,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stopped,convergence_claim=stopped=='native_validation_early_stopping',hparams=model.hparams,history=history,source_sha256=sha(SOURCE),official_training_source_sha256=sha(REPO/'cpa/train.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False,scope='Native Gaussian CPA,default architecture/doser and native alternating objectives.3 LR scales. Constant covariate branch retained; actual stimulus/component encodings from training labels, no invented molecular structure or covariate for unseen contexts.')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();tic=time.monotonic();labels=np.asarray(panel['roles']['test']['labels'],dtype=str);prediction=np.asarray([predict(query['x'],label) for label in labels]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=labels,genes=tr['genes'],query_control=query['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=torch.npu.max_memory_allocated(device));(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
