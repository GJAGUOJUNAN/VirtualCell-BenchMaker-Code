"""MIOFlow official raw-RNA fallback, exact native global trainer, ODE/OT/energy."""
import argparse,ast,copy,hashlib,importlib.util,json,os,resource,sys,time,traceback,types
from pathlib import Path
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import anndata as ad,numpy as np,pandas as pd,torch
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/MIOFlow/repo')
# Resolve native submodules without loading optional GAGA/spatial frontends.
pkg=types.ModuleType('mioflow');pkg.__path__=[str(REPO/'mioflow')];sys.modules['mioflow']=pkg
spec=importlib.util.spec_from_file_location('mioflow.mioflow',REPO/'mioflow/mioflow.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
class BudgetStop(Exception):pass
class Instrument(ast.NodeTransformer):
 def visit_For(self,node):
  self.generic_visit(node)
  if isinstance(node.target,ast.Name) and node.target.id=='epoch':
   node.body.insert(0,ast.parse('budget_guard()').body[0]);node.body.append(ast.parse('epoch_callback(epoch+1,history)').body[0])
  elif isinstance(node.target,ast.Name) and node.target.id=='interval_idx':
   node.body.insert(0,ast.parse('budget_guard()').body[0]);node.body.append(ast.parse('interval_completed()').body[0])
  return node
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_MIOFlow')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();assert (F/'protocol/temporal_scorer_verification.json').exists()
 lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='MIOFlow',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='Native CPU ODE/OT/energy capacity dispatch; no new NPU equivalence claim',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);times=np.unique(tr['label']).astype(float);dt=times[1]-times[0];assert np.allclose(np.diff(times),dt),'Existing accepted MIOFlow time mapping requires uniform observed steps'
  data=ad.AnnData(tr['x'],obs=pd.DataFrame({'day':tr['label']},index=tr['cell_id']));data.obsm['X_rna']=tr['x'];lr=.001*[1,.5,2][a.candidate]
  mf=native.MIOFlow(data,gaga_model=None,gaga_input_key='X_rna',obs_time_key='day',hidden_dim=64,use_cuda=False,n_epochs=100,sample_size=64,n_bins=8,n_trajectories=16,learning_rate=lr,exp_dir=str(out/'native'))
  torch.manual_seed(9823);cpu=native.ODEFunc(input_dim=len(tr['genes']),hidden_dim=64);reference=native.ODEFunc(input_dim=len(tr['genes']),hidden_dim=64).to(dev);reference.load_state_dict(cpu.state_dict());small=native.TimeSeriesDataset([(x[:16],t) for x,t in mf.dataset.time_series_data[:2]])
  torch.manual_seed(9911);ch=native.train_mioflow(cpu,small,num_epochs=1,batch_size=16,device='cpu',learning_rate=lr,lambda_density=0.,lambda_energy=.01)
  torch.manual_seed(9911);nh=native.train_mioflow(reference,small,num_epochs=1,batch_size=16,device=dev,learning_rate=lr,lambda_density=0.,lambda_energy=.01)
  differences=[float((p.detach()-q.detach().cpu()).abs().max()) for p,q in zip(cpu.parameters(),reference.parameters())];parity=dict(status='NATIVE_MIOFLOW_CPU_ODE_OT_ENERGY_UPDATE_PASS',cpu_history=ch,reference_cpu_history=nh,parameter_max_abs=max(differences),native_training_source_sha256=sha(REPO/'mioflow/mioflow.py'))
  assert np.allclose(ch['total_loss'],nh['total_loss'],rtol=.01,atol=.01) and max(differences)<.005,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference;torch.manual_seed(a.seed);np.random.seed(a.seed);model=native.ODEFunc(input_dim=len(tr['genes']),hidden_dim=64).to(dev);mf.ode_model=model;mf.device=dev;cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();best=float('inf');validation_s=0;history=[];epochs=0;updates=0;stopped='official_default_100_epochs';val_query=read(panel['roles']['query']['path']) if a.dataset=='D065' and len(val['x']) else None
  def predict(source,requested):
   relative=(np.asarray(requested,dtype=float)-times[0])/dt;assert np.all(relative>=0),'Frozen temporal bound check requires forward/initial endpoints'
   grid=np.unique(np.r_[0.,relative]);indices=np.searchsorted(grid,relative);t=torch.tensor(grid,dtype=torch.float32,device=dev);z=torch.tensor((source-mf.mean_vals)/mf.std_vals,dtype=torch.float32,device=dev);model.eval();model.reset_momentum()
   with torch.no_grad():p=native.odeint(model,z,t).cpu().numpy()*mf.std_vals+mf.mean_vals
   return p[indices]
  def validate():
   if not len(val['x']):return None
   errors=[]
   for t in sorted(set(val['label'])):
    donors=sorted(set(val['group'][val['label']==t].astype(str))) if a.dataset=='D065' else ['']
    for donor in donors:
     mask=val['label']==t
     if donor:mask&=val['group'].astype(str)==donor
     source=val_query['x'][val_query['group'].astype(str)==donor] if donor else tr['x'][tr['label']==times[0]];assert len(source);p=predict(source,[t])[0];errors.append(float(np.mean((p.astype(np.float64).mean(0)-val['x'][mask].astype(np.float64).mean(0))**2)))
   return float(np.mean(errors))
  def guard():
   if time.monotonic()-beg>=cap:raise BudgetStop()
  def interval_completed():
   nonlocal updates
   updates+=1
  def callback(epoch,original_history):
   nonlocal best,validation_s,epochs
   epochs=epoch;record={k:v[-1] for k,v in original_history.items()};tic=time.monotonic();vm=validate();validation_s+=time.monotonic()-tic;record['validation_mean_rna_mse']=vm;record['elapsed']=time.monotonic()-beg;history.append(record)
   if vm is not None and vm<best:best=vm;torch.save(model.state_dict(),out/'best_checkpoint.pt')
   (out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=epoch*len(mf.dataset),elapsed_seconds=time.monotonic()-beg);model.train()
  # Instrument only deadlines and end-epoch validation; native optimizer and every loss/update stay exact.
  tree=ast.parse((REPO/'mioflow/mioflow.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_mioflow');fn=Instrument().visit(fn);module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]));scope=dict(native.__dict__,budget_guard=guard,epoch_callback=callback,interval_completed=interval_completed);exec(compile(module,'native_mioflow_with_external_budget_and_validation','exec'),scope)
  save(status='NATIVE_TRAINING',precision='FP32',budget_cap_seconds=cap,learning_rate=lr,hidden_dim=64,batch_size=64,native_default_epochs=100)
  try:scope['train_mioflow'](model,mf.dataset,num_epochs=100,batch_size=64,device=dev,learning_rate=lr,lambda_density=0.,lambda_energy=.01)
  except BudgetStop:stopped='wall_time_budget_reached'
  torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,epochs=epochs,steps=updates,training_seconds=time.monotonic()-beg-validation_s,validation_seconds=validation_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stopped,convergence_claim=False,learning_rate=lr,hidden_dim=64,batch_size=64,source_sha256=sha(REPO/'mioflow/mioflow.py'),loss_source_sha256=sha(REPO/'mioflow/core/losses.py'),adapter_sha256=SCRIPT_SHA,variant='Official raw-RNA fallback without optional pretrained/learned GAGA; native train-only normalization, ODE, balanced EMD, energy regularization and Adam',test_expression_loaded=False,test_query_controls_used_for_hpo=False,training_time_map=dict(origin=times[0],step=dt,rule='native sorted rank; physical requested time transformed with accepted uniform-step mapping'),backend_note='Native CPU neural/ODE/OT/energy; original CPU POT EMD retained; no new NPU equivalence claim')
  np.savez_compressed(out/'training_normalization.npz',mean=mf.mean_vals,std=mf.std_vals,genes=tr['genes'])
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=float);preds=[];labels=[];donors=[];tic=time.monotonic()
   if a.dataset=='D065':
    old=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']=='MIOFlow' and x['dataset']==a.dataset);oldpred=read(Path(old['run_path'])/'predictions.npz');sources=[(d,q['x'][q['group'].astype(str)==d]) for d in sorted(set(oldpred['donors'].astype(str)))]
   else:sources=[('',q['x'] if len(q['x']) else tr['x'][tr['label']==times[0]])]
   for donor,source in sources:
    if len(source)<256 and not donor:source=np.tile(source,(int(np.ceil(256/len(source))),1))[:256]
    ar=predict(source,requested);preds.extend(ar);labels.extend(requested);donors.extend([donor]*len(requested))
   arrays=dict(pred=np.asarray(preds),labels=np.asarray(labels),genes=tr['genes'])
   if a.dataset=='D065':arrays['donors']=np.asarray(donors,dtype=str)
   assert np.isfinite(arrays['pred']).all();np.savez_compressed(out/'predictions.npz',**arrays);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
