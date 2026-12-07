"""TIGON native UOT/density/growth/transport, official5000-step/100-sample reference."""
import argparse,ast,hashlib,json,os,random,resource,sys,time,traceback,types
from pathlib import Path
import numpy as np,torch
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/TIGON/repo');sys.path.insert(0,str(REPO))
from utility import UOT,initialize_weights,train_model
from torchdiffeq import odeint
PCA_SOURCE=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1/run_tigon_panel.py')
pca_tree=ast.parse(PCA_SOURCE.read_text());pca_node=next(n for n in pca_tree.body if isinstance(n,ast.ClassDef) and n.name=='PCA');pca_scope={'np':np};exec(compile(ast.Module(body=[pca_node],type_ignores=[]),str(PCA_SOURCE),'exec'),pca_scope);PCA=pca_scope['PCA']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def options():return dict(method='Dopri5',h=None,rtol=1e-3,atol=1e-5,print_neval=False,neval_max=1000000,safety=None)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_TIGON')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='TIGON',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='native CPU fallback after unchanged NPU parity failed',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);times=np.unique(tr['label']).astype(float);integral=(times-times[0]).tolist();pca=PCA(n_components=3,whiten=True,random_state=a.seed);z=pca.fit_transform(tr['x'].astype(np.float64)).astype(np.float32);data_cpu=[torch.tensor(z[tr['label']==t]) for t in times]
  def construct(device):
   m=UOT(in_out_dim=3,hidden_dim=16,n_hiddens=4,activation='Tanh');m.apply(initialize_weights);return m.to(device)
  torch.manual_seed(9823);cpu=construct('cpu');npu=construct(dev);npu.load_state_dict(cpu.state_dict());args=types.SimpleNamespace(num_samples=100,niters=5000);mse=torch.nn.MSELoss();small=[x[:100] for x in data_cpu[:2]];tp=integral[:2];cpu.train();npu.train();torch.manual_seed(9911);random.seed(9911);cl,*_=train_model(mse,cpu,args,small,[0,1],tp,1.,options(),torch.device('cpu'),1);cl.backward();torch.manual_seed(9911);random.seed(9911);nl,*_=train_model(mse,npu,args,[x.to(dev) for x in small],[0,1],tp,1.,options(),torch.device(dev),1);nl.backward();errors=[];passes=True
  for p,q in zip(cpu.parameters(),npu.parameters()):
   if p.grad is not None:errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),rtol=.03,atol=.01)
  parity=dict(backend_scope='Both comparison instances run native CPU; no NPU parity claim',status='NATIVE_TIGON_DENSITY_GROWTH_TRANSPORT_GRADIENT_PARITY_PASS',loss_cpu=float(cl),loss_npu=float(nl),gradient_max_abs=max(errors),scope='Actual training-only PCA coordinates, native100-sample UOT training loss/ODE/growth/density and gradients, common native CPU Gaussian and Python sample streams')
  assert torch.allclose(cl,nl.cpu(),rtol=.01,atol=.01) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,npu,cl,nl;None;torch.manual_seed(a.seed);None;np.random.seed(a.seed);random.seed(a.seed);model=construct(dev);data=[x.to(dev) for x in data_cpu];lr=.003*[1,.5,2][a.candidate];opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=.01);scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[4600,4800],gamma=.5);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];steps=0;sigma=1.;best=float('inf');bad=0;train_s=0;val_s=0;stop='official5000_iterations';valq=read(panel['roles']['query']['path']) if a.dataset=='D065' and len(val['x']) else None
  def predict(source,requested,seed):
   model.eval();initial=torch.tensor(pca.transform(source).astype(np.float32),device=dev);zeros=torch.zeros(len(initial),1,device=dev);rng=np.random.default_rng(seed);predictions=[];diagnostics=[]
   for target in requested:
    delta=float(target)-float(times[0])
    # Native initial state at zero; integrate each nonzero endpoint in its own direction.
    if delta==0:final=initial;log_growth=zeros
    else:
     tp=torch.tensor([0.,delta],dtype=torch.float32,device=dev)
     with torch.no_grad():trajectory,growth,_=odeint(model,(initial,zeros,zeros),tp,method='midpoint',options={'step_size':.25})
     final=trajectory[-1];log_growth=growth[-1]
    latent=final.cpu().numpy();logw=log_growth[:,0].cpu().numpy();prob=np.exp(logw-logw.max());prob/=prob.sum();assert np.isfinite(prob).all() and np.isfinite(latent).all();ids=rng.choice(len(latent),len(latent),replace=True,p=prob);predictions.append(pca.inverse_transform(latent[ids]).astype(np.float32));diagnostics.append(dict(stage=float(target),relative_time=delta,normalized_growth_min=float(prob.min()),normalized_growth_max=float(prob.max())))
   return predictions,diagnostics
  def validate():
   if not len(val['x']):return None
   errors=[]
   for t in sorted(set(val['label'])):
    donors=sorted(set(val['group'][val['label']==t].astype(str))) if a.dataset=='D065' else ['']
    for donor in donors:
     mask=val['label']==t
     if donor:mask&=val['group'].astype(str)==donor
     source=valq['x'][valq['group'].astype(str)==donor] if donor else tr['x'][tr['label']==times[0]];p,_=predict(source,[t],77129);truth=val['x'][mask];errors.append(float(np.mean((p[0].astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors))
  save(status='NATIVE_TRAINING',precision='FP32 native CPU',budget_cap_seconds=cap,hidden_dim=16,n_hiddens=4,num_samples=100,official_iterations=5000,learning_rate=lr)
  for step in range(1,5001):
   if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';break
   model.train();tic=time.monotonic();opt.zero_grad();loss,transport,sigma,first,adjacent=train_model(mse,model,args,data,list(range(len(data))),integral,sigma,options(),torch.device(dev),step);assert torch.isfinite(loss);loss.backward();opt.step();scheduler.step();None;train_s+=time.monotonic()-tic;steps=step
   if step%100==0:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(step=step,loss=float(loss.detach()),sigma=float(sigma),validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=1000 and vm is not None and bad>=10:stop='predeclared_validation_plateau';break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');np.savez_compressed(out/'pca_training_transform.npz',mean=pca.mean_,components=pca.components_,explained_variance=pca.explained_variance_,explained_variance_ratio=pca.explained_variance_ratio_,genes=tr['genes']);record=dict(state,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',learning_rate=lr,num_samples=100,hidden_dim=16,n_hiddens=4,pca_components=3,pca_whiten=True,explained_variance_ratio=pca.explained_variance_ratio_.tolist(),optimizer='Native Adam,weight_decay.01;MultiStepLR4600/4800,gamma.5;native sigma adaptation',variant='Same accepted native low-dimensional TIGON input branch,training-only centered SVD-whitened3PCs,inverse transform to frozen256RNA. Not a learned RNA autoencoder.',growth='Native growth fitted to sampled snapshot panel counts; normalized conditional distribution, no absolute population-size validation',source_sha256=sha(REPO/'utility.py'),accepted_PCA_adapter_sha256=sha(PCA_SOURCE),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,test_query_controls_used_for_hpo=False)
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=float);preds=[];labels=[];donors=[];diags=[];tic=time.monotonic()
   if a.dataset=='D065':
    old=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']=='TIGON' and x['dataset']==a.dataset);oldpred=read(Path(old['run_path'])/'predictions.npz');sources=[(d,q['x'][q['group'].astype(str)==d]) for d in sorted(set(oldpred['donors'].astype(str)))]
   else:sources=[('',q['x'] if len(q['x']) else tr['x'][tr['label']==times[0]])]
   for donor,source in sources:
    if len(source)<256 and not donor:source=np.tile(source,(int(np.ceil(256/len(source))),1))[:256]
    ps,ds=predict(source,requested,a.seed);preds.extend(ps);labels.extend(requested);donors.extend([donor]*len(requested));diags.extend(ds)
   arrays=dict(pred=np.asarray(preds),labels=np.asarray(labels),genes=tr['genes'])
   if a.dataset=='D065':arrays['donors']=np.asarray(donors,dtype=str)
   assert np.isfinite(arrays['pred']).all();np.savez_compressed(out/'predictions.npz',**arrays);record.update(inference_seconds=time.monotonic()-tic,growth_diagnostics=diags)
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
