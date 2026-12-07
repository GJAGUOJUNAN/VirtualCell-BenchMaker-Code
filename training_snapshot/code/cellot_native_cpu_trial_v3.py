"""CellOT native ICNN, exact native alternating OT loss and convexity penalty."""
import argparse,ast,hashlib,importlib.util,json,os,resource,time,traceback
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import numpy as np,torch,yaml
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/CellOT/repo')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
spec=importlib.util.spec_from_file_location('native_cellot_icnn',REPO/'cellot/networks/icnns.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
# Exact function ASTs avoid importing unused CPU plotting/AnnData loader dependencies.
tree=ast.parse((REPO/'cellot/models/cellot.py').read_text());scope={'torch':torch}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['compute_loss_f','compute_loss_g']],type_ignores=[]),str(REPO/'cellot/models/cellot.py'),'exec'),scope)
loss_f,loss_g=scope['compute_loss_f'],scope['compute_loss_g']
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();assert a.board=='best','CPU capacity dispatch is best-only; original budget board preserved';out=F/'runs'/a.board/(a.dataset+'_CellOT')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists()
 lease,lock=acquire_cpu_block(8);state=dict(model='CellOT',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='Native CPU FP32 capacity dispatch; unchanged accepted CellOT CPU reference; no new NPU equivalence claim',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);control=tr['x'][tr['label']=='control'];conditions=sorted(set(tr['label'].astype(str))-{'control'})
  assert set(panel['roles']['test']['labels'])<=set(conditions),'Native CellOT requires a trained condition-specific transport'
  official=yaml.safe_load((REPO/'configs/models/cellot.yaml').read_text());lr=official['optim']['lr']*[1,.5,2][a.candidate]
  def pair(dev):
   def init(w):return torch.nn.init.uniform_(w,b=.1)
   cfg=dict(input_dim=len(tr['genes']),hidden_units=official['model']['hidden_units'],softplus_W_kernels=False,kernel_init_fxn=init)
   return native.ICNN(**cfg).to(dev),native.ICNN(**cfg,fnorm_penalty=official['model']['g']['fnorm_penalty']).to(dev)
  torch.manual_seed(9823);cf,cg=pair('cpu');nf,ng=pair(dev);nf.load_state_dict(cf.state_dict());ng.load_state_dict(cg.state_dict());src=torch.tensor(control[:16],requires_grad=True);target=torch.tensor(tr['x'][tr['label']==conditions[0]][:16]);nsource=src.detach().to(dev).requires_grad_()
  cp=cg.transport(src);npred=ng.transport(nsource);cl=loss_g(cf,cg,src,cp).mean()+cg.penalize_w();nl=loss_g(nf,ng,nsource,npred).mean()+ng.penalize_w();cl.backward();nl.backward();errors=[];passes=True
  for c,n in zip(cg.parameters(),ng.parameters()):
   if c.grad is not None:errors.append(float((c.grad-n.grad.cpu()).abs().max()));passes=passes and torch.allclose(c.grad,n.grad.cpu(),atol=.005,rtol=.01)
  parity=dict(status='NATIVE_CELLOT_CPU_TRANSPORT_SECOND_ORDER_GRADIENT_PASS',backend_scope='Two direct native CPU instances with unchanged original thresholds; not a new NPU equivalence claim',transport_max_abs=float((cp.detach()-npred.detach().cpu()).abs().max()),loss_cpu=float(cl),loss_cpu_replica=float(nl),gradient_max_abs=max(errors))
  assert torch.allclose(cp,npred.cpu(),atol=.005,rtol=.005) and torch.allclose(cl,nl.cpu(),atol=.005,rtol=.005) and passes,parity
  # Check the native f update as well, with second-order transport detached only by native loss semantics.
  cf.zero_grad();nf.zero_grad();cfl=loss_f(cf,cg,src,target).mean();nfl=loss_f(nf,ng,nsource,target.to(dev)).mean();cfl.backward();nfl.backward()
  assert torch.allclose(cfl,nfl.cpu(),atol=.005,rtol=.005)
  for c,n in zip(cf.parameters(),nf.parameters()):
   if c.grad is not None:assert torch.allclose(c.grad,n.grad.cpu(),atol=.005,rtol=.01)
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cf,cg,nf,ng,cp,npred,cl,nl;None;torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
  models={s:pair(dev) for s in conditions};opts={s:tuple(torch.optim.Adam(m.parameters(),lr=lr,betas=(.5,.9),weight_decay=0) for m in models[s]) for s in conditions};x=torch.tensor(control,device=dev);targets={s:torch.tensor(tr['x'][tr['label']==s],device=dev) for s in conditions};beg=time.monotonic();cpu_beg=time.process_time();cap=budget_for_board(a.board);history=[];best=float('inf');bad=0;steps=0;train_s=0;val_s=0;stopped='official_100000_iterations'
  def predict(ar,s):
   g=models[s][1];g.eval();result=[]
   for start in range(0,len(ar),256):result.append(g.transport(torch.tensor(ar[start:start+256],device=dev).requires_grad_()).detach().cpu().numpy())
   return np.vstack(result)
  def validate():
   source=val['x'][val['label']=='control'];source=source if len(source) else control;errors=[]
   for s in conditions:
    target=val['x'][val['label']==s]
    if len(target):errors.append(float(np.mean((predict(source[:512],s).astype(np.float64).mean(0)-target.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors)) if errors else None
  def checkpoint(path):torch.save({str(s):{'f':f.state_dict(),'g':g.state_dict()} for s,(f,g) in models.items()},path)
  save(status='NATIVE_TRAINING',precision='FP32',learning_rate=lr,budget_cap_seconds=cap,native_inner_iterations=10,batch_size=64,native_penalty='g.penalize_w(),fnorm_penalty=1; f.clamp_w()')
  for iteration in range(1,100001):
   if time.monotonic()-beg>=cap:stopped='wall_time_budget_reached';break
   s=conditions[(iteration-1)%len(conditions)];f,g=models[s];of,og=opts[s];f.train();g.train();tic=time.monotonic();target=targets[s][torch.randint(len(targets[s]),(64,),device=dev)]
   for inner in range(10):
    source=x[torch.randint(len(x),(64,),device=dev)].detach().requires_grad_();og.zero_grad();gl=loss_g(f,g,source).mean()+g.penalize_w();assert torch.isfinite(gl);gl.backward();og.step()
   source=x[torch.randint(len(x),(64,),device=dev)].detach().requires_grad_();of.zero_grad();fl=loss_f(f,g,source,target).mean();assert torch.isfinite(fl);fl.backward();of.step();f.clamp_w();None;train_s+=time.monotonic()-tic;steps+=1
   if iteration%250==0:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    history.append(dict(iteration=iteration,loss_f=float(fl.detach()),loss_g=float(gl.detach()),validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(steps=steps,elapsed_seconds=time.monotonic()-beg)
    if vm is not None:
     if vm<best:best=vm;bad=0;checkpoint(out/'best_checkpoint.pt')
     else:bad+=1
     if iteration>=5000*len(conditions) and bad>=8:stopped='predeclared_validation_plateau';break
  checkpoint(out/'last_checkpoint.pt');record=dict(state,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stopped,convergence_claim=stopped=='predeclared_validation_plateau',configuration=official,learning_rate=lr,conditions=conditions,checkpoint_selection='Frozen validation mean RNA MSE, no test selection',test_expression_loaded=False,query_controls_used_for_hpo=False,source_sha256=sha(REPO/'cellot/models/cellot.py'),network_sha256=sha(REPO/'cellot/networks/icnns.py'),official_training_source_sha256=sha(REPO/'cellot/train/train.py'),adapter_sha256=SCRIPT_SHA,native_loop='10 native g updates + 1 native f update, g.penalize_w() and f.clamp_w(); full RNA, independent condition-specific transports')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():
    # Allow only native NumPy scalar/dtype metadata from this job's own checkpoint.
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('U'))]):
     saved=torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    for s,(f,g) in models.items():f.load_state_dict(saved[s]['f']);g.load_state_dict(saved[s]['g'])
   q=read(panel['roles']['query']['path']);labels=np.asarray(panel['roles']['test']['labels'],dtype=str);tic=time.monotonic();prediction=np.asarray([predict(q['x'],s) for s in labels]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=labels,genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
