"""Native PRnet PGM/GUSS, official architecture/epochs/batch and validation scheduler."""
import argparse,ast,hashlib,importlib.util,json,math,os,resource,sys,time,traceback
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.autograd import Variable
from torch.nn import functional as TF
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];E=Path('/home/gja/最终版_Benchmark_运行环境');R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');REPO=E/'models/repos/PRnet/repo';sys.path.append(str(E/'envs/vc_prnet/lib/python3.10/site-packages'))
from rdkit import Chem
from rdkit.Chem import AllChem
spec=importlib.util.spec_from_file_location('phase15_native_prnet',REPO/'models/PRnet.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
scope=dict(torch=torch,nn=nn,math=math,Variable=Variable,Chem=Chem,AllChem=AllChem,np=np)
tree=ast.parse((REPO/'trainer/PRnetTrainer.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PRnetTrainer');functions=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['make_noise','weight_init']];functions+= [n for n in ast.parse((REPO/'data/_utils.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='Drug_dose_encoder'];exec(compile(ast.Module(body=functions,type_ignores=[]),'native_prnet_helpers','exec'),scope)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_PRnet')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='PRnet',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,backend='Native CPU FP32 capacity dispatch; unchanged native PRnet CPU reference; no new NPU equivalence claim',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);requested=list(map(str,panel['roles']['test']['labels']));chemfile=R/('additional_data/D054/combined_chemical_provenance.json' if a.dataset=='D054' else 'chemical_assets/chemical_embedding_provenance.json');chemical=json.loads(chemfile.read_text());smiles={r['compound'].lower():r['embedding_smiles'] for r in chemical};dose=100. if a.dataset=='D048' else 1.
  def encode(s):
   if s=='control':return np.zeros(1024,np.float32)
   if a.dataset=='D015':
    assert s=='lps4';v=np.zeros(1024,np.float32);v[0]=1;return v
   name=str(s).lower() if a.dataset in ['D007','D054'] else 'panobinostat' if a.dataset=='D012' else 'belinostat';atoms=name.split('+');return scope['Drug_dose_encoder'](['+'.join(smiles[x] for x in atoms)],[dose],num_Bits=1024,comb_num=len(atoms))[0].astype(np.float32)
  features={s:encode(s) for s in set(map(str,tr['label']))|set(map(str,val['label']))|set(requested)};treated=np.flatnonzero(tr['label']!='control');controls=np.flatnonzero(tr['label']=='control');groups=tr['group'].astype(str);first={}
  for g in set(groups[treated]):
   candidates=controls[groups[controls]==g];assert len(candidates),'No invented matched control context';first[g]=int(candidates[0])
  ctrl_ids=np.asarray([first[groups[i]] for i in treated]);xx=tr['x'][ctrl_ids];yy=tr['x'][treated];cc=np.stack([features[str(s)] for s in tr['label'][treated]])
  def construct(device):
   m=native.PGM(x_dim=len(tr['genes']),c_dim=64,n_dim=10,hidden_layer_sizes=[128],z_dimension=64,adaptor_layer_sizes=[128],comb_adapt_dim=1024,dr_rate=.05);m.apply(lambda layer:scope['weight_init'](None,layer));return m.to(device)
  criterion=nn.GaussianNLLLoss();torch.manual_seed(9823);cpu=construct('cpu');reference=construct(dev);reference.load_state_dict(cpu.state_dict());cpu.eval();reference.eval();x=torch.tensor(xx[:32]);y=torch.tensor(yy[:32]);c=torch.tensor(cc[:32]);noise=torch.randn(len(x),10)
  def objective(m,x,c,n,y):
   mean,var=m(x,c,n).chunk(2,1);return criterion(input=mean,target=y,var=TF.softplus(var))
  cl=objective(cpu,x,c,noise,y);nl=objective(reference,x.to(dev),c.to(dev),noise.to(dev),y.to(dev));cl.backward();nl.backward();errors=[];passes=True
  for p,q in zip(cpu.parameters(),reference.parameters()):
   if p.grad is not None:errors.append(float((p.grad-q.grad.cpu()).abs().max()));passes=passes and torch.allclose(p.grad,q.grad.cpu(),atol=.003,rtol=.01)
  parity=dict(status='NATIVE_PRNET_CPU_FIXED_NOISE_GUSS_GRADIENT_PASS',loss_cpu=float(cl),loss_reference_cpu=float(nl),gradient_max_abs=max(errors),scope='Two actual native CPU instances, exact PGM and GUSS with common noise; no new NPU equivalence claim; dropout disabled only during deterministic parity. Native dropout active during formal training.')
  assert torch.allclose(cl,nl.cpu(),atol=.003,rtol=.005) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cl,nl;torch.manual_seed(a.seed);np.random.seed(a.seed);model=construct(dev);x=torch.tensor(xx,device=dev);y=torch.tensor(yy,device=dev);c=torch.tensor(cc,device=dev);lr=.001*[1,.5,2][a.candidate];opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-8);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,min_lr=1e-8,patience=5);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();best=float('inf');history=[];steps=0;bad=0;train_s=0;val_s=0;stop='official_100_epochs';exhausted=False
  noise_owner=type('NativeNoiseOwner',(),{'device':torch.device(dev)})()
  def noise(n):return scope['make_noise'](noise_owner,n,10)
  def predict(source,label):
   result=[]
   with torch.no_grad():
    for start in range(0,len(source),512):
     ar=source[start:start+512];raw=model(torch.tensor(ar,device=dev),torch.tensor(np.repeat(features[label][None],len(ar),0),device=dev),noise(len(ar)));mean,var=raw.chunk(2,1);var=TF.softplus(var);p=torch.distributions.Normal(mean.clamp(1e-3,1e3),var.sqrt().clamp(1e-3,1e3)).sample();result.append(p.cpu().numpy())
   return np.vstack(result)
  def validate():
   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][controls];errors=[]
   for label in sorted(set(map(str,val['label']))-{'control'}):
    # Fixed CPU and NPU sampling streams, restored after validation.
    cs=torch.get_rng_state();torch.manual_seed(77129);p=predict(source,label);torch.set_rng_state(cs);target=val['x'][val['label']==label];errors.append(float(np.mean((p.astype(np.float64).mean(0)-target.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors)) if errors else None
  save(status='NATIVE_TRAINING',precision='FP32',budget_cap_seconds=cap,learning_rate=lr,batch_size=512,official_epochs=100)
  for epoch in range(1,101):
   model.train();losses=[]
   for ids in torch.randperm(len(x),device=dev).split(512):
    if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';exhausted=True;break
    if len(ids)<2:continue
    tic=time.monotonic();opt.zero_grad();loss=objective(model,x[ids],c[ids],noise(len(ids)),y[ids]);assert torch.isfinite(loss);loss.backward();opt.step();train_s+=time.monotonic()-tic;steps+=1;losses.append(float(loss.detach()))
   model.eval();tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
   if vm is not None:
    scheduler.step(vm)
    if vm<best:best=vm;bad=0;torch.save(model.state_dict(),out/'best_checkpoint.pt')
    else:bad+=1
   history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
   if exhausted:break
   if vm is not None and bad>=20:stop='native_20_epoch_validation_patience';break
  torch.save(model.state_dict(),out/'last_checkpoint.pt');np.savez_compressed(out/'native_chemical_features.npz',**features);record=dict(state,epochs=epoch,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='native_20_epoch_validation_patience',learning_rate=lr,weight_decay=1e-8,batch_size=512,source_sha256=sha(REPO/'models/PRnet.py'),trainer_source_sha256=sha(REPO/'trainer/PRnetTrainer.py'),official_configuration_sha256=sha(REPO/'train_sciplex.py'),adapter_sha256=SCRIPT_SHA,chemical_provenance_sha256=sha(chemfile),native_structure='PGM128/64latent/64condition/10noise,GaussianNLLLoss,softplus variance,native Gaussian sampling',control_pairing='Official first training control per actual group; synthetic unpaired recipe',condition_scope='Observed LPS categorical e0 into native 1024 condition interface, not molecular fingerprint' if a.dataset=='D015' else 'Native 1024 rFCFP; additive native combinations; dose100 nM for D048,reference-presence coding elsewhere',test_expression_loaded=False,query_controls_used_for_hpo=False,checkpoint_selection='Frozen validation mean RNA MSE, shared protocol, no DE hooks/test tuning')
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();q=read(panel['roles']['query']['path']);tic=time.monotonic();prediction=np.asarray([predict(q['x'],s) for s in requested]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=np.asarray(requested),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
