"""Official GEARS architecture/loss/optimizer/scheduler on frozen RNA panels."""
import argparse,hashlib,json,os,pickle,resource,sys,time,traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from resource_lease import acquire_cpu_block,budget_for_board
GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK=acquire_cpu_block(8)
import numpy as np,pandas as pd,anndata as ad
from scipy.sparse import csr_matrix
import torch
from torch_geometric.data import Batch
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1]
REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/GEARS/repo')
sys.path.insert(0,str(REPO))
from gears.model import GEARS_Model
from gears.utils import GeneSimNetwork,create_cell_graph_for_prediction,get_GO_edge_list,get_similarity_network,loss_fct
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_GEARS')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
 assert not (out/'fit.json').exists(),'Completed fit immutable'
 lease,lock=GLOBAL_CPU_LEASE,GLOBAL_CPU_LOCK;state=dict(model='GEARS',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);device='cpu'
  panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset)
  tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);genes=tr['genes'].tolist();labels=tr['label'].astype(str);controls=tr['x'][labels=='control']
  requested=list(panel['roles']['val']['labels'])+list(panel['roles']['test']['labels'])
  prior_path=Path(panel['mouse_GO_prior'])
  with prior_path.open('rb') as f:prior=pickle.load(f)
  parts={s:([] if s=='control' else s.split('+')) for s in set(labels)|set(requested)}
  allowed={g for ps in parts.values() for g in ps if prior.get(g)};perts=sorted(allowed);pos={g:i for i,g in enumerate(perts)}
  indices={s:[pos[g] for g in ps] if set(ps)<=allowed else None for s,ps in parts.items()}
  sub={g:prior[g] for g in perts};edges=[e for g in perts for e in get_GO_edge_list((g,sub))]
  go_edges=pd.DataFrame(edges,columns=['source','target','importance']).sort_values('importance',ascending=False).groupby('target',sort=False).head(21)
  go=GeneSimNetwork(go_edges,perts,pos)
  ctl_ad=ad.AnnData(csr_matrix(controls),obs=pd.DataFrame({'condition':['ctrl']*len(controls)}),var=pd.DataFrame({'gene_name':genes},index=genes))
  with TemporaryDirectory() as root:
   (Path(root)/'panel').mkdir();edges=get_similarity_network('co-express',ctl_ad,.4,20,root,'panel','controls_only',11017,1,{'train':['ctrl']})
  co=GeneSimNetwork(edges,genes,{g:i for i,g in enumerate(genes)})
  cfg=dict(num_genes=len(genes),num_perts=len(perts),hidden_size=64,uncertainty=False,num_go_gnn_layers=1,decoder_hidden_size=16,num_gene_gnn_layers=1,no_perturb=False,G_coexpress=co.edge_index,G_coexpress_weight=co.edge_weight,G_go=go.edge_index,G_go_weight=go.edge_weight)
  filters={s:np.arange(len(genes)) for s in labels if s!='control'}
  def graph(x,s):return create_cell_graph_for_prediction(x[None,:],indices[s] or [-1],s)
  def batch(source,ls,dev):return Batch.from_data_list([graph(x,s) for x,s in zip(source,ls)]).to(dev)
  usable=np.flatnonzero([indices[s] is not None for s in labels]);rng=np.random.default_rng(a.seed)
  torch.manual_seed(9823);cpu=GEARS_Model(dict(cfg,device='cpu'));reference=GEARS_Model(dict(cfg,device=device)).to(device);reference.load_state_dict(cpu.state_dict())
  ids=rng.choice(usable,16,replace=False);source=controls[rng.integers(len(controls),size=len(ids))];ls=labels[ids].tolist();losslabels=['ctrl' if s=='control' else s for s in ls]
  cp=cpu(batch(source,ls,'cpu'));npred=reference(batch(source,ls,device));cy=torch.tensor(tr['x'][ids]);ctrl=torch.tensor(controls.mean(0))
  cl=loss_fct(cp,cy,losslabels,ctrl=ctrl,dict_filter=filters,direction_lambda=.1);nl=loss_fct(npred,cy.to(device),losslabels,ctrl=ctrl.to(device),dict_filter=filters,direction_lambda=.1)
  cl.backward();nl.backward();grad_errors=[];grad_pass=True
  for (name,p),(_,q) in zip(cpu.named_parameters(),reference.named_parameters()):
   if p.grad is not None:
    pg=p.grad.detach();qg=q.grad.detach().cpu();grad_errors.append(float((pg-qg).abs().max()));grad_pass=grad_pass and torch.allclose(pg,qg,rtol=.01,atol=.005)
  parity=dict(backend='Two native CPU instances; CPU reproducibility gate, no new NPU equivalence claim',status='NATIVE_GEARS_CPU_FORWARD_LOSS_GRADIENT_PASS',prediction_max_abs=float((cp.detach()-npred.detach().cpu()).abs().max()),loss_cpu=float(cl),loss_reference_cpu=float(nl),gradient_max_abs=max(grad_errors),graph_source='Training controls-only coexpression; public GO annotations, target identities only',native_source_sha256=sha(REPO/'gears/model.py'))
  assert torch.allclose(cp,npred.cpu(),rtol=.005,atol=.005) and torch.allclose(cl,nl.cpu(),rtol=.005,atol=.005) and grad_pass,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));del cpu,reference,cp,npred,cl,nl
  torch.manual_seed(a.seed);model=GEARS_Model(dict(cfg,device=device)).to(device)
  lr=.001*[1,.5,2][a.candidate];opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=5e-4);scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=1,gamma=.5)
  ctrl=ctrl.to(device);cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];steps=0;best=float('inf');train_s=0;val_s=0;stopped='official_20_epochs';exhausted=False
  def predict(source,label):
   result=[]
   with torch.no_grad():
    for start in range(0,len(source),32):result.append(model(batch(source[start:start+32],[label]*len(source[start:start+32]),device)).cpu().numpy())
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
  save(status='NATIVE_TRAINING',precision='FP32',budget_cap_seconds=cap,hidden_size=64,learning_rate=lr,batch_size=128)
  for epoch in range(1,21):
   model.train();losses=[]
   for ids in np.array_split(rng.permutation(usable),int(np.ceil(len(usable)/128))):
    if time.monotonic()-beg>=cap:exhausted=True;stopped='wall_time_budget_reached';break
    if len(ids)<2:continue
    tic=time.monotonic();ls=labels[ids].tolist();source=controls[rng.integers(len(controls),size=len(ids))];opt.zero_grad();p=model(batch(source,ls,device));loss=loss_fct(p,torch.tensor(tr['x'][ids],device=device),['ctrl' if s=='control' else s for s in ls],ctrl=ctrl,dict_filter=filters,direction_lambda=.1)
    assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_value_(model.parameters(),1.);opt.step();train_s+=time.monotonic()-tic;steps+=1;losses.append(float(loss.detach()))
   scheduler.step();model.eval();tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
   if vm is not None and vm<best:best=vm;torch.save(model.state_dict(),out/'best_checkpoint.pt')
   history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg)
   if exhausted:break
  torch.save(model.state_dict(),out/'last_checkpoint.pt')
  record=dict(state,backend='Native CPU official GEARS graph/architecture/loss/optimizer/scheduler unchanged',epochs=epoch,steps=steps,training_seconds=train_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stopped,convergence_claim=False,official_epoch_limit=20,learning_rate=lr,weight_decay=5e-4,lr_scheduler='StepLR(step_size=1,gamma=0.5),native implementation',hidden_size=64,batch_size=128,train_usable_rows=len(usable),train_total_rows=len(labels),test_expression_loaded=False,query_controls_used_for_hpo=False,selection_metric='Frozen validation mean RNA MSE, shared protocol; native loss/architecture/optimizer/scheduler unchanged',source_sha256=sha(REPO/'gears/model.py'),official_training_source_sha256=sha(REPO/'gears/gears.py'),adapter_sha256=SCRIPT_SHA,prior_sha256=sha(prior_path))
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   model.eval();q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=str);supported=np.asarray([s for s in requested if indices.get(s) is not None]);unsupported=np.asarray([s for s in requested if indices.get(s) is None],dtype=str);tic=time.monotonic();prediction=external_query_prediction(q,supported);assert np.isfinite(prediction).all()
   np.savez_compressed(out/'predictions.npz',pred=prediction,labels=supported,genes=tr['genes'],query_control=q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse'],unsupported_queries=unsupported);record.update(inference_seconds=time.monotonic()-tic,requested_conditions=len(requested),supported_conditions=len(supported),unsupported_queries=unsupported.tolist(),coverage_limitation='Missing public GO annotation; no fabricated prediction. Compare on shared supported conditions.')
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=0);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
