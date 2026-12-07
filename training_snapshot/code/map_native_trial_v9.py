"""Full native pretrained MAP encoders, all frozen training/query cells, native set objective."""
import os,sys,faulthandler
faulthandler.enable(all_threads=True)
from pathlib import Path
E=Path('/home/gja/最终版_Benchmark_运行环境')
if sys.version_info[:2]!=(3,11):os.execv(str(E/'envs/vc_state_ascend/bin/python'),[str(E/'envs/vc_state_ascend/bin/python'),str(Path(__file__).resolve()),*sys.argv[1:]])
import argparse,ast,copy,fcntl,hashlib,importlib,json,math,resource,time,traceback,types
# Load the original RDKit binary before initializing any Ascend device context.
sys.path.append(str(E/'envs/vc_map/lib/python3.11/site-packages'))
import torch,torch_npu
# Preserve native SDPA equations and its unconditional evaluation dropout on CPU.
# NPU carries the native linear/embedding blocks; CPU random stream permits exact gate replay.
_map_original_sdpa=torch.nn.functional.scaled_dot_product_attention
def _map_native_sdpa_hybrid(query,key,value,*args,**kwargs):
 if query.device.type!='npu':return _map_original_sdpa(query,key,value,*args,**kwargs)
 args=tuple(v.cpu() if isinstance(v,torch.Tensor) else v for v in args)
 kwargs={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()}
 return _map_original_sdpa(query.cpu(),key.cpu(),value.cpu(),*args,**kwargs).to(query.device)
torch.nn.functional.scaled_dot_product_attention=_map_native_sdpa_hybrid
from rdkit import Chem as _native_rdkit_preload
import numpy as np,pandas as pd,torch,torch_npu
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from resource_lease import acquire_cpu_block,budget_for_board
sys.path.append(str(E/'envs/vc_map/lib/python3.11/site-packages'))
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');ROOT=R.parent/'13_Model_Deployment_Completion_v1';repo=E/'models/repos/MAP/repo/MAP';assets=ROOT/'model_assets/MAP'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089),('card',0)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_MAP')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='MAP',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=a.card,backend='Native NPU SE/KG/head linear blocks with exact CPU SDPA/dropout',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='npu:'+str(a.card);torch.npu.set_device(dev);total_start=time.monotonic();cpu_start=time.process_time();panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);labels=tr['label'].astype(str);conditions=sorted(set(labels)-{'control'});requested=list(map(str,panel['roles']['test']['labels']));controls=np.flatnonzero(labels=='control');treated={s:np.flatnonzero(labels==s) for s in conditions};assert a.dataset!='D015'
  assert (assets/'se_native.safetensors').exists(),'Existing accepted asset required; do not create files in historical asset directory'
  loaderpath=ROOT/'test_map_full_native.py';setup=loaderpath.read_text();body=setup[setup.index('    import torch'):setup.index('    fixture=Path(')];scope=dict(ROOT=ROOT,repo=repo,assets=assets,ast=ast,sys=sys,types=types,importlib=importlib);exec('\n'.join(line[4:] if line.startswith('    ') else line for line in body.splitlines()),scope);model=scope['model'];model.pert_model_hvg_ids_already_set=False
  # Accepted loader seeds its deployment fixture with17. Reinstantiate every
  # trainable native head under the requested independent benchmark seed.
  torch.manual_seed(a.seed);np.random.seed(a.seed);model.pert_model=type(model.pert_model)(dim_emb=1024,hvg_dim=len(tr['genes']),encode_conc=False,num_heads=8,dropout=.1,is_hvg_space=False,detach_decoder=False,transformer_backbone_key='llama',smile_encoder='MAP-KG')
  embeddings=torch.load(assets/'Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt',map_location='cpu',weights_only=False);lookup={g:i for i,g in enumerate(embeddings)};symbols=list(map(str,tr['genes']))
  if a.dataset=='D007':
   annotation=pd.read_csv(R.parent/'12_Global_Benchmark_Preparation_v1/retained_data/D007/GSE206741_gene_metadata.tsv.gz',sep='\t');direct=dict(zip(annotation['id'].astype(str),annotation.gene_short_name.astype(str)));normalized={}
   for gid,symbol in direct.items():normalized.setdefault(gid.split('.')[0],set()).add(symbol)
   symbols=[direct.get(g,next(iter(normalized.get(g.split('.')[0],{''}))) if len(normalized.get(g.split('.')[0],{''}))==1 else '') for g in symbols]
  matched=[(j,lookup[g]) for j,g in enumerate(symbols) if g in lookup];assert len(matched)>=128;columns=np.asarray([j for j,_ in matched]);gene_ids=torch.tensor([0]+[i for _,i in matched]);del embeddings
  chemfile=R/('additional_data/D054/combined_chemical_provenance.json' if a.dataset=='D054' else 'chemical_assets/chemical_embedding_provenance.json');chemicals=json.loads(chemfile.read_text());smiles={x['compound'].lower():x['embedding_smiles'] for x in chemicals}
  def compounds(s):return str(s).lower().split('+') if a.dataset=='D007' else ['quinestrol' if a.dataset=='D054' else 'panobinostat' if a.dataset=='D012' else 'belinostat']
  all_conditions=sorted(set(conditions)|set(requested)|(set(map(str,val['label']))-{'control'}));model.eval();drug_cpu={}
  with torch.no_grad():
   for s in all_conditions:drug_cpu[s]=model.pert_model.kg_smiles_encoder([smiles[c] for c in compounds(s)]).mean(0,keepdim=True)
  def bind_drugs(head,table):head.encode_drug=types.MethodType(lambda self,ls:torch.cat([table[str(s)] for s in ls],dim=0),head)
  bind_drugs(model.pert_model,drug_cpu)
  def encode(ar,device):
   requested_device=device;device=next(model.se.parameters()).device
   ids=gene_ids.to(device)[None].expand(len(ar),-1);expr=torch.tensor(np.c_[np.zeros(len(ar)),ar[:,columns]],dtype=torch.float32,device=device)
   with torch.no_grad():
    src=model.se.pe_embedding(ids);esm=src[:,1:,:].detach();src=torch.nn.functional.normalize(src,dim=2);src=torch.cat([model.se.cls_token.expand(len(src),1,-1),src[:,1:,:]],dim=1)
    if model.se.dataset_token is not None:src=torch.cat([src,model.se.dataset_token.expand(len(src),1,-1)],dim=1)
    tokens,embedding,_=model.se(src=src,counts=expr,dataset_nums=None,profile=False)
   return tuple(v.to(requested_device) for v in (tokens[:,1:-1 if model.se.dataset_token is not None else None,:].detach(),embedding.detach(),esm))
  import random
  gate_cpu_rng=torch.get_rng_state();gate_numpy_rng=np.random.get_state();gate_python_rng=random.getstate()
  fnnames=['compute_loss','get_cosine_schedule_with_warmup'];nodes=[n for n in ast.parse((repo/'train.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name in fnnames];native=dict(np=np,LambdaLR=LambdaLR);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(repo/'train.py'),'exec'),native);loss_fn=native['compute_loss'];cpu_features=encode(tr['x'][controls[:2]],'cpu');target_features=encode(tr['x'][treated[conditions[0]][:2]],'cpu');head=model.pert_model;head.eval();cp,cr=head(*cpu_features,[conditions[0]],torch.ones(1));cl=loss_fn(cp,target_features[1][None],cr,torch.tensor(tr['x'][treated[conditions[0]][:2]])[None],nn.MSELoss(),None,.1)[0];cl.backward();cpu_grad={k:p.grad.detach().clone() for k,p in head.named_parameters() if p.grad is not None};cpu_loss=float(cl.detach());cpu_out=cr.detach().clone();model.zero_grad(set_to_none=True);del cp,cr,cl
  model.to(dev)
  # Frozen native SE remains on its validated original CPU backend; no NPU SE equivalence claimed.
  # Native SE linear blocks remain on NPU; native stochastic SDPA uses CPU bridge.
  # Native forward caches a plain zero tensor,unregistered by .to(); regenerate on new device.
  if hasattr(model.se,'_dataset_count_emb_template'):delattr(model.se,'_dataset_count_emb_template')
  model.eval();drug_npu={}
  with torch.no_grad():
   for s in all_conditions:
    drug_npu[s]=head.kg_smiles_encoder([smiles[c] for c in compounds(s)]).mean(0,keepdim=True);assert torch.allclose(drug_cpu[s],drug_npu[s].cpu(),rtol=.01,atol=.005)
  torch.set_rng_state(gate_cpu_rng);np.random.set_state(gate_numpy_rng);random.setstate(gate_python_rng)
  bind_drugs(head,drug_npu);npu_features=encode(tr['x'][controls[:2]],dev);npu_target=encode(tr['x'][treated[conditions[0]][:2]],dev)
  for c,n in zip(cpu_features,npu_features):assert torch.allclose(c,n.cpu(),rtol=.01,atol=.01),'Native CPU stochastic SE common-stream replay/transfer mismatch'
  npred,nrna=head(*npu_features,[conditions[0]],torch.ones(1,device=dev));nl=loss_fn(npred,npu_target[1][None],nrna,torch.tensor(tr['x'][treated[conditions[0]][:2]],device=dev)[None],nn.MSELoss(),None,.1)[0];nl.backward();gradmax=0;passes=True
  for name,p in head.named_parameters():
   if name in cpu_grad:gradmax=max(gradmax,float((cpu_grad[name]-p.grad.cpu()).abs().max()));passes=passes and torch.allclose(cpu_grad[name],p.grad.cpu(),rtol=.03,atol=.01)
  parity=dict(status='NATIVE_MAP_SE_KG_HEAD_JOINT_LOSS_GRADIENT_PARITY_PASS',cpu_loss=cpu_loss,npu_loss=float(nl),rna_max_abs=float((cpu_out-nrna.detach().cpu()).abs().max()),gradient_max_abs=gradmax,matched_input_symbols=len(matched),scope='Native full SE/KG/head NPU linear blocks plus exact original CPU SDPA/dropout,common CPU streams;unchanged jointloss+gradients')
  assert np.isclose(cpu_loss,float(nl),rtol=.01,atol=.01) and torch.allclose(cpu_out,nrna.detach().cpu(),rtol=.01,atol=.01) and passes,parity
  (out/'backend_parity.json').write_text(json.dumps(parity,indent=2));model.zero_grad(set_to_none=True);del cpu_grad,cpu_features,target_features,npu_features,npu_target,npred,nrna,nl;torch.npu.empty_cache();torch.manual_seed(a.seed);torch.npu.manual_seed_all(a.seed);np.random.seed(a.seed);rng=np.random.default_rng(a.seed)
  # Immutable frozen-SE caches retain every training cell; only controls need
  # gene-token outputs. Static ESM gene tokens are stored once, without changing values.
  cache=F/'runtime/cache/MAP_native_sdpa_hybrid_v8'/a.dataset;cache.mkdir(parents=True,exist_ok=True);feature_start=time.monotonic()
  with (cache/'build.lock').open('a') as cachelock:
   fcntl.flock(cachelock,fcntl.LOCK_EX);receipt=cache/'receipt.json'
   if not receipt.exists():
    tok=np.lib.format.open_memmap(cache/'control_tokens.npy',mode='w+',dtype=np.float32,shape=(len(controls),len(matched),2048));emb=np.lib.format.open_memmap(cache/'training_embeddings.npy',mode='w+',dtype=np.float32,shape=(len(labels),2048));control_pos={int(j):i for i,j in enumerate(controls)};cold=time.monotonic();static=None
    for start in range(0,len(labels),16):
     ids=np.arange(start,min(len(labels),start+16));t,e,s=encode(tr['x'][ids],dev);emb[ids]=e.cpu().numpy();static=s[0].cpu().numpy()
     for k,j in enumerate(ids):
      if int(j) in control_pos:tok[control_pos[int(j)]]=t[k].cpu().numpy()
     if start%256==0:save(status='NATIVE_TRAINING',stage='FROZEN_SE_TRAINING_FEATURE_PREPARATION',encoded_training_cells=start+len(ids),total_training_cells=len(labels))
    tok.flush();emb.flush();np.save(cache/'static_esm.npy',static);del tok,emb;receipt.write_text(json.dumps(dict(training_sha256=panel['roles']['train']['sha256'],asset_se_sha256=sha(assets/'se_native.safetensors'),matched_columns=columns.tolist(),native_precision='FP32',device='Native NPU SE linear blocks with CPU SDPA and unchanged dropout; '+dev,cold_feature_preparation_seconds=time.monotonic()-cold,training_cells=len(labels),training_controls=len(controls),zero_training_subsample=True,cache_files_sha256={name:sha(cache/name) for name in ['control_tokens.npy','training_embeddings.npy','static_esm.npy']},asset_KG_sha256=sha(assets/'mapkg_encoder_native.pt'),asset_molecule_sha256=sha(assets/'molecule_model.pth')),indent=2))
   cached=json.loads(receipt.read_text());assert cached['training_sha256']==panel['roles']['train']['sha256'] and cached['matched_columns']==columns.tolist()
   for name,digest in cached['cache_files_sha256'].items():assert sha(cache/name)==digest,'Frozen feature cache changed'
  tokens=np.load(cache/'control_tokens.npy',mmap_mode='r');train_emb=np.load(cache/'training_embeddings.npy',mmap_mode='r');static=torch.tensor(np.load(cache/'static_esm.npy'),device=dev);feature_access_seconds=time.monotonic()-feature_start;cap=budget_for_board(a.board);prep_charge=cached['cold_feature_preparation_seconds'];assert prep_charge<cap,'Full frozen training encoding alone exhausts budget; do not silently train outside budget';beg=time.monotonic();lr=1e-5*[1,.5,2][a.candidate];opt=torch.optim.Adam([p for p in head.parameters() if p.requires_grad],lr=lr);sets=[s for s in conditions for _ in range(max(1,math.ceil(len(treated[s])/24)))];sets=sets+[sets[-1]] if len(sets)%2 else sets;optimizer_steps=100*len(sets)//2;warmup=min(10000,max(1,math.ceil(.1*optimizer_steps)));scheduler=native['get_cosine_schedule_with_warmup'](opt,warmup,optimizer_steps,min_lr_ratio=.1);best=float('inf');bad=0;history=[];steps=0;train_s=0;val_s=0;stop='official100_epochs';exhausted=False
  def control_features(ids):return torch.tensor(np.array(tokens[ids]),device=dev),torch.tensor(np.array(train_emb[controls[ids]]),device=dev),static[None].expand(len(ids),-1,-1)
  def predict(source,label):
   result=[];head.eval()
   with torch.no_grad():
    for start in range(0,len(source),24):
     features=encode(source[start:start+24],dev);_,p=head(*features,[label],torch.ones(1,device=dev));result.append(p[0].cpu().numpy())
   return np.vstack(result)
  def validate():
   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][controls];errors=[]
   for label in sorted(set(map(str,val['label']))-{'control'}):
    p=predict(source[:512],label);truth=val['x'][val['label']==label];errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors)) if errors else None
  save(status='NATIVE_TRAINING',stage='NATIVE_PERTURBATION_HEAD',precision='FP32',budget_cap_seconds=cap,frozen_feature_preparation_charged_seconds=prep_charge,set_size=24,gradient_accumulation=2,learning_rate=lr,warmup_steps=warmup,official_epochs=100)
  for epoch in range(1,101):
   head.train();head.kg_smiles_encoder.eval();order=rng.permutation(sets);losses=[];opt.zero_grad(set_to_none=True)
   for j,label in enumerate(order):
    if time.monotonic()-beg+prep_charge>=cap:stop='wall_time_budget_reached';exhausted=True;break
    ci=rng.choice(len(controls),24,replace=len(controls)<24);ti=rng.choice(treated[str(label)],24,replace=len(treated[str(label)])<24);tic=time.monotonic();pe,pr=head(*control_features(ci),[str(label)],torch.ones(1,device=dev));loss,_,_=loss_fn(pe,torch.tensor(np.array(train_emb[ti]),device=dev)[None],pr,torch.tensor(tr['x'][ti],device=dev)[None],nn.MSELoss(),None,.1);assert torch.isfinite(loss);(loss/2).backward();losses.append(float(loss.detach()))
    if (j+1)%2==0:torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();scheduler.step();opt.zero_grad(set_to_none=True);steps+=1
    torch.npu.synchronize();train_s+=time.monotonic()-tic
   if epoch%5==0 or exhausted:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None:
     if vm<best:best=vm;bad=0;torch.save(head.state_dict(),out/'best_checkpoint.pt')
     else:bad+=1
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,elapsed=time.monotonic()-beg+prep_charge));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(epoch=epoch,steps=steps,elapsed_seconds=time.monotonic()-beg+prep_charge)
    if epoch>=25 and vm is not None and bad>=10:stop='predeclared_validation_plateau';break
   if exhausted:break
  assert steps>0;torch.save(head.state_dict(),out/'last_checkpoint.pt');record=dict(state,epochs=epoch,steps=steps,training_seconds=train_s+prep_charge,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau',learning_rate=lr,set_size=24,gradient_accumulation=2,warmup_steps=warmup,warmup_rule='Native cosine scheduler; warmup min10000 or10% total100-epoch optimization steps,scaled to frozen training set size without test input',native_training_cells=len(labels),native_control_cells=len(controls),all_training_cells_encoded=True,training_subsample=False,frozen_feature_cache_receipt=cached,frozen_feature_cache_access_seconds=feature_access_seconds,frozen_preparation_charge='Full measured cold training-feature encoding cost charged against every fit budget, even when immutable cache reused',variant='Full native pretrained SE600m and MAP-KG,frozen encoders,independently initialized native head with256-gene native decoder,unmodified joint set-mean embedding/RNA loss,official Adam/accumulation/clip',input_adapter='Accepted shared logCP10K tokens,unmatched input gene symbols omitted; full frozen output gene endpoint. Source-specific full-gene preprocessing and pretrained exposure differ from other models.',combo_scope='D007 documented avg_emb native KG molecule mean before unchanged native head' if a.dataset=='D007' else 'Native actual molecule encoder; known compound transfer',asset_loader_sha256=sha(loaderpath),source_sha256=sha(repo/'model/pert.py'),training_source_sha256=sha(repo/'train.py'),adapter_sha256=SCRIPT_SHA,actual_python_executable=sys.executable,test_expression_loaded=False,query_controls_used_for_hpo=False)
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():head.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);tic=time.monotonic();prediction=np.asarray([predict(q['x'],s) for s in requested]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=np.asarray(requested),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-total_start,cpu_process_seconds=time.process_time()-cpu_start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_npu_allocated_bytes=torch.npu.max_memory_allocated(dev));(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
