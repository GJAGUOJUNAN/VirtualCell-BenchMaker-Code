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
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_MAP')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='MAP',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=a.card,backend='Native CPU frozen SE encoder plus NPU KG/head',cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  torch.set_num_threads(8);dev='cpu';total_start=time.monotonic();cpu_start=time.process_time();panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);labels=tr['label'].astype(str);conditions=sorted(set(labels)-{'control'});requested=list(map(str,panel['roles']['test']['labels']));controls=np.flatnonzero(labels=='control');treated={s:np.flatnonzero(labels==s) for s in conditions};assert a.dataset!='D015'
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
  all_conditions=sorted(set(conditions)|set(requested));model.eval();drug_cpu={}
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
  probe_torch_rng=torch.get_rng_state();probe_numpy_rng=np.random.get_state();probe_python_rng=random.getstate()
  fnnames=['compute_loss','get_cosine_schedule_with_warmup'];nodes=[n for n in ast.parse((repo/'train.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name in fnnames];native=dict(np=np,LambdaLR=LambdaLR);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(repo/'train.py'),'exec'),native);loss_fn=native['compute_loss'];cpu_features=encode(tr['x'][controls[:2]],'cpu');cpu_feature_snapshot=tuple(v.detach().clone() for v in cpu_features);torch.set_rng_state(probe_torch_rng);np.random.set_state(probe_numpy_rng);random.setstate(probe_python_rng);cpu_feature_repeat=encode(tr['x'][controls[:2]],'cpu');cpu_repeat_errors=[float((v-w).abs().max()) for v,w in zip(cpu_feature_snapshot,cpu_feature_repeat)];target_features=encode(tr['x'][treated[conditions[0]][:2]],'cpu');head=model.pert_model;head.eval();cp,cr=head(*cpu_features,[conditions[0]],torch.ones(1));cl=loss_fn(cp,target_features[1][None],cr,torch.tensor(tr['x'][treated[conditions[0]][:2]])[None],nn.MSELoss(),None,.1)[0];cl.backward();cpu_grad={k:p.grad.detach().clone() for k,p in head.named_parameters() if p.grad is not None};cpu_loss=float(cl.detach());cpu_out=cr.detach().clone();model.zero_grad(set_to_none=True);del cp,cr,cl
  result=dict(status='CPU_NATIVE_SE_IDENTICAL_RANDOM_STREAM_REPEAT_DIAGNOSTIC',backend='CPU only; no NPU context',se_training=model.se.training,cpu_repeat_max_abs=cpu_repeat_errors,components=[dict(shape=list(v.shape),dtype=str(v.dtype),max_abs=float(v.abs().max()),head_input_mutation_max_abs=float((v-w).abs().max())) for v,w in zip(cpu_features,cpu_feature_snapshot)],cpu_loss=cpu_loss,adapter_sha256=SCRIPT_SHA)
  (out/'CPU_SE_repeat_diagnostics.json').write_text(json.dumps(result,indent=2));save(status='CPU_DIAGNOSTIC_COMPLETE');print(json.dumps(result),flush=True)
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
