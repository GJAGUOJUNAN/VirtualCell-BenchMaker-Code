"""CRISP exact native PertAE iter_update incl AFMSE/MMD/celltype/contrastive/KL,official512D scGPT,CPU."""
import argparse,hashlib,json,os,sys,time,resource,traceback
from pathlib import Path
# This adapter is explicitly CPU-native; do not autoload unused NPU backend.
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/CRISP/repo');sys.path.insert(0,str(REPO))
from resource_lease import acquire_cpu_block,budget_for_board

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 import numpy as np
 with np.load(p,allow_pickle=False) as z:return dict(z)

def main():
 ap=argparse.ArgumentParser()
 for n in ['dataset','board','phase']:ap.add_argument('--'+n,required=True)
 for n,v in [('candidate',0),('seed',44089)]:ap.add_argument('--'+n,type=int,default=v)
 a=ap.parse_args();cache=F/'runtime/cache/CRISP_scGPT'/a.dataset
 # Wait before acquiring CPU so feature preparation can finish without deadlock.
 while not (cache/'receipt.json').exists():time.sleep(10)
 out=F/'runs'/a.board/(a.dataset+'_CRISP')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);beg=time.monotonic();cap=budget_for_board(a.board);state=dict(model='CRISP',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),cpu_resource_lease=lease,backend='native CPU')
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_TRAINING',stage='VERIFY_OFFICIAL_FEATURES')
 try:
  import numpy as np,pandas as pd,torch,anndata as ad
  from scipy.stats import ttest_ind
  import CRISP.model as native
  # Execute the exact native sampler without unrelated RDKit/plot imports.
  import ast,random
  tree=ast.parse((REPO/'CRISP/utils.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sample_neg');scope={'random':random};exec(compile(ast.Module(body=[node],type_ignores=[]),str(REPO/'CRISP/utils.py'),'exec'),scope);sample_neg=scope['sample_neg']
  # Native MMD hardcodes CUDA default only; supply the actual input device.
  native_mmd=native.MMDloss
  native.MMDloss=lambda X,Y: native_mmd(X,Y,device=str(X.device))
  torch.set_num_threads(8);torch.manual_seed(a.seed);np.random.seed(a.seed);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);features=read(cache/'features.npz');receipt=json.loads((cache/'receipt.json').read_text());assert sha(cache/'features.npz')==receipt['features_sha256']
  for role in ['train','val','query']:assert sha(Path(panel['roles'][role]['path']))==receipt['input_sha256'][role]
  for role,data in [('train',tr),('val',val)]:assert np.array_equal(data['cell_id'],features[role+'_cell_id'])
  charge=receipt['cold_encoding_seconds'];assert charge<cap,'Complete native cold feature preparation exhausts budget; no outside-budget fit'
  labels=tr['label'].astype(str);requested=list(map(str,panel['roles']['test']['labels']));conditions=sorted(set(labels)|set(requested)|set(map(str,val['label'])));idx={s:i for i,s in enumerate(conditions)};ctrl=labels=='control';assert ctrl.any();descriptor=None;asset=None
  if False: # Actual categorical LMQ stimulus; no molecular descriptor claimed
   asset=R/('additional_data/D054/quinestrol_embedding.npz' if a.dataset=='D054' else 'chemical_assets/matched_drug_embeddings.npz');emb={k.lower():v for k,v in read(asset).items()};names=['quinestrol' if a.dataset=='D054' else 'panobinostat' if a.dataset=='D012' else 'belinostat'];width=len(next(iter(emb.values())));descriptor=np.stack([np.zeros(width,np.float32) if s=='control' else sum(emb[g] for g in (s.lower().split('+') if a.dataset=='D007' else names)) for s in conditions])
  embedding=None if descriptor is None else torch.nn.Embedding.from_pretrained(torch.tensor(descriptor,dtype=torch.float32),freeze=True)
  celltypes=sorted(set(tr['celltype'].astype(str)));assert len(celltypes)==8;celltype_id={c:i for i,c in enumerate(celltypes)}
  model=native.PertAE(len(tr['genes']),len(conditions),len(celltypes),[0],drug_embeddings=embedding,mmd_co=.1,celltype_co=1,device='cpu',seed=a.seed,hparams={'lr':1e-3*[1.,.5,2.][a.candidate]},FM_ndim=512)
  x=torch.tensor(tr['x']);fm=torch.tensor(features['train_features']);paired=fm.clone();drug=torch.tensor([idx[s] for s in labels]);dose=torch.tensor((~ctrl).astype(np.float32));ct=torch.tensor([celltype_id[str(c)] for c in tr['celltype']],dtype=torch.long);degs=torch.zeros_like(x,dtype=torch.bool)
  for unit in sorted(set(tr['unit'])):
   group=tr['unit']==unit;source_mask=group&ctrl;target_mask=group&~ctrl;assert source_mask.any() and target_mask.any();paired[torch.tensor(target_mask)]=fm[torch.tensor(source_mask)].mean(0)

  # Training-only differential masks: Welch test,BH FDR<.05 across frozen genes.
  for kind in celltypes:
   kind_mask=tr['celltype']==kind
   for s in set(labels)-{'control'}:
    mask=(labels==s)&kind_mask;control_mask=ctrl&kind_mask;p=ttest_ind(tr['x'][mask],tr['x'][control_mask],axis=0,equal_var=False).pvalue;p=np.nan_to_num(p,nan=1.);order=np.argsort(p);adj=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];selected=np.zeros(len(p),bool);selected[order]=adj<.05;degs[torch.tensor(mask)]=torch.tensor(selected)

  adata=ad.AnnData(tr['x'],obs=pd.DataFrame({'split':['train']*len(x),'condition':['c'+str(idx[s]) for s in labels],'cov_drug_name':['ct'+str(celltype_id[str(c)])+'_c'+str(idx[s]) for c,s in zip(tr['celltype'],labels)]},index=tr['cell_id']));negative=torch.tensor(sample_neg(adata,'split','cov_drug_name','condition',a.seed));history=[];steps=0;best=float('inf');exhausted=False;native_train_s=0.;native_validation_s=0.
  def predict(source,source_fm,label):
   model.eval();result=[]
   with torch.no_grad():
    for start in range(0,len(source),128):
     ar=source[start:start+128];f=source_fm[start:start+128];p=model.predict(torch.tensor(ar),torch.tensor(f),drugs_idx=torch.full((len(ar),),idx[label],dtype=torch.long),dosages=torch.ones(len(ar)))[0];result.append(p.numpy())
   return np.vstack(result)
  def validate():
   errors=[];rng=torch.get_rng_state();torch.manual_seed(77129)
   for unit in sorted(set(val['unit'])):
    control=(val['unit']==unit)&(val['label']=='control');target=(val['unit']==unit)&(val['label']!='control');assert control.any() and target.any();label,=set(val['label'][target]);p=predict(val['x'][control],features['val_features'][control],str(label));errors.append(float(np.mean((p.astype(np.float64).mean(0)-val['x'][target].astype(np.float64).mean(0))**2)))
   assert len(errors)==16;torch.set_rng_state(rng);return float(np.mean(errors))
  for epoch in range(26):
   model.train();losses=[]
   for ix in torch.randperm(len(x)).split(128):
    if len(ix)<2:continue
    if charge+time.monotonic()-beg>=cap:exhausted=True;break
    step_tick=time.monotonic();neg=negative[ix];kw=dict(genes=x[ix],cell_embeddings=paired[ix],drugs_idx=drug[ix],dosages=dose[ix],degs=degs[ix],celltype_idx=ct[ix],covariates=None,neg_genes=x[neg],neg_cell_embeddings=paired[neg],neg_drugs_idx=drug[neg],neg_dosages=dose[neg],neg_degs=degs[neg],neg_celltype_idx=ct[neg],neg_covariates=None);stats=model.iter_update(**kw);assert all(np.isfinite(v) for v in stats.values());losses.append(stats['loss']);steps+=1;native_train_s+=time.monotonic()-step_tick
   model.scheduler_autoencoder.step();model.scheduler_cell.step();model.scheduler_dosers.step()
   val_tick=time.monotonic();vm=validate() if (epoch==15 or epoch==25 or exhausted) else None;native_validation_s+=time.monotonic()-val_tick
   if vm is not None and vm<best:best=vm;torch.save(model.state_dict(),out/'best_checkpoint.pt')
   history.append(dict(epoch=epoch+1,steps=steps,loss=float(np.mean(losses)) if losses else None,validation_mean_rna_mse=vm,charged_elapsed=charge+time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(stage='NATIVE_PERTAE_TRAINING',epoch=epoch+1,steps=steps)
   if exhausted:break
  assert steps>0;torch.save(model.state_dict(),out/'last_checkpoint.pt');record=dict(state,epochs=epoch+1,steps=steps,best_validation_mse=best if np.isfinite(best) else None,training_seconds=time.monotonic()-beg,cold_encoding_charge_seconds=charge,stop_reason='budget_reached' if exhausted else 'native26_epochs',adapter_sha256=sha(Path(__file__)),source_sha256=sha(REPO/'CRISP/model.py'),native_loss_source_sha256=sha(REPO/'CRISP/losses.py'),feature_receipt=receipt,deg_policy='Frozen training-only Welch/BH FDR.05,not test DE genes',negative_sampling='Exact native sample_neg,pooled celltype native random fallback',condition_encoding='Native embedding index; frozen accepted RDKit descriptors summed for combination input; D015 actual trainable LPS identity,no fake SMILES',test_expression_loaded=False,pretraining_exposure='Unknown official scGPT benchmark overlap; disclose')
  (out/'backend_parity.json').write_text(json.dumps(dict(status='NATIVE_CPU_NO_BACKEND_TRANSLATION',native_full_iter_update=True,device_facade='Supply actual CPU device to unchanged native MMD instead of hardcoded CUDA default')))
  if a.phase=='repeat':
   if (out/'best_checkpoint.pt').exists():model.load_state_dict(torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True))
   q=read(panel['roles']['query']['path']);assert np.array_equal(q['cell_id'],features['query_cell_id']);tic=time.monotonic();pred=np.asarray([predict(q['x'],features['query_features'],s) for s in requested]);assert np.isfinite(pred).all();np.savez_compressed(out/'predictions.npz',pred=pred,labels=np.asarray(requested),genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(native_optimizer_update_seconds=native_train_s,validation_seconds=native_validation_s,charged_preparation_and_head_seconds=charge+record['training_seconds'],training_seconds_scope='Head fit wall including init and validation, inherited frozen CRISP definition; isolated optimizer interval recorded separately',celltype_context=celltypes,paired_control_scope='Same actual donor and celltype control mean, not same-cell intervention pairs',condition_encoding='Actual categorical LMQ native embedding; eight author-derived celltypes; no invented molecular structure');record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE')
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
