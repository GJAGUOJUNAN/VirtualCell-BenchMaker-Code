"""Native JAX conditional Monge,official10000 iterations/batch512,CPU8 cores."""
import argparse,hashlib,json,os,resource,time,traceback
from pathlib import Path
import numpy as np
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/CMonge/repo')
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--candidate',type=int,default=0);ap.add_argument('--seed',type=int,default=44089);ap.add_argument('--board',choices=['best','budget'],default='budget');ap.add_argument('--phase',choices=['hpo','repeat'],default='hpo');a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_CMonge')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_sync_v3');out.mkdir(parents=True,exist_ok=True)
 if (out/'fit.json').exists():raise SystemExit('Completed fit immutable')
 lease,cpu_lock=acquire_cpu_block(8);os.environ['JAX_PLATFORM_NAME']='cpu';os.environ['JAX_COMPILATION_CACHE_DIR']=str(F/'runtime/cache/jax');state=dict(model='CMonge',dataset=a.dataset,candidate=a.candidate,seed=a.seed,board=a.board,pid=os.getpid(),backend='JAX_CPU',cpu_threads=8,cpu_resource_lease=lease)
 def save(**kw):state.update(kw);p=out/'status.json.tmp';p.write_text(json.dumps(state,indent=2));p.replace(out/'status.json')
 save(status='NATIVE_TRAINING');beg=time.monotonic();cpu_beg=time.process_time()
 try:
  import jax,jax.numpy as jnp,pandas as pd,yaml
  from dotmap import DotMap
  from flax.serialization import to_bytes
  from cmonge.trainers.conditional_monge_trainer import ConditionalMongeTrainer
  from cmonge.models.embedding import BaseEmbedding
  assert all(x.platform=='cpu' for x in jax.devices())
  panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);q=read(panel['roles']['query']['path']);d=a.dataset
  def cond(s):
   if s=='control':return 'control'
   if d=='D015':return str(s)
   if d=='D007':return str(s).lower().replace('+','_')
   return {'D012':'panobinostat','D048':'belinostat','D054':'quinestrol'}[d]
  tl=np.array([cond(s) for s in tr['label']]);vl=np.array([cond(s) for s in val['label']]);conditions=sorted(set(tl)-{'control'});vconditions=sorted(set(vl)-{'control'}) or conditions
  rng=np.random.default_rng(a.seed);batch_size=512;source=tr['x'][tl=='control'];assert len(source)
  class Pair:
   def __init__(self,c):self.c=c
   def get_loaders_by_type(self,split_type):
    target=val['x'][vl==self.c] if split_type=='valid' and np.any(vl==self.c) else tr['x'][tl==self.c];assert len(target)
    def stream(ar):
     while True:yield jnp.asarray(ar[rng.choice(len(ar),batch_size,replace=len(ar)<batch_size)])
    return stream(source),stream(target)
  class Data:
   def __init__(self):self.batch_size=batch_size;self.conditions=conditions+vconditions;self.loaders={c:Pair(c) for c in set(self.conditions)}
   def sample_condition(self,split_type):return str(rng.choice(conditions if split_type=='train' else vconditions))
  data=Data();base=yaml.safe_load((REPO/'configs/conditional-monge-sciplex.yml').read_text())['model'];learning_rate=float(base['optim']['lr'])*[1,.5,2][a.candidate]
  if d=='D015':
   class Identity(BaseEmbedding):
    def __init__(self,datamodule,**kwargs):super().__init__(datamodule.batch_size)
    def __call__(self,condition):assert condition=='lps4';return jnp.ones((self.batch_size,1)),1
   ConditionalMongeTrainer.embedding_factory=dict(ConditionalMongeTrainer.embedding_factory,observed_identity=Identity);embedding=dict(name='observed_identity');nfeatures=1;contexts=1;embedding_path=None
  else:
   embedding_path=R/'additional_data/D054/quinestrol_embedding.npz' if d=='D054' else R/'chemical_assets/matched_drug_embeddings.npz'
   z=read(embedding_path);emb={k.lower():v for k,v in z.items()};atoms=sorted({x for c in conditions+vconditions for x in c.split('_')});assert set(atoms)<=set(emb)
   nfeatures=len(next(iter(emb.values())));contexts=2 if d=='D007' else 1;path=out/'rdkit';pd.DataFrame([dict(drug=name,smile='',**{'latent_'+str(i):float(v) for i,v in enumerate(emb[name])}) for name in atoms]).to_csv(path,index=False);embedding=dict(name='rdkit',checkpoint=True,smile_path=str(path),drug_to_smile_path=str(path),model_dir=str(out),dose_split=False)
  cfg=DotMap(dict(seed=a.seed,num_train_iters=int(base['num_train_iters']),fitting_loss=base['fitting_loss'],regularizer=base['regularizer'],optim=dict(name='adamw',lr=learning_rate,kwargs=dict(weight_decay=float(base['optim']['kwargs']['weight_decay']))),mlp=dict(dim_hidden=base['mlp']['dim_hidden'],dim_data=len(tr['genes']),dim_cond=contexts*nfeatures,dim_cond_map=[32],embed_cond_equal=True,context_entity_bonds=[(i*nfeatures,(i+1)*nfeatures) for i in range(contexts)]),embedding=embedding))
  trainer=ConditionalMongeTrainer(jobid=a.seed,logger_path=out/'native_logs.json',config=cfg,datamodule=data);grads=jax.tree_util.tree_map(jnp.zeros_like,trainer.state_neural_net.params);cap=budget_for_board(a.board);history=[];best=np.inf;validation_seconds=0;stopped='official10000_iterations';best_params=None
  def predict(values,label):
   context,ncontext=trainer.embedding_module(cond(label));result=[]
   for start in range(0,len(values),batch_size):
    ar=values[start:start+batch_size];result.append(np.asarray(trainer.transport(jnp.asarray(ar),context[:len(ar)],ncontext)))
   return np.vstack(result).astype(np.float32)
  def validate():
   controls=val['x'][val['label']=='control'];controls=controls if len(controls) else source;controls=controls[:512];errors=[]
   for label in sorted(set(val['label'])):
    if label=='control':continue
    p=predict(controls,label);truth=val['x'][val['label']==label];errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors)) if errors else None
  save(configuration=cfg.toDict(),precision='JAX float32',budget_cap_seconds=cap,step=0)
  for step in range(cfg.num_train_iters):
   if time.monotonic()-beg>=cap:stopped='wall_time_budget_reached';break
   step_start_elapsed=time.monotonic()-beg;step_tick=time.monotonic()
   logging=step%100==0;batch,_=trainer.generate_batch(data,'train');valid,_=trainer.generate_batch(data,'valid') if logging else ({'num_contexts':None},None);trainer.key,key=jax.random.split(trainer.key)
   trainer.state_neural_net,grads,logs=trainer.step_fn(trainer.state_neural_net,grads=grads,train_batch=batch,dropout_key=key,valid_batch=valid,is_logging_step=logging,is_gradient_acc_step=(step+1)%trainer.grad_acc_steps==0,n_train_contexts=batch['num_contexts'],n_valid_contexts=valid['num_contexts'])
   # Complete this exact native JAX update before the next budget decision.
   jax.block_until_ready((trainer.state_neural_net,grads,logs))
   step_end_elapsed=time.monotonic()-beg
   with (out/'native_update_clock.jsonl').open('a') as clock:clock.write(json.dumps(dict(step=step+1,start_elapsed=step_start_elapsed,end_elapsed=step_end_elapsed,synchronized_update_seconds=time.monotonic()-step_tick,cap_seconds=cap))+'\n')
   if logging:
    clean={str(k):{str(n):float(v) for n,v in values.items()} for k,values in logs.items()};assert all(np.isfinite(v) for values in clean.values() for v in values.values());history.append(dict(step=step+1,native_logs=clean,elapsed=time.monotonic()-beg));save(step=step+1,elapsed_seconds=time.monotonic()-beg)
   if (step+1)%1000==0:
    tic=time.monotonic();vm=validate();validation_seconds+=time.monotonic()-tic
    if vm is not None:
     history.append(dict(step=step+1,validation_mean_rna_mse=vm))
     if vm<best:best=vm;best_params=trainer.state_neural_net.params;(out/'best_checkpoint.msgpack').write_bytes(to_bytes(best_params))
   if logging:(out/'training_trace.json').write_text(json.dumps(history,indent=2))
  actual_steps=int(trainer.state_neural_net.step);(out/'last_checkpoint.msgpack').write_bytes(to_bytes(trainer.state_neural_net.params));tic=time.monotonic();vm=validate();validation_seconds+=time.monotonic()-tic
  if vm is not None and vm<best:best=vm;best_params=trainer.state_neural_net.params;(out/'best_checkpoint.msgpack').write_bytes(to_bytes(best_params))
  record=dict(state,trial_version='sync_v3',synchronous_native_update_clock='native_update_clock.jsonl',timing_policy='Block on unchanged native JAX state/grads/logs after every update before next original wall-budget gate; clock includes original initialization/validation scope, no budget enlarged',steps=actual_steps,training_seconds=time.monotonic()-beg-validation_seconds,validation_seconds=validation_seconds,best_validation_mse=float(best) if np.isfinite(best) else None,stop_reason=stopped,convergence_claim='Native objective trace retained; fixed official10000 iterations or explicit budget cap, not an asserted gradient convergence',configuration=cfg.toDict(),history=history,native_source_sha256=sha(REPO/'cmonge/trainers/conditional_monge_trainer.py'),official_configuration_sha256=sha(REPO/'configs/conditional-monge-sciplex.yml'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,query_controls_used_for_hpo=False,embedding_provenance=str(embedding_path) if embedding_path else 'Known categorical LPS identity, no fabricated molecule',scope='Native generate_batch,PRNG splitting,compiled step_fn,optimizer/schedule,gradient accumulation,Monge/Sinkhorn losses and transport retained. Only orchestration adds wall budget/checkpoints/validation RNA metric. Raw256-gene branch, no AE or incompatible pretrained chemical checkpoint claim.')
  if a.phase=='repeat':
   if best_params is not None:trainer.state_neural_net=trainer.state_neural_net.replace(params=best_params)
   tic=time.monotonic();labels=np.asarray(panel['roles']['test']['labels'],dtype=str);prediction=np.asarray([predict(q['x'],label) for label in labels]);assert np.isfinite(prediction).all();np.savez_compressed(out/'predictions.npz',pred=prediction,labels=labels,genes=tr['genes'],query_control=q['x']);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,actual_jax_devices=[str(x) for x in jax.devices()]);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
