"""Derive animal-aware input/output adapters from frozen native implementations.

No model equations, capacities, losses, optimizers or samplers are replaced.
The changed validation unit is mouse x target; query cell sets never mix mice.
"""
import ast, hashlib, json, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
SOURCES=REPO/'training_snapshot/code'
FILES={
 'GEARS':{'cpu':'gears_native_cpu_trial_v2.py'},
 'GPerturb':{'npu':'gperturb_native_trial_v2.py','cpu':'gperturb_native_cpu_trial_v3.py'},
 'State':{'npu':'state_native_trial_v2.py','cpu':'state_native_cpu_trial_v3.py'},
 'Squidiff':{'npu':'squidiff_native_trial_v3.py','cpu':'squidiff_native_cpu_trial_v4.py'},
 'scDFM':{'npu':'scdfm_native_trial_v3.py','cpu':'scdfm_native_cpu_trial_v4.py'},
 'PerturbNet':{'cpu':'perturbnet_native_trial_v2.py'},
}

HELPERS='''  def external_query_prediction(data, labels):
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
'''

BATCHED_QUERY='''  def external_query_prediction(data, labels):
   # These native models act on independent cells. Batch rows for throughput;
   # their sampler and per-cell conditions are unchanged. State never uses this.
   source=np.tile(data['x'],(len(labels),1));condition=np.repeat(np.asarray(labels),len(data['x']))
   output=external_predict_labeled(source,condition)
   return output.reshape(len(labels),len(data['x']),len(tr['genes']))
'''

SQUID_LABELED='''  def external_predict_labeled(source,labels):
   ema.eval();result=[];limit=256 if next(ema.parameters()).device.type=='npu' else 64
   with torch.no_grad():
    for start in range(0,len(source),limit):
     ar=torch.tensor(source[start:start+limit],device=dev);condition=torch.tensor(encode(labels[start:start+limit]),device=dev)
     semantic=ema.encoder(ar,label=None,drug_dose=condition,control_feature=ar)
     p=diffusion.ddim_sample_loop(ema,shape=(len(ar),len(tr['genes'])),model_kwargs={'z_mod':semantic},device=torch.device(dev),clip_denoised=False);result.append(p.cpu().numpy())
   return np.vstack(result)
'''

SCDFM_LABELED='''  def external_predict_labeled(source,labels):
   model.eval();result=[];limit=256 if next(model.parameters()).device.type=='npu' else 48
   for start in range(0,len(source),limit):
    ar=torch.tensor(source[start:start+limit],device=dev);pid=torch.cat([perturb(label,1,dev) for label in labels[start:start+limit]])
    p=native_scope['generate_sample'](native_scope['wrapped_vf'],ar,pid,model,gene_ids.to(dev),gene_ids.to(dev),steps=20,method='rk4');result.append(p.cpu().numpy())
   return np.vstack(result)
'''

def replace_one(text, old, new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new)

def replace_function(text,name,code):
    nodes=[n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1,(name,len(nodes))
    n=nodes[0];lines=text.splitlines(True)
    return ''.join(lines[:n.lineno-1])+code+''.join(lines[n.end_lineno:])

def sha(data):return hashlib.sha256(data).hexdigest()

def main():
    dest=ROOT/'adapters';dest.mkdir(exist_ok=True);rows=[]
    lease=ROOT.parent/'sources/adapter_snapshots/temporal_native_v1/code/resource_lease.py'
    shutil.copyfile(lease,dest/'resource_lease.py')
    for model,backends in FILES.items():
        for backend,filename in backends.items():
            source=SOURCES/filename;text=source.read_text(encoding='utf-8');original=text
            if model!='PerturbNet':
                predictor="  def external_predict(source,label):return predicted([label],np.zeros(len(tr['genes']),dtype=np.float32))[0]+source\n" if model=='GPerturb' else '  def external_predict(source,label):return predict(source,label)\n'
                text=replace_function(text,'validate',predictor+HELPERS)
                if model in ['Squidiff','scDFM']:
                    text=replace_function(text,'external_query_prediction',BATCHED_QUERY)
                    text=replace_one(text,'  def validate():\n',(SQUID_LABELED if model=='Squidiff' else SCDFM_LABELED)+'  def validate():\n')
            if model=='GEARS':
                start=text.index("  prior_path=Path('/home/gja/");stop=text.index("  with prior_path.open",start)
                text=text[:start]+"  prior_path=Path(panel['mouse_GO_prior'])\n"+text[stop:]
                text=replace_one(text,"np.asarray([predict(q['x'],s).mean(0,keepdims=True) for s in supported])","external_query_prediction(q,supported)")
            elif model=='GPerturb':
                text=replace_one(text,"prediction=predicted(labels,query['x'].mean(0))","prediction=external_query_prediction(query,labels)")
                text=replace_one(text,"pred=prediction[:,None,:]","pred=prediction")
            elif model=='State':
                text=replace_one(text,"outputs=[predict(q['x'],label) for label in labels]","outputs=external_query_prediction(q,labels)")
            elif model in ['Squidiff','scDFM']:
                text=replace_one(text,"np.asarray([predict(q['x'],s) for s in requested])","external_query_prediction(q,requested)")
            else:
                text=replace_one(text,"cr=R/'continuation_audit/native_counts'/a.dataset","cr=Path(panel['native_counts'])")
                old="  for target in sorted(set(map(str,val['label']))-{'control'}):\n   p=predict(target,min(128,len(ctrl)));truth=val['x'][val['label']==target];errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))\n"
                new="  for animal in sorted(set(map(str,val['mouse']))):\n   for target in sorted(set(map(str,val['label']))-{'control'}):\n    p=predict(target,32);truth=val['x'][(val['mouse']==animal)&(val['label']==target)];assert len(truth)==32;errors.append(float(np.mean((p.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))\n"
                text=replace_one(text,old,new)
            if backend=='npu' and model!='State':
                text=replace_one(text,'a=ap.parse_args()',"ap.add_argument('--parity-only',action='store_true');a=ap.parse_args()")
                marker='torch.npu.empty_cache();torch.manual_seed(a.seed)'
                if marker in text:
                    text=replace_one(text,marker,"torch.npu.empty_cache()\n  if a.parity_only:save(status='PARITY_PASS');return\n  torch.manual_seed(a.seed)")
                else:
                    marker='del probe,loss,nloss;torch.npu.empty_cache()'
                    text=replace_one(text,marker,marker+"\n  if a.parity_only:save(status='PARITY_PASS');return")
            # Attach original query IDs explicitly. This is provenance, not RNA input.
            if 'query_control=q[' in text:
                text=text.replace("query_control=q['x']","query_control=q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse']")
            if 'query_control=query[' in text:
                text=text.replace("query_control=query['x']","query_control=query['x'],query_cell_id=query['cell_id'],query_mouse=query['mouse']")
            compile(text,str(source),'exec');path=dest/(model+'_'+backend+'.py');path.write_text(text,encoding='utf-8',newline='\n')
            rows.append(dict(model=model,backend=backend,file=path.name,frozen_source=str(source.relative_to(REPO)),frozen_sha256=sha(source.read_bytes()),adapted_sha256=sha(path.read_bytes()),
              changed='Species prior input if needed; animal-aware validation and explicit query identities; optional backend-only probe. State attention sets stay within animal. Pointwise Squidiff/scDFM inference batches independent cells (NPU limit256), retaining full native1000DDIM/20RK4 samplers. Native model, loss, optimizer, scheduler and training caps retained.',
              native_sampler_preserved=True,model_outcome_selection=False))
    (dest/'provenance.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(dict(adapters=len(rows),compiled=True,formal_training_started=False)))

if __name__=='__main__':main()
