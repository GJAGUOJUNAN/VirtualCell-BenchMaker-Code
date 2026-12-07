"""Full native CRISP on genuine paired human donor/celltype inputs, no external HPO."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'runs/Fergusson2025_CRISP_v1'
FROZEN=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
PYTHON=Path('/home/gja/最终版_Benchmark_运行环境/envs/vc_crisp/bin/python')


def adapt(source):
    old="  if a.dataset!='D015':"
    assert source.count(old)==1;source=source.replace(old,'  if False: # Actual categorical LMQ stimulus; no molecular descriptor claimed')
    old="  model=native.PertAE(len(tr['genes']),len(conditions),1,[0]"
    new="  celltypes=sorted(set(tr['celltype'].astype(str)));assert len(celltypes)==8;celltype_id={c:i for i,c in enumerate(celltypes)}\n  model=native.PertAE(len(tr['genes']),len(conditions),len(celltypes),[0]"
    assert source.count(old)==1;source=source.replace(old,new)
    old="  x=torch.tensor(tr['x']);fm=torch.tensor(features['train_features']);paired=fm.clone();paired[~torch.tensor(ctrl)]=fm[ctrl].mean(0);drug=torch.tensor([idx[s] for s in labels]);dose=torch.tensor((~ctrl).astype(np.float32));ct=torch.zeros(len(x),dtype=torch.long);degs=torch.zeros_like(x,dtype=torch.bool)"
    new="""  x=torch.tensor(tr['x']);fm=torch.tensor(features['train_features']);paired=fm.clone();drug=torch.tensor([idx[s] for s in labels]);dose=torch.tensor((~ctrl).astype(np.float32));ct=torch.tensor([celltype_id[str(c)] for c in tr['celltype']],dtype=torch.long);degs=torch.zeros_like(x,dtype=torch.bool)
  for unit in sorted(set(tr['unit'])):
   group=tr['unit']==unit;source_mask=group&ctrl;target_mask=group&~ctrl;assert source_mask.any() and target_mask.any();paired[torch.tensor(target_mask)]=fm[torch.tensor(source_mask)].mean(0)
"""
    assert source.count(old)==1;source=source.replace(old,new)
    old="  for s in set(labels)-{'control'}:\n   mask=labels==s;p=ttest_ind(tr['x'][mask],tr['x'][ctrl],axis=0,equal_var=False).pvalue;p=np.nan_to_num(p,nan=1.);order=np.argsort(p);adj=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];selected=np.zeros(len(p),bool);selected[order]=adj<.05;degs[torch.tensor(mask)]=torch.tensor(selected)"
    new="""  for kind in celltypes:
   kind_mask=tr['celltype']==kind
   for s in set(labels)-{'control'}:
    mask=(labels==s)&kind_mask;control_mask=ctrl&kind_mask;p=ttest_ind(tr['x'][mask],tr['x'][control_mask],axis=0,equal_var=False).pvalue;p=np.nan_to_num(p,nan=1.);order=np.argsort(p);adj=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];selected=np.zeros(len(p),bool);selected[order]=adj<.05;degs[torch.tensor(mask)]=torch.tensor(selected)
"""
    assert source.count(old)==1;source=source.replace(old,new)
    old="['pooled_c'+str(idx[s]) for s in labels]"
    assert source.count(old)==1;source=source.replace(old,"['ct'+str(celltype_id[str(c)])+'_c'+str(idx[s]) for c,s in zip(tr['celltype'],labels)]")
    start=source.index('  def validate():');stop=source.index('  for epoch in range(26):',start)
    source=source[:start]+"""  def validate():
   errors=[];rng=torch.get_rng_state();torch.manual_seed(77129)
   for unit in sorted(set(val['unit'])):
    control=(val['unit']==unit)&(val['label']=='control');target=(val['unit']==unit)&(val['label']!='control');assert control.any() and target.any();label,=set(val['label'][target]);p=predict(val['x'][control],features['val_features'][control],str(label));errors.append(float(np.mean((p.astype(np.float64).mean(0)-val['x'][target].astype(np.float64).mean(0))**2)))
   assert len(errors)==16;torch.set_rng_state(rng);return float(np.mean(errors))
"""+source[stop:]
    source=source.replace("history=[];steps=0;best=float('inf');exhausted=False","history=[];steps=0;best=float('inf');exhausted=False;native_train_s=0.;native_validation_s=0.")
    source=source.replace('if steps and charge+time.monotonic()-beg>=cap:', 'if charge+time.monotonic()-beg>=cap:')
    source=source.replace("    neg=negative[ix];kw=dict(","    step_tick=time.monotonic();neg=negative[ix];kw=dict(")
    source=source.replace("steps+=1\n   model.scheduler_autoencoder", "steps+=1;native_train_s+=time.monotonic()-step_tick\n   model.scheduler_autoencoder")
    source=source.replace("   vm=validate() if (epoch==15 or epoch==25 or exhausted) else None", "   val_tick=time.monotonic();vm=validate() if (epoch==15 or epoch==25 or exhausted) else None;native_validation_s+=time.monotonic()-val_tick")
    old="  record.update(total_seconds="
    new="  record.update(native_optimizer_update_seconds=native_train_s,validation_seconds=native_validation_s,charged_preparation_and_head_seconds=charge+record['training_seconds'],training_seconds_scope='Head fit wall including init and validation, inherited frozen CRISP definition; isolated optimizer interval recorded separately',celltype_context=celltypes,paired_control_scope='Same actual donor and celltype control mean, not same-cell intervention pairs',condition_encoding='Actual categorical LMQ native embedding; eight author-derived celltypes; no invented molecular structure');record.update(total_seconds="
    assert source.count(old)==1;source=source.replace(old,new)
    compile(source,'crisp_external.py','exec');return source


def main():
    status_path=ROOT/'fergusson_crisp_run_status.json';assert not status_path.exists()
    design=json.loads((ROOT/'protocol/design.json').read_text());assert not design['external_hpo']
    inventory=json.loads((WORK/'sources/Panel_Inventory.json').read_text())
    for panel in inventory:
        receipt=json.loads((WORK/'runtime/cache/CRISP_scGPT'/panel['dataset']/'receipt.json').read_text())
        assert receipt['cold_encoding_seconds']<1800 and receipt['cells_removed']==0
    original=(FROZEN/'code/crisp_native_trial_v6.py').read_text();code=WORK/'code/crisp_external.py';code.write_text(adapt(original))
    (WORK/'sources/adapter_provenance.json').write_text(json.dumps(dict(
        original_sha256=hashlib.sha256(original.encode()).hexdigest(),adapted_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
        change='Native categorical LMQ input, actual eight-celltype output head, within-donor/celltype paired basal features and validation hierarchy; full original source cells and RNA. Exact native model/loss/update/scheduler bodies retained. Strict budget check before first and later updates; measured optimizer/validation intervals added.',
        native_api='PertAE, sample_neg, AFMSE/MMD/contrastive/celltype/KL unchanged',feature_cost='Full official512D scGPT, actual validated backend cost charged to everyfit even on cache hit',
        exposure='Previous CMonge outcomes on this original study known; no previous CRISP score or test-based selection; scGPT pretraining exposure unknown'),indent=2))
    candidate=design['inherited_configurations']['CRISP']['candidate'];assert candidate==0
    state=dict(status='FORMAL_TRAINING',model='CRISP',study='Fergusson2025',planned_fits=9,completed=[],seeds=[11017,22039,33071],folds=3,started_unix=time.time(),test_scores_opened=False)
    status_path.write_text(json.dumps(state,indent=2))
    def worker(fold,seed):
        dataset=f'EVB_Fergusson2025_F{fold}';out=WORK/'runs/budget'/(dataset+'_CRISP')/f'repeat_c{candidate}_s{seed}';out.mkdir(parents=True,exist_ok=True)
        command=[str(PYTHON),str(code),'--dataset',dataset,'--board','budget','--phase','repeat','--candidate',str(candidate),'--seed',str(seed)]
        env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8');started=time.time()
        with (out/'execution.log').open('a') as log:
            p=subprocess.Popen(command,cwd=WORK,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (out/'process.json').write_text(json.dumps(dict(pid=p.pid,command=command,started_unix=started)));exit_=p.wait()
        return dict(fold=fold,seed=seed,exit_code=exit_,wall_seconds=time.time()-started,status='PREDICTION_COMPLETE' if exit_==0 and (out/'fit.json').exists() and (out/'predictions.npz').exists() else 'FAILED_REVIEW_REQUIRED')
    with ThreadPoolExecutor(max_workers=4) as executor:
        for future in as_completed([executor.submit(worker,f,s) for s in state['seeds'] for f in range(3)]):
            result=future.result();state['completed'].append(result);status_path.write_text(json.dumps(state,indent=2));print(json.dumps(result),flush=True)
    state['status']='PREDICTIONS_COMPLETE' if all(r['status']=='PREDICTION_COMPLETE' for r in state['completed']) else 'REVIEW_REQUIRED';status_path.write_text(json.dumps(state,indent=2))
    if state['status']=='PREDICTIONS_COMPLETE':subprocess.run([str(PYTHON),str(ROOT/'code/score_fergusson_crisp.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
