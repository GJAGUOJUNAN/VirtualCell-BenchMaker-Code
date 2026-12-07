"""Additional simple baselines; frozen validation selection precedes sealed test scoring."""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
F=Path(__file__).resolve().parents[1]
def load(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
panels=json.loads((F/'sources/Panel_Inventory.json').read_text());roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];track={x['dataset']:x['track'] for x in roster}
strategies={'A':['original_no_change','known_target_mean_or_additive_singles','query_anchored_full_or_half_additive_response'],'B':['original_no_change','known_stimulus_mean_or_additive_singles','query_anchored_response_transfer'],'C':['original_persistence_or_pooled_flanks','linear_training_time_mean_translation','half_linear_training_time_mean_translation'],'D':['original_no_change','known_intervention_training_mean','query_anchored_known_intervention_response']}
protocol=dict(scope='ADDITIONAL optimized baselines; compulsory original baselines unchanged',candidates_per_dataset=3,selection='Frozen validation condition/stage macro Mean RNA MSE only. No validation: precommit candidate0.',strategies=strategies,conditions='Same frozen train/val/query/test, genes, preprocessing and existing RNA endpoint. No test expression used for candidate selection.',distribution='Known-condition mean is a point baseline; additive/translated profiles preserve source-control residuals. Temporal linear means fit only training timepoints; translated output clamped nonnegative before any validation/test.',information='Training-condition mean uses observed treated/KO RNA; disclose input-information differences versus WT-only native models.',energy='Prediction arrays retained for later matched-original-protocol Energy comparisons; do not invent a single energy sample protocol across models.')
p=F/'baselines/optimized_baseline_protocol.json'
if p.exists():assert json.loads(p.read_text())==protocol
else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
choices=[];scores=[];started=time.monotonic()
for panel in panels:
 d=panel['dataset'];t=track[d];out=F/'baselines'/d;out.mkdir(exist_ok=True)
 tr=load(panel['roles']['train']['path']);val=load(panel['roles']['val']['path']);q=load(panel['roles']['query']['path']);n_genes=len(tr['genes'])
 ctrl=tr['x'][tr['label']=='control'] if t!='C' else None
 def source(label,donor='',validation=False):
  if t!='C':
   arr=val['x'][val['label']=='control'] if validation else q['x']
   return arr if len(arr) else ctrl
  if d=='D065':return q['x'][q['group'].astype(str)==donor]
  times=np.unique(tr['label']);return np.vstack([tr['x'][tr['label']==times[0]],tr['x'][tr['label']==times[-1]]]) if d=='D027' else tr['x'][tr['label']==times[-1]]
 def predict(candidate,label,donor='',validation=False):
  base=source(label,donor,validation);assert len(base)
  if candidate==0:return base.copy()
  if t=='C':
   times=np.unique(tr['label']).astype(float);means=np.array([tr['x'][tr['label']==x].astype(np.float64).mean(0) for x in times]);at=float(label)
   if times[0]<=at<=times[-1]:
    upper=min(np.searchsorted(times,at,side='right'),len(times)-1);lower=max(0,upper-1);fraction=(at-times[lower])/(times[upper]-times[lower]);target=means[lower]+fraction*(means[upper]-means[lower])
   else:
    design=np.c_[np.ones(len(times)),times-times.mean()];coef=np.linalg.lstsq(design,means,rcond=None)[0];target=np.array([1,at-times.mean()])@coef
   shift=(target-base.astype(np.float64).mean(0))*(1 if candidate==1 else .5)
   return np.maximum(0,base+shift).astype(np.float32)
  mask=tr['label'].astype(str)==str(label)
  if mask.any():
   target=tr['x'][mask].astype(np.float64).mean(0)
   if candidate==1:return target.astype(np.float32)[None]
   return np.maximum(0,base+target-ctrl.astype(np.float64).mean(0)).astype(np.float32)
  atoms=str(label).lower().split('+');known=np.char.lower(tr['label'].astype(str));assert len(atoms)>1 and all(np.any(known==a) for a in atoms),(d,label,'no invented treatment baseline')
  delta=sum(tr['x'][known==a].astype(np.float64).mean(0)-ctrl.astype(np.float64).mean(0) for a in atoms)
  # Original D036 additive uses query control as each single-effect anchor.
  if d=='D036':delta=sum(tr['x'][known==a].astype(np.float64).mean(0)-base.astype(np.float64).mean(0) for a in atoms)
  return np.maximum(0,base+delta*(1 if candidate==1 else .5)).astype(np.float32)
 def units(data):
  for label in sorted(set(data['label'])):
   if t!='C' and label=='control':continue
   if d=='D065':
    for donor in sorted(set(data['group'][data['label']==label].astype(str))):yield label,donor,(data['label']==label)&(data['group'].astype(str)==donor)
   else:yield label,'',data['label']==label
 metrics=[]
 for candidate in range(3):
  errors=[]
  for label,donor,mask in units(val):
   ar=predict(candidate,label,donor,True);truth=val['x'][mask];errors.append(float(np.mean((ar.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
  metrics.append(float(np.mean(errors)) if errors else None)
 selected=int(np.argmin(metrics)) if all(x is not None for x in metrics) else 0
 choice=dict(dataset=d,track=t,selected_candidate=selected,selected_name=strategies[t][selected],validation_mean_mse=metrics,validation_available=bool(len(val['x'])),validation_policy='Frozen validation only' if metrics[0] is not None else 'No frozen validation; original candidate0 precommitted; no tuning',training_sha256=sha(Path(panel['roles']['train']['path'])),validation_sha256=sha(Path(panel['roles']['val']['path'])),test_expression_loaded_during_selection=False,protocol_sha256=sha(p))
 locked=out/'selection.json'
 if locked.exists():assert json.loads(locked.read_text())==choice,'Frozen validation selection changed'
 else:locked.write_text(json.dumps(choice,ensure_ascii=False,indent=2))
 # Only AFTER committing selection may test expression be opened for evaluation.
 test=load(panel['roles']['test']['path']);arrays={'genes':tr['genes']};index=[]
 for i,(label,donor,mask) in enumerate(units(test)):
  baseline=predict(0,label,donor);optimized=predict(selected,label,donor);truth=test['x'][mask]
  unit=(f'{float(label):g}' if t=='C' else str(label))+(':'+donor if donor else '')
  old_error=float(np.mean((baseline.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2));opt_error=float(np.mean((optimized.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2))
  candidate_arrays=[predict(c,label,donor) for c in range(3)]
  candidate_errors=[float(np.mean((ar.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)) for ar in candidate_arrays]
  for c,ar in enumerate(candidate_arrays):arrays['candidate'+str(c)+'_'+str(i)]=ar
  arrays['original_'+str(i)]=baseline;arrays['optimized_'+str(i)]=optimized
  index.append(dict(unit=unit,stage=float(label) if t=='C' else '',donor=donor,array_index=i,original_rows=len(baseline),optimized_rows=len(optimized)))
  scores.append(dict(dataset=d,track=t,unit=unit,stage=float(label) if t=='C' else '',donor=donor,original_baseline_mse=old_error,optimized_baseline_mse=opt_error,candidate0_mse=candidate_errors[0],candidate1_mse=candidate_errors[1],candidate2_mse=candidate_errors[2],candidate_reporting_policy='All predeclared candidates shown; test performance never changes locked validation/default choice',selected_candidate=selected,selected_name=choice['selected_name'],selection_sha256=sha(locked),test_sha256=sha(Path(panel['roles']['test']['path'])),genes=len(tr['genes'])))
 temp=out/'predictions.npz.tmp'
 with temp.open('wb') as stream:np.savez_compressed(stream,**arrays)
 temp.replace(out/'predictions.npz');index_temp=out/'prediction_index.json.tmp';index_temp.write_text(json.dumps(index,indent=2));index_temp.replace(out/'prediction_index.json');choices.append(choice)
df=pd.DataFrame(scores);df.to_csv(F/'baselines/Baseline15_Endpoint_Results.csv',index=False,encoding='utf-8-sig')
(F/'baselines/Baseline15_Selections.json').write_text(json.dumps(choices,ensure_ascii=False,indent=2))
comparisons=[]
for item in roster:
 if item['status']!='REAL_PREDICTION_SCORED':continue
 run=Path(item['run_path']);rows=pd.read_csv(run/'scores.csv',dtype=str).fillna('')
 for _,row in rows.iterrows():
  if item['track']=='C':
   if 'stage' in row:unit=f'{float(row.stage):g}'+(':'+row.donor if row.donor else '')
   else:
    bits=row['label'].split(':');unit=f'{float(bits[0]):g}'+(':'+bits[1] if len(bits)>1 else '')
  else:unit=row.get('condition') or row['label']
  matching=df[(df.dataset==item['dataset'])&(df.unit==unit)];assert len(matching)==1
  baseline=matching.iloc[0];old=float(row.get('no_change_mse') or row.get('baseline_mean_mse') or row['persistence_mean_mse'])
  assert np.isclose(old,baseline.original_baseline_mse,rtol=2e-5,atol=2e-6),(item['dataset'],unit,old,baseline.original_baseline_mse)
  error=float(row.get('mean_expression_mse') or row['mean_mse'])
  comparisons.append(dict(dataset=item['dataset'],model=item['model'],track=item['track'],unit=unit,stage=baseline.stage,historical_model_mse=error,original_baseline_mse=old,optimized_baseline_mse=baseline.optimized_baseline_mse,skill_vs_original=1-error/old if old>0 else None,skill_vs_optimized=1-error/baseline.optimized_baseline_mse if baseline.optimized_baseline_mse>0 else None,historical_score_path=str(run/'scores.csv'),optimized_selection_sha256=baseline.selection_sha256))
pd.DataFrame(comparisons).to_csv(F/'baselines/Historical92_vs_Optimized_Baseline_Endpoints.csv',index=False,encoding='utf-8-sig')
(F/'baselines/status.json').write_text(json.dumps(dict(status='ADDITIONAL_BASELINES_FIT_ON_TRAIN_VALIDATION_SELECTED_TEST_SCORED',datasets=len(choices),historical_matrices=len({(x['dataset'],x['model']) for x in comparisons}),seconds=time.monotonic()-started,original_baselines_verified=True,fair_model_reassessment_complete=False),indent=2))
print('OPTIMIZED_BASELINES_EXECUTED',len(choices),'datasets; original baseline errors verified for92 historical matrices')
