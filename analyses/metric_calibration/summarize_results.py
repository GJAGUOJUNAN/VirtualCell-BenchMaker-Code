import os
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
H=Path(os.environ.get('VC_CALIBRATION_ROOT',str(Path(__file__).resolve().parent)));R=H/'collected/results';O=H/'summary';O.mkdir(exist_ok=True)
datasets=['D007','D012','D015','D029','D036','D045','D048','D054'];metrics=['MSE','WMSE','Recall','Direction','Amplitude','Pearson_delta']
frames=[pd.read_csv(R/(d+'_model_scores.csv')) for d in datasets]
if (R/'extra_model_scores.csv').exists():frames.append(pd.read_csv(R/'extra_model_scores.csv'))
scores=pd.concat(frames,ignore_index=True)
scores.to_csv(O/'all_macro_scores.csv.gz',index=False,compression='gzip')
reg=pd.concat([pd.read_csv(R/(d+'_original_regression.csv')) for d in datasets],ignore_index=True)
original_path=Path(os.environ.get('VC_ORIGINAL_RESPONSE_CSV',str(H/'frozen_profiles/original_response_repeat_summary.csv')))
original=pd.read_csv(original_path);original=original[np.isclose(original.fraction,.05)].copy()
merged=reg.merge(original,on=['dataset','board','model','seed'],validate='one_to_one');assert len(merged)==348
err=float(np.max(np.abs(merged.mse_improvement-merged.overall_mse_gain_pct)));assert err<1e-9,err
original_rows=[]
for (d,b,m),g in original.groupby(['dataset','board','model']):
 assert len(g)==3
 original_rows.append({'dataset':d,'board':b,'model':m,'original_MSE':bool((g.overall_mse_gain_pct>0).all()),'original_Recall':bool((g.model_recall>g.baseline_recall).all()),'original_Direction':bool((g.model_direction>g.baseline_direction).all()),'original_Amplitude':bool((g.model_response_mse<g.baseline_response_mse).all())})
orig=pd.DataFrame(original_rows);orig['original_joint']=orig[['original_Recall','original_Direction','original_Amplitude']].all(axis=1)
assert len(orig)==116 and orig.original_MSE.sum()==24 and orig.original_joint.sum()==16 and (orig.original_MSE&orig.original_joint).sum()==6
orig.to_csv(O/'original116_decisions.csv',index=False)
seed=scores.groupby(['dataset','board','model','seed','scheme','cutoff','metric'],as_index=False).agg(model_score=('model_score','mean'),baseline_score=('baseline_score','mean'),split_count=('repetition','size'),conditions_min=('conditions','min'),conditions_max=('conditions','max'),scope_variants=('eligible_condition_sha256','nunique'))
seed['higher_better']=seed.metric.isin(['Recall','Direction','Pearson_delta'])
seed['finite_pair']=np.isfinite(seed.model_score)&np.isfinite(seed.baseline_score)
seed['gain']=np.where(seed.higher_better,seed.model_score-seed.baseline_score,seed.baseline_score-seed.model_score)
seed['improved']=seed.finite_pair&(seed.gain>0)
seed['percent_improvement']=np.where(~seed.higher_better&seed.finite_pair&(seed.baseline_score>0),100*(1-seed.model_score/seed.baseline_score),np.nan)
seed.to_csv(O/'seed_level_scores.csv',index=False)
decisions=[]
for key,g in seed.groupby(['dataset','board','model','scheme','cutoff']):
 row=dict(zip(['dataset','board','model','scheme','cutoff'],key))
 for metric in metrics:
  x=g[g.metric==metric];valid=len(x)==3 and x.seed.nunique()==3 and bool(x.finite_pair.all())
  row[metric+'_evaluable']=valid;row[metric+'_advantage']=bool(valid and x.improved.all());row[metric+'_gain_mean']=x.gain.mean();row[metric+'_gain_min']=x.gain.min();row[metric+'_gain_max']=x.gain.max()
 row['joint_evaluable']=all(row[m+'_evaluable'] for m in ['Recall','Direction','Amplitude'])
 row['joint_advantage']=row['joint_evaluable'] and all(row[m+'_advantage'] for m in ['Recall','Direction','Amplitude'])
 row['conditions_min']=int(g.conditions_min.min());row['conditions_max']=int(g.conditions_max.max());decisions.append(row)
dec=pd.DataFrame(decisions);dec=dec.merge(orig,on=['dataset','board','model'],how='left',validate='many_to_one');dec.to_csv(O/'all_model_decisions.csv',index=False)
counts=[]
for (scheme,cutoff),g in dec.groupby(['scheme','cutoff']):
 valid=g[g.MSE_evaluable&g.WMSE_evaluable&g.joint_evaluable]
 counts.append({'scheme':scheme,'cutoff':int(cutoff),'total_combinations':len(g),'paired_evaluable':len(valid),'mse_advantages':int(valid.MSE_advantage.sum()),'wmse_advantages':int(valid.WMSE_advantage.sum()),'joint_advantages':int(valid.joint_advantage.sum()),'mse_joint_overlap':int((valid.MSE_advantage&valid.joint_advantage).sum()),'wmse_joint_overlap':int((valid.WMSE_advantage&valid.joint_advantage).sum()),'mse_to_wmse_gain':int((~valid.MSE_advantage&valid.WMSE_advantage).sum()),'mse_to_wmse_loss':int((valid.MSE_advantage&~valid.WMSE_advantage).sum())})
counts=pd.DataFrame(counts);counts.to_csv(O/'decision_overlap_counts.csv',index=False)
heat=[];condition_tables=[];raw_diagnostics=[]
for d in datasets:
 cal=pd.read_csv(R/(d+'_calibration.csv.gz'))
 assert set(cal.metric)==set(metrics)
 # Separate source conditions from technical split repetitions and orientations.
 base=cal[(cal.scheme=='two_way')&(cal.weights=='truth_weights')&(cal.minimum_part_cells>=10)]
 for (pos,neg,metric),g in base.groupby(['positive','negative','metric']):
  finite=np.isfinite(g.positive_score)&np.isfinite(g.negative_score)
  x=g[finite].copy()
  group=x.groupby('condition').agg(drf_author=('drf_author','mean'),drf_unclipped_epsilon=('drf_unclipped_epsilon','mean'),drf_raw=('drf_raw','mean'),positive_win_fraction=('win','mean'),denominator_median=('denominator','median'))
  group=group.reset_index();group.insert(0,'dataset',d);group.insert(1,'positive',pos);group.insert(2,'negative',neg);group.insert(3,'metric',metric);condition_tables.append(group)
  heat.append({'dataset':d,'positive':pos,'negative':neg,'metric':metric,'count_eligible_conditions':g.condition.nunique(),'metric_valid_conditions':x.condition.nunique(),'finite_technical_pairs':int(finite.sum()),'undefined_technical_pairs':int((~finite).sum()),'mean_DRF':group.drf_author.mean(),'median_DRF':group.drf_author.median(),'mean_unclipped_epsilon_DRF':group.drf_unclipped_epsilon.mean(),'median_raw_DRF':group.drf_raw.median(),'positive_win_fraction':group.positive_win_fraction.mean(),'negative_type':'query_control_mean' if neg=='query_control_mean' else ';'.join(sorted(set(pd.read_csv(R/(d+'_negative_controls.csv')).negative_type)))})
  row={'dataset':d,'positive':pos,'negative':neg,'metric':metric,'finite_technical_pairs':len(x),'raw_finite_pairs':int(np.isfinite(x.drf_raw).sum()),'negative_raw_pairs':int((x.drf_raw<0).sum()),'clipped_pairs':int((np.abs(x.drf_unclipped_epsilon)>1).sum()),'raw_min':x.drf_raw.min(),'raw_median':x.drf_raw.median(),'raw_max':x.drf_raw.max()}
  for col in ['small_1e8','small_1e6','small_1e4','small_1e3','small_relative']:row[col]=int(x[col].sum())
  raw_diagnostics.append(row)
pd.DataFrame(heat).to_csv(O/'calibration_dataset_summary.csv',index=False)
pd.concat(condition_tables,ignore_index=True).to_csv(O/'calibration_condition_summary.csv',index=False)
pd.DataFrame(raw_diagnostics).to_csv(O/'drf_numerical_diagnostics.csv',index=False)
coverage=pd.concat([pd.read_csv(R/(d+'_split_coverage.csv')) for d in datasets],ignore_index=True);coverage.to_csv(O/'all_split_coverage.csv.gz',index=False,compression='gzip')
negative=pd.concat([pd.read_csv(R/(d+'_negative_controls.csv')) for d in datasets],ignore_index=True);negative.to_csv(O/'negative_control_sources.csv',index=False)
receipt={'original348_mse_max_absolute_difference':err,'original_combinations':116,'original_mse_advantages':24,'original_joint_advantages':16,'original_overlap':6,'new_scenarios':counts.to_dict(orient='records'),'scope_variants_max':int(seed.scope_variants.max()),'dataset_count':8,'scientific_interpretation':'Post hoc technical calibration; no biological-generalization claim. Query-control DE contrast and target-excluded/fallback mean are explicit adaptations, not full reproduction of the Miller benchmark.'}
(O/'summary.json').write_text(json.dumps(receipt,indent=2,allow_nan=False));print(json.dumps(receipt))
if (R/'extra_vsrest_calibration.csv.gz').exists():
 extra=pd.read_csv(R/'extra_vsrest_calibration.csv.gz')
 cond=extra.groupby(['dataset','condition','positive','metric'],as_index=False).agg(mean_DRF=('drf_author','mean'),raw_DRF=('drf_raw','mean'),win_fraction=('win','mean'))
 cond.to_csv(O/'vsrest_condition_summary.csv',index=False)
 cond.groupby(['dataset','positive','metric'],as_index=False).agg(mean_DRF=('mean_DRF','mean'),raw_DRF_median=('raw_DRF','median'),win_fraction=('win_fraction','mean'),conditions=('condition','nunique')).to_csv(O/'vsrest_dataset_summary.csv',index=False)
