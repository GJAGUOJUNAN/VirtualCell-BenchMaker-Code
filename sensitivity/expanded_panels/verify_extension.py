"""Offline checks of saved extension profiles and decisions; never trains models."""
from pathlib import Path
from collections import defaultdict
import csv,json,math,sys
import numpy as np
HERE=Path(__file__).resolve().parent;DATA=HERE/'results'
def rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(path):
 with np.load(path,allow_pickle=False) as z:return dict(z)
def close(a,b):
 if a in ['',None]:assert b is None or not np.isfinite(b),(a,b)
 else:assert b is not None and np.isclose(float(a),b,rtol=1e-10,atol=1e-10),(a,b)
def endpoints(pred,truth,control,baseline,fraction):
 mse=float(np.mean((pred-truth)**2));bm=float(np.mean((baseline-truth)**2));k=math.ceil(truth.shape[1]*fraction);out=[]
 for array in [pred,baseline]:
  scores=[]
  for observed,estimated in zip(truth-control,array-control):
   a=np.argsort(-np.abs(observed),kind='stable')[:k];a=a[observed[a]!=0];b=np.argsort(-np.abs(estimated),kind='stable')[:k];b=b[estimated[b]!=0]
   scores.append([len(set(a)&set(b))/len(a),np.mean(np.sign(observed[a])==np.sign(estimated[a])),np.mean((observed[a]-estimated[a])**2)] if len(a) else [np.nan]*3)
  out.append(np.nanmean(scores,axis=0))
 m,b=out
 return dict(model_mse=mse,baseline_mse=bm,mse_ratio=mse/bm,mse_improvement_percent=100*(1-mse/bm),model_recall=m[0],baseline_recall=b[0],recall_gain_pp=100*(m[0]-b[0]),model_direction=m[1],baseline_direction=b[1],direction_gain_pp=100*(m[1]-b[1]),model_amplitude_mse=m[2],baseline_amplitude_mse=b[2],amplitude_mse_ratio=m[2]/b[2] if b[2]>0 else None)
def correlation(a,b):
 return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
def ranks(a):
 a=np.asarray(a);order=np.argsort(a,kind='stable');r=np.empty(len(a),dtype=float);start=0
 while start<len(a):
  end=start+1
  while end<len(a) and a[order[end]]==a[order[start]]:end+=1
  r[order[start:end]]=(start+end-1)/2;start=end
 return r
def verify_gene():
 root=DATA/'gene_sensitivity';summary=json.loads((root/'summary.json').read_text());assert summary['status']=='COMPLETED' and summary['new_fits']==36 and summary['failed_fits']==0
 profiles={}
 for p in (root/'profiles').glob('*.npz'):
  d,g,m,s=p.stem.split('_');v=load(p);key=(d,int(g),m,int(s));profiles[key]=v
  shape=v['prediction'].shape;assert shape==(len(v['labels']),int(g)) and len(set(v['genes']))==int(g)
  for name in ['prediction','truth','control','baseline']:assert v[name].shape==shape and np.isfinite(v[name]).all()
 assert len(profiles)==48
 pathways={}
 for line in (HERE/'hallmark2026.1.gmt').read_text().splitlines():
  name,_,*genes=line.split('\t');pathways[name]=set(genes)
 coverage=rows(root/'program_coverage.csv');assert len(coverage)==400
 eligibility={}
 for (d,g,m,s),v in profiles.items():
  key=(d,g)
  if key in eligibility:continue
  names=list(v['symbols']);unique={n:i for i,n in enumerate(names) if n and names.count(n)==1};eligibility[key]={}
  for name,genes in pathways.items():
   ids=[unique[n] for n in sorted(set(unique)&genes)];ok=len(ids)>=10 and len(ids)/len(genes)>=.1
   r=next(r for r in coverage if r['dataset']==d and int(r['genes'])==g and r['program']==name);assert int(r['measured_unique_genes'])==len(ids) and (r['eligible']=='True')==ok
   if ok:eligibility[key][name]=ids
 programs=rows(root/'program_seed_metrics.csv')
 for row in programs:
  d,g,m,s=row['dataset'],int(row['genes']),row['model'],int(row['seed']);v=profiles[d,g,m,s];ids=eligibility[d,g][row['program']];z=[((v[k]-v['control'])[:,ids]/v['scale'][ids]).mean(1) for k in ['prediction','truth','baseline']]
  close(row['model_program_mse'],float(np.mean((z[0]-z[1])**2)));close(row['baseline_program_mse'],float(np.mean((z[2]-z[1])**2)))
 checked=0
 for row in rows(root/'seed_metrics.csv'):
  d,g,m,s=row['dataset'],int(row['genes']),row['model'],int(row['seed']);v=profiles[d,g,m,s];p,t,c,b=[v[k] for k in ['prediction','truth','control','baseline']]
  if row['scope']=='original256_projection':
   old=profiles[d,256,m,s];index={str(x):i for i,x in enumerate(v['genes'])};cols=[index[str(x)] for x in old['genes']];p,t,c=[x[:,cols] for x in [p,t,c]];b=old['baseline']
  for field,value in endpoints(p,t,c,b,float(row['response_fraction'])).items():close(row[field],value)
  checked+=1
 assert checked==168
 fixed=rows(root/'fixed_prediction_gene_space_metrics.csv');assert len(fixed)==96
 for row in fixed:
  d,g,m,s=row['dataset'],int(row['trained_genes']),row['model'],int(row['seed']);v=profiles[d,g,m,s];small=profiles[d,int(row['evaluation_genes']),m,s];index={str(x):i for i,x in enumerate(v['genes'])};cols=[index[str(x)] for x in small['genes']];p,t,c,b=[v[k][:,cols] for k in ['prediction','truth','control','baseline']]
  for field,value in endpoints(p,t,c,b,float(row['response_fraction'])).items():close(row[field],value)
 decisions=rows(root/'all_seed_decisions.csv');metrics=rows(root/'seed_metrics.csv');assert len(decisions)==32
 for row in decisions:
  cases=[x for x in metrics if all(x[k]==row[k] for k in ['dataset','genes','model','response_fraction']) and x['scope']=='full_panel'];assert len(cases)==3
  flags={'mse_win':all(float(x['mse_ratio'])<1 for x in cases),'recall_win':all(float(x['recall_gain_pp'])>0 for x in cases),'direction_win':all(float(x['direction_gain_pp'])>0 for x in cases),'amplitude_win':all(float(x['amplitude_mse_ratio'])<1 for x in cases)};flags['joint_response_win']=all(flags[k] for k in ['recall_win','direction_win','amplitude_win'])
  for k,v in flags.items():assert (row[k]=='True')==v
 # Compare against independently archived pre-extension biology results.
 original=rows(DATA/'original_256_regression_reference.csv');assert len(original)==24
 fields={'mse_improvement_percent':'overall_mse_gain_pct','model_recall':'model_recall','baseline_recall':'baseline_recall','model_direction':'model_direction','baseline_direction':'baseline_direction','model_amplitude_mse':'model_response_mse','baseline_amplitude_mse':'baseline_response_mse'}
 for old in original:
  now=[r for r in metrics if r['genes']=='256' and r['scope']=='full_panel' and all(r[k]==old[k] for k in ['dataset','model','seed']) and float(r['response_fraction'])==float(old['fraction'])];assert len(now)==1
  for a,b in fields.items():close(now[0][a],float(old[b]))
 return dict(mean_profiles=48,metric_records=checked,fixed_prediction_records=96,program_coverage_records=400,program_seed_records=len(programs),all_seed_decisions=32,original256_regression_rows=24)
def verify_response():
 root=DATA/'response_diagnostics';vectors={}
 for p in root.glob('*_response_vectors.npz'):
  study=p.name.split('_response_vectors')[0];v=load(p)
  for unit,condition,delta in zip(v['units'],v['conditions'],v['delta']):vectors[study,str(unit),str(condition)]=delta
 features=rows(root/'response_unit_features.csv');pairs=rows(root/'replicate_pair_correlations.csv');linked=rows(root/'response_features_linked_to_frozen_gains.csv')
 assert len(features)==139 and len(pairs)==425 and len(linked)==675
 for r in features:
  v=vectors[r['study'],r['unit'],r['condition']];close(r['observed_response_rms'],float(np.sqrt(np.mean(v*v))))
  close(r['control_standardized_rms'],float(r['observed_response_rms'])/float(r['reference_within_unit_rms_sd']))
  others=[v for (study,unit,c),v in vectors.items() if study==r['study'] and c==r['condition'] and unit!=r['unit']];close(r['leave_one_unit_out_correlation'],correlation(vectors[r['study'],r['unit'],r['condition']],np.mean(others,axis=0)))
 for r in pairs:close(r['response_correlation'],correlation(vectors[r['study'],r['unit_a'],r['condition']],vectors[r['study'],r['unit_b'],r['condition']]))
 for r in linked:
  m,b=float(r['model_mse']),float(r['baseline_mse']);close(r['gain_percent'],100*(1-m/b));close(r['absolute_mse_reduction'],b-m);close(r['baseline_to_no_change_mse'],b/float(r['full_256_no_change_mse']))
 associations=rows(root/'within_study_model_associations.csv');assert len(associations)==198
 for r in associations:
  group=[x for x in linked if (x['study'],x['model'])==(r['study'],r['model']) and x[r['feature']] and x[r['endpoint']]];close(r['spearman_rho'],correlation(ranks([float(x[r['feature']]) for x in group]),ranks([float(x[r['endpoint']]) for x in group])))
 return dict(unit_condition_records=139,dependent_pair_correlations=425,linked_model_unit_records=675,descriptive_associations=198)
if __name__=='__main__':
 report=dict(status='PASS',gene_sensitivity=verify_gene(),response_diagnostics=verify_response(),new_model_fits_started=0)
 (HERE/'verification_receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
