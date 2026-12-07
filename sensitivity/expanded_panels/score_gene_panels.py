"""Score every attempted extension, retaining original results as separate references."""
from pathlib import Path
from collections import Counter,defaultdict
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import csv,hashlib,json,math,sys
import anndata as ad
import numpy as np
from baseline_reference import predict
ROOT=Path('sensitivity/expanded_panels');OUT=ROOT/'gene_sensitivity';F=Path('benchmark_inputs')
PARTIAL='--allow-partial' in sys.argv
if PARTIAL:OUT=ROOT/'gene_sensitivity_preview'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def writecsv(name,rows):
 if not rows:return
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def response(observed,predicted,fraction):
 k=math.ceil(len(observed)*fraction);a=np.argsort(-np.abs(observed),kind='stable')[:k];a=a[observed[a]!=0];b=np.argsort(-np.abs(predicted),kind='stable')[:k];b=b[predicted[b]!=0]
 if not len(a):return np.array([np.nan,np.nan,np.nan])
 return np.array([len(set(a)&set(b))/len(a),np.mean(np.sign(observed[a])==np.sign(predicted[a])),np.mean((observed[a]-predicted[a])**2)])
def score(pred,truth,control,base,fraction):
 observed=truth-control;model=pred-control;baseline=base-control
 a=np.array([response(x,y,fraction) for x,y in zip(observed,model)]);b=np.array([response(x,y,fraction) for x,y in zip(observed,baseline)])
 mm=float(np.mean((pred-truth)**2));bm=float(np.mean((base-truth)**2));assert bm>0
 return dict(model_mse=mm,baseline_mse=bm,mse_ratio=mm/bm,mse_improvement_percent=100*(1-mm/bm),model_recall=float(np.nanmean(a[:,0])),baseline_recall=float(np.nanmean(b[:,0])),recall_gain_pp=float(100*np.nanmean(a[:,0]-b[:,0])),model_direction=float(np.nanmean(a[:,1])),baseline_direction=float(np.nanmean(b[:,1])),direction_gain_pp=float(100*np.nanmean(a[:,1]-b[:,1])),model_amplitude_mse=float(np.nanmean(a[:,2])),baseline_amplitude_mse=float(np.nanmean(b[:,2])),amplitude_mse_ratio=float(np.nanmean(a[:,2])/np.nanmean(b[:,2])) if np.nanmean(b[:,2])>0 else None,response_set_maximum=math.ceil(truth.shape[1]*fraction))

def main():
 OUT.mkdir(exist_ok=True);panels=json.loads((ROOT/'panel_inventory.json').read_text());original_panels={p['dataset']:p for p in json.loads((F/'sources/Panel_Inventory.json').read_text())};selection=[];data={};scale={};symbols={};pathways={}
 # Baseline choice is locked for all panels before test RNA is opened here.
 for panel in sorted(panels,key=lambda p:(p['dataset'],p['genes'])):
  d,g=panel['dataset'],panel['genes'];p=original_panels[d] if g==256 else panel
  tr,val,q=[read(p['roles'][r]['path']) for r in ['train','val','query']];data[d,g]={'tr':tr,'val':val,'q':q,'manifest':p}
  scores=[]
  for candidate in range(3):
   errors=[np.mean((predict(candidate,l,True,d,tr,val,q).mean(0,dtype=np.float64)-val['x'][val['label']==l].mean(0,dtype=np.float64))**2) for l in sorted(set(val['label'])) if l!='control'];scores.append(float(np.mean(errors)))
  chosen=int(np.argmin(scores));selection.append(dict(dataset=d,genes=g,validation_mse=scores,selected_candidate=chosen,test_expression_loaded_during_selection=False));data[d,g]['choice']=chosen
  controls=tr['x'][tr['label']=='control'];scale[d,g]=np.maximum(controls.std(0,ddof=1,dtype=np.float64),.1)
  genes=tr['genes'];names=genes.copy()
  if d=='D045':
   source=ad.read_h5ad(original_panels[d]['manifest']['source'],backed='r');ids=source.var['gene_id'].astype(str).to_numpy() if 'gene_id' in source.var else np.asarray(source.var_names,dtype=str);sn=source.var['gene_name'].astype(str).to_numpy();counts=Counter(sn);mapping={i:n for i,n in zip(ids,sn) if n and counts[n]==1};names=np.array([mapping.get(g,'') for g in genes]);source.file.close()
  symbols[d,g]=names
 (OUT/'all_baseline_choices_before_test.json').write_text(json.dumps(selection,indent=2));selection_hash=sha(OUT/'all_baseline_choices_before_test.json')
 # Reuse the exact released Hallmark collection already used in the manuscript.
 gmt=ROOT/'code/hallmark2026.1.gmt'
 for line in gmt.read_text().splitlines():
  name,_,*gs=line.split('\t');pathways[name]=set(gs)
 assert len(pathways)==50
 coverage=[];eligible={}
 for key,names in symbols.items():
  counts=Counter(names);unique={n:i for i,n in enumerate(names) if n and counts[n]==1};eligible[key]={}
  for name,gs in sorted(pathways.items()):
   matched=sorted(set(unique)&gs);ok=len(matched)>=10 and len(matched)/len(gs)>=.1
   coverage.append(dict(dataset=key[0],genes=key[1],program=name,measured_unique_genes=len(matched),full_program_genes=len(gs),coverage_fraction=len(matched)/len(gs),eligible=ok))
   if ok:eligible[key][name]=np.array([unique[n] for n in matched])
 common_programs={d:set.intersection(*(set(eligible[d,g]) for dd,g in data if dd==d)) for d in ['D036','D045']}
 writecsv('program_coverage.csv',coverage)
 # Predictions at256 genes are selected by their frozen fit hashes, not by error.
 original=json.loads((ROOT/'code/gene_original_expected.json').read_text());preds={};attempts=[]
 for r in original:
  folder=F/'runs/budget'/(r['dataset']+'_'+r['model']);matches=[p for p in folder.glob(f"repeat_c{r['candidate']}_s{r['seed']}*/fit.json") if sha(p)==r['fit_sha256']];assert matches
  fitpath=sorted(matches,key=lambda p:len(str(p)))[0];predpath=fitpath.parent/'predictions.npz';key=(r['dataset'],256,r['model'],int(r['seed']));preds[key]=read(predpath)
  attempts.append(dict(dataset=key[0],genes=256,model=key[2],seed=key[3],status='ORIGINAL_FROZEN_REFERENCE',fit_path=str(fitpath),fit_sha256=sha(fitpath),prediction_path=str(predpath),prediction_sha256=sha(predpath)))
 queue=json.loads((ROOT/'queue_status.json').read_text());assert PARTIAL or queue['status']=='FINISHED'
 for job in json.loads((ROOT/'jobs.json').read_text()):
  d,g,m,s=job['dataset'],job['genes'],job['model'],job['seed'];folder=Path(job['root'])/'runs/budget'/(d+'_'+m);matches=list(folder.glob(f"repeat_c{job['candidate']}_s{s}*/fit.json"));key=(d,g,m,s)
  if not matches:
   attempts.append(dict(dataset=d,genes=g,model=m,seed=s,status='UNCOMPLETED_EXTENSION',fit_path='',fit_sha256='',prediction_path='',prediction_sha256=''));continue
  assert len(matches)==1;fp=matches[0];pp=fp.parent/'predictions.npz';preds[key]=read(pp);attempts.append(dict(dataset=d,genes=g,model=m,seed=s,status='COMPLETED_NEW_FIT',fit_path=str(fp),fit_sha256=sha(fp),prediction_path=str(pp),prediction_sha256=sha(pp)))
 writecsv('all_attempted_fits.csv',attempts)
 common={}
 for d in ['D036','D045']:
  sets=[set(v['labels'].astype(str)) for (dd,g,m,s),v in preds.items() if dd==d];common[d]=sorted(set.intersection(*sets)-{'control'});assert common[d]
 records=[];program_records=[];resources=[];profiles=OUT/'profiles';profiles.mkdir(exist_ok=True)
 for (d,g,m,s),prediction in sorted(preds.items()):
  dd=data[d,g];test=read(dd['manifest']['roles']['test']['path']);genes=dd['tr']['genes'];assert np.array_equal(genes,prediction['genes'])
  labels=common[d];pos={str(l):i for i,l in enumerate(prediction['labels'])};pred=np.array([prediction['pred'][pos[l]].mean(0,dtype=np.float64) for l in labels]);truth=np.array([test['x'][test['label']==l].mean(0,dtype=np.float64) for l in labels]);control=np.tile(dd['q']['x'].mean(0,dtype=np.float64),(len(labels),1));base=np.array([predict(dd['choice'],l,False,d,dd['tr'],dd['val'],dd['q']).mean(0,dtype=np.float64) for l in labels])
  np.savez_compressed(profiles/f'{d}_{g}_{m}_{s}.npz',genes=genes,symbols=symbols[d,g],labels=np.array(labels),prediction=pred,truth=truth,control=control,baseline=base,scale=scale[d,g])
  ps=[]
  for name,indices in eligible[d,g].items():
   obs=((truth-control)[:,indices]/scale[d,g][indices]).mean(1);mp=((pred-control)[:,indices]/scale[d,g][indices]).mean(1);bp=((base-control)[:,indices]/scale[d,g][indices]).mean(1);row=dict(dataset=d,genes=g,model=m,seed=s,program=name,measured_genes=len(indices),model_program_mse=float(np.mean((mp-obs)**2)),baseline_program_mse=float(np.mean((bp-obs)**2)),eligible_in_all_gene_panels=name in common_programs[d]);ps.append(row);program_records.append(row)
  pm=float(np.mean([r['model_program_mse'] for r in ps])) if ps else None;pb=float(np.mean([r['baseline_program_mse'] for r in ps])) if ps else None;cp=[r for r in ps if r['eligible_in_all_gene_panels']];cm=float(np.mean([r['model_program_mse'] for r in cp])) if cp else None;cb=float(np.mean([r['baseline_program_mse'] for r in cp])) if cp else None
  for fraction in [.05,.10]:
   record=dict(dataset=d,genes=g,model=m,seed=s,scope='full_panel',response_fraction=fraction,conditions=len(labels),baseline_candidate=dd['choice'],**score(pred,truth,control,base,fraction),eligible_programs=len(ps),program_mse_ratio=pm/pb if pb and pb>0 else None,common_programs=len(cp),common_program_mse_ratio=cm/cb if cb and cb>0 else None);records.append(record)
  if g!=256:
   old=data[d,256];idx={str(v):i for i,v in enumerate(genes)};cols=[idx[str(v)] for v in old['tr']['genes']];b256=np.array([predict(old['choice'],l,False,d,old['tr'],old['val'],old['q']).mean(0,dtype=np.float64) for l in labels])
   for fraction in [.05,.10]:records.append(dict(dataset=d,genes=g,model=m,seed=s,scope='original256_projection',response_fraction=fraction,conditions=len(labels),baseline_candidate=old['choice'],**score(pred[:,cols],truth[:,cols],control[:,cols],b256,fraction),eligible_programs=None,program_mse_ratio=None,common_programs=None,common_program_mse_ratio=None))
  attempt=next(r for r in attempts if (r['dataset'],r['genes'],r['model'],r['seed'])==(d,g,m,s));fit=json.loads(Path(attempt['fit_path']).read_text());resources.append(dict(dataset=d,genes=g,model=m,seed=s,training_seconds=fit.get('training_seconds'),validation_seconds=fit.get('validation_seconds'),inference_seconds=fit.get('inference_seconds'),total_seconds=fit.get('total_seconds'),epochs=fit.get('epochs'),steps=fit.get('steps'),stop_reason=fit.get('stop_reason'),peak_npu_allocated_bytes=fit.get('peak_npu_allocated_bytes'),peak_rss_kib=fit.get('peak_rss_kib'),convergence_claim=fit.get('convergence_claim',False)))
 writecsv('seed_metrics.csv',records);writecsv('program_seed_metrics.csv',program_records);writecsv('resource_records.csv',resources)
 # Hold both model and reference predictions fixed at the largest output
 # panel, changing only the nested evaluation space. No new selection or fit.
 fixed=[]
 for d in ['D036','D045']:
  largest=max(g for dd,g in data if dd==d)
  for m in ['GEARS','GPerturb']:
   for s in [11017,22039,33071]:
    path=profiles/f'{d}_{largest}_{m}_{s}.npz'
    if not path.exists():
     assert PARTIAL
     continue
    profile=read(path);index={str(g):i for i,g in enumerate(profile['genes'])}
    for g in sorted(g for dd,g in data if dd==d):
     cols=[index[str(v)] for v in data[d,g]['tr']['genes']];p,t,c,b=[profile[k][:,cols] for k in ['prediction','truth','control','baseline']]
     program_errors=[]
     for name,indices in eligible[d,g].items():
      z=[((x-c)[:,indices]/scale[d,g][indices]).mean(1) for x in [p,t,b]];pm=float(np.mean((z[0]-z[1])**2));pb=float(np.mean((z[2]-z[1])**2));program_errors.append((name,pm,pb))
     def program_ratio(group):
      den=float(np.mean([v[2] for v in group])) if group else 0
      return float(np.mean([v[1] for v in group]))/den if den>0 else None
     for fraction in [.05,.10]:fixed.append(dict(dataset=d,model=m,seed=s,trained_genes=largest,evaluation_genes=g,scope='fixed_largest_model_and_reference',baseline_candidate=data[d,largest]['choice'],baseline_reselected_for_subpanel=False,response_fraction=fraction,conditions=len(profile['labels']),**score(p,t,c,b,fraction),eligible_programs=len(program_errors),program_mse_ratio=program_ratio(program_errors),common_program_mse_ratio=program_ratio([v for v in program_errors if v[0] in common_programs[d]])))
 writecsv('fixed_prediction_gene_space_metrics.csv',fixed)
 summaries=[]
 for d,g,m in sorted(set((r['dataset'],r['genes'],r['model']) for r in records)):
  for fraction in [.05,.10]:
   rs=[r for r in records if (r['dataset'],r['genes'],r['model'],r['scope'],r['response_fraction'])==(d,g,m,'full_panel',fraction)]
   if PARTIAL and len(rs)!=3:continue
   assert len(rs)==3,(d,g,m,len(rs))
   win=lambda k,up:all(r[k]>0 if up else r[k]<1 for r in rs)
   summaries.append(dict(dataset=d,genes=g,model=m,response_fraction=fraction,seeds=3,conditions=rs[0]['conditions'],mse_win=win('mse_improvement_percent',True),recall_win=win('recall_gain_pp',True),direction_win=win('direction_gain_pp',True),amplitude_win=win('amplitude_mse_ratio',False),joint_response_win=win('recall_gain_pp',True) and win('direction_gain_pp',True) and win('amplitude_mse_ratio',False),mean_mse_ratio=float(np.mean([r['mse_ratio'] for r in rs])),mean_direction_gain_pp=float(np.mean([r['direction_gain_pp'] for r in rs])),eligible_programs=rs[0]['eligible_programs']))
 writecsv('all_seed_decisions.csv',summaries)
 report=dict(status='PARTIAL_PREVIEW' if PARTIAL else 'COMPLETED',new_fits=len(queue['completed']),failed_fits=len(queue['failed']),original_fits=12,panel_count=len(panels),common_test_conditions={d:len(c) for d,c in common.items()},all_gene_panels_share_test_conditions=not PARTIAL,baseline_selection_locked_before_test=True,baseline_selection_sha256=selection_hash,common_programs={d:sorted(v) for d,v in common_programs.items()},fixed_prediction_evaluation_records=len(fixed),new_hyperparameter_search=False,whole_benchmark_results_replaced=False,interpretation='local post hoc output-space and fixed-budget refitting sensitivity; not a whole-transcriptome or24-model validation')
 (OUT/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
