"""Frozen mean-profile rescoring and empirical technical controls; no model training."""
from pathlib import Path
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import ast,json,hashlib,csv,gzip,warnings,collections,time
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

METRICS=['MSE','WMSE','Recall','Direction','Amplitude','Pearson_delta']
HIGH=np.array([False,False,True,True,False,True])
ROOT=Path(os.environ.get('VC_CALIBRATION_ROOT',str(Path(__file__).resolve().parent)))
PROFILES=ROOT/'frozen_profiles'

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()

def load_author_functions():
 path=ROOT/'author_source/Miller/cellsimbench/core/data_manager.py'
 tree=ast.parse(path.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='wmse')
 ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
 path=ROOT/'author_source/Miller/analyses/calibration/calibration_analysis.py'
 tree=ast.parse(path.read_text());fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='calculate_drf')
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns|{'metric_name':'parity_test'})
 # Use a shared namespace so the extracted nested function's globals stay available.
 ns2={'np':np,'metric_name':'metric'};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns2)
 return ns['wmse'],ns2['calculate_drf']

AUTHOR_WMSE,AUTHOR_DRF=load_author_functions()

def de(a,reference):
 a=np.asarray(a,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64)
 if min(len(a),len(reference))<2:return np.full(a.shape[1],np.nan),np.full(a.shape[1],np.nan)
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  score,p=stats.ttest_ind_from_stats(a.mean(0),a.std(0,ddof=1),len(a),reference.mean(0),reference.std(0,ddof=1),len(a),equal_var=False)
 score=np.asarray(score);p=np.asarray(p);score[np.isnan(score)]=0;p[np.isnan(p)]=1
 return score,multipletests(p,method='fdr_bh')[1]

def weights(score):
 a=np.abs(score)
 if not np.all(np.isfinite(a)) or np.max(a)<=np.min(a):return np.full(len(a),np.nan)
 w=((a-np.min(a))/(np.max(a)-np.min(a)))**2
 return w if np.sum(w)>0 else np.full(len(a),np.nan)

def metric_matrix(truth,pred,control,w,fraction=.05):
 pred=np.atleast_2d(pred);err=(pred-truth)**2
 mse=err.mean(1)
 wm=np.asarray([AUTHOR_WMSE(v,truth,w) for v in pred]) if np.all(np.isfinite(w)) and np.sum(w)>0 else np.full(len(pred),np.nan)
 obs=truth-control;delta=pred-control
 k=int(np.ceil(len(truth)*fraction));ids=np.argsort(-np.abs(obs),kind='stable')[:k];ids=ids[obs[ids]!=0]
 recall=np.full(len(pred),np.nan);direction=recall.copy();amplitude=recall.copy()
 if len(ids):
  for j,d in enumerate(delta):
   pi=np.argsort(-np.abs(d),kind='stable')[:k];pi=pi[d[pi]!=0]
   recall[j]=len(np.intersect1d(ids,pi))/len(ids)
  direction=np.mean(np.sign(delta[:,ids])==np.sign(obs[ids]),axis=1);amplitude=err[:,ids].mean(1)
 oc=obs-obs.mean();pc=delta-delta.mean(1,keepdims=True);den=np.sqrt(np.sum(oc**2)*np.sum(pc**2,axis=1))
 with np.errstate(all='ignore'):pearson=np.sum(pc*oc,axis=1)/den
 pearson[den==0]=np.nan
 return np.column_stack([mse,wm,recall,direction,amplitude,pearson])

def drf(negative,positive,j):
 if not np.isfinite(negative) or not np.isfinite(positive):return dict(drf_author=np.nan,drf_unclipped_epsilon=np.nan,drf_raw=np.nan,denominator=np.nan,numerator=np.nan,small_1e8=False,small_1e6=False,small_1e4=False,small_1e3=False,small_relative=False,win=None,tie=None)
 gap=(1-negative) if HIGH[j] else negative
 numerator=positive-negative if HIGH[j] else negative-positive
 stable=numerator/(gap+1e-6)
 raw=numerator/gap if gap>0 else np.nan
 return dict(drf_author=float(AUTHOR_DRF(negative,positive,{'higher_better':bool(HIGH[j]),'perfect':1 if HIGH[j] else 0})),drf_unclipped_epsilon=float(stable),drf_raw=float(raw),denominator=float(gap),numerator=float(numerator),small_1e8=bool(gap<=1e-8),small_1e6=bool(gap<=1e-6),small_1e4=bool(gap<=1e-4),small_1e3=bool(gap<=1e-3),small_relative=bool(gap<=1e-6*max(abs(negative),abs(positive),1e-12)),win=bool(numerator>0),tie=bool(numerator==0))

def rng_for(*args):
 seed=int.from_bytes(hashlib.sha256(('|'.join(map(str,args))).encode()).digest()[:8],'little')
 return np.random.default_rng(seed)

def partition(indices,groups,k,rng):
 """Balance each source group, then allocate leftovers to globally smallest parts."""
 parts=[[] for _ in range(k)];left=[]
 for group in np.unique(groups[indices]):
  ix=indices[groups[indices]==group].copy();rng.shuffle(ix);n=len(ix)//k
  for j in range(k):parts[j].extend(ix[j*n:(j+1)*n])
  left.extend(ix[k*n:])
 rng.shuffle(left)
 for i in left:
  sizes=np.array([len(p) for p in parts]);choices=np.flatnonzero(sizes==sizes.min());parts[int(rng.choice(choices))].append(i)
 return [np.asarray(p,dtype=int) for p in parts]

class Stream:
 def __init__(self,path):self.f=gzip.open(path,'wt',newline='',encoding='utf-8');self.writer=None;self.n=0
 def add(self,row):
  if self.writer is None:self.writer=csv.DictWriter(self.f,fieldnames=list(row));self.writer.writeheader()
  self.writer.writerow(row);self.n+=1
 def close(self):self.f.close()

def write_csv(path,rows):
 if not rows:return
 with Path(path).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(only=None,repetitions=None):
 protocol=json.loads((ROOT/'protocol.json').read_text());manifest=json.loads((PROFILES/'manifest.json').read_text())
 out=ROOT/'results';out.mkdir(exist_ok=True)
 if os.name!='nt':
  import sys
  fair=Path(os.environ.get('VC_FAIR_ROOT','/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison'));sys.path.insert(0,str(fair/'code'))
  from resource_lease import acquire_cpu_block
  lease,lease_file=acquire_cpu_block(8)
 else:raise RuntimeError('Use the verified remote frozen cell panels')
 original_inventory=json.loads((fair/'sources/Panel_Inventory.json').read_text());summary=[]
 datasets=protocol['datasets'] if only is None else [only]
 reps=protocol['splits']['repetitions'] if repetitions is None else repetitions
 for dataset in datasets:
  checkpoint=out/(dataset+'_done.json')
  if checkpoint.exists():print('SKIP_COMPLETED',dataset,flush=True);summary.append(json.loads(checkpoint.read_text()));continue
  start=time.time();p=next(r for r in original_inventory if r['dataset']==dataset);roles={}
  for role in ['train','test','query']:
   path=Path(p['roles'][role]['path']);assert digest(path)==p['roles'][role]['sha256'],(dataset,role,'role hash')
   with np.load(path,allow_pickle=False) as z:roles[role]={k:z[k] for k in z.files}
  tr,te,qu=[roles[k] for k in ['train','test','query']]
  assert te['x'].shape[1]==256
  ctrl=qu['x'].mean(0,dtype=np.float64);labels=te['label'].astype(str);groups=te.get('group',np.repeat('unknown',len(labels))).astype(str)
  qgroups=qu.get('group',np.repeat('unknown',len(qu['x']))).astype(str)
  blocks={};allunits=set();regression=[]
  for ref in [r for r in manifest['panels'] if r['dataset']==dataset]:
   assert digest(PROFILES/ref['file'])==ref['sha256']
   with np.load(PROFILES/ref['file'],allow_pickle=False) as z:reference=dict(z)
   assert np.array_equal(reference['genes'],te['genes']) and np.max(np.abs(reference['control']-ctrl))<1e-10
   trials=[r for r in manifest['predictions'] if r['dataset']==dataset and r['board']==ref['board']]
   means=[]
   for trial in trials:
    assert digest(PROFILES/trial['file'])==trial['sha256']
    with np.load(PROFILES/trial['file'],allow_pickle=False) as z:means.append(z['means'])
   stack=np.stack(means+[reference['baseline']]);units=reference['units'].astype(str)
   blocks[ref['board']]={'trials':trials,'values':stack,'units':units,'lookup':{u:i for i,u in enumerate(units)},'reference':reference};allunits.update(units)
   for j,u in enumerate(units):
    true=te['x'][labels==u].mean(0,dtype=np.float64);assert np.max(np.abs(true-reference['truth'][j]))<1e-10,(dataset,u,'truth mismatch')
   errs=np.mean((stack-reference['truth'])**2,axis=(1,2))
   for j,trial in enumerate(trials):regression.append({'dataset':dataset,'board':ref['board'],'model':trial['model'],'seed':trial['seed'],'mse':errs[j],'baseline_mse':errs[-1],'mse_improvement':100*(1-errs[j]/errs[-1])})
  write_csv(out/(dataset+'_original_regression.csv'),regression)
  cal=Stream(out/(dataset+'_calibration.csv.gz'));modelout=[];coverage=[];neginfo=[];splitinfo=[];unitraw=Stream(out/(dataset+'_model_condition.csv.gz'))
  tlabels=tr['label'].astype(str);tcontrol=np.isin(np.char.lower(tlabels),['control','ctrl','vehicle'])
  negatives={}
  for u in sorted(allunits):
   ix=np.flatnonzero(labels==u);remaining=(~tcontrol)&(tlabels!=u)
   neg=tr['x'][remaining].mean(0,dtype=np.float64) if np.any(remaining) else ctrl
   negatives[u]=neg
   neginfo.append({'dataset':dataset,'condition':u,'test_cells':len(ix),'non_target_training_cells':int(remaining.sum()),'negative_type':'other_training_mean' if remaining.any() else 'control_mean_fallback','exact_target_label_excluded':True,'source_groups':len(np.unique(groups[ix]))})
  write_csv(out/(dataset+'_negative_controls.csv'),neginfo)
  # Full frozen-truth rescoring: original and eligible scopes, without technical target changes.
  for cutoff in [4,10,16]:
   scores={board:[] for board in blocks};kept={board:[] for board in blocks}
   for u in sorted(allunits):
    cells=te['x'][labels==u]
    if len(cells)<2*cutoff or len(qu['x'])<2*cutoff:continue
    w=weights(de(cells,qu['x'])[0]);truth=cells.mean(0,dtype=np.float64)
    for board,b in blocks.items():
     if u in b['lookup']:
      mat=metric_matrix(truth,b['values'][:,b['lookup'][u]],ctrl,w)
      if np.all(np.isfinite(mat[:,:5])):scores[board].append(mat);kept[board].append(u)
   for board,b in blocks.items():
    if scores[board]:
     macro=np.mean(scores[board],axis=0)
     for j,trial in enumerate(b['trials']):
      for m,metric in enumerate(METRICS):modelout.append({'dataset':dataset,'board':board,'model':trial['model'],'seed':trial['seed'],'scheme':'full_frozen_truth','cutoff':cutoff,'repetition':-1,'metric':metric,'model_score':macro[j,m],'baseline_score':macro[-1,m],'conditions':len(kept[board]),'eligible_condition_sha256':hashlib.sha256('\n'.join(kept[board]).encode()).hexdigest()})
  for rep in range(reps):
   for scheme,k in [('two_way',2),('three_way',3)]:
    qp=partition(np.arange(len(qu['x'])),qgroups,k,rng_for(20261206,dataset,rep,scheme,'query'))
    accum={}
    for u in sorted(allunits):
     idx=np.flatnonzero(labels==u);parts=partition(idx,groups,k,rng_for(20261206,dataset,rep,scheme,u))
     minima=min([len(x) for x in parts]+[len(x) for x in qp]);cutoffs=[c for c in ([4,10,16] if k==2 else [10]) if minima>=c]
     coverage.append({'dataset':dataset,'condition':u,'repetition':rep,'scheme':scheme,'test_cells':len(idx),'part_sizes':';'.join(str(len(x)) for x in parts),'control_part_sizes':';'.join(str(len(x)) for x in qp),'eligible_primary':bool(10 in cutoffs),'source_group_singletons':int(sum(np.sum(groups[idx]==g)<k for g in np.unique(groups[idx])))})
     if not cutoffs:continue
     orientation_scores={};orientations=[(0,1),(1,0)] if k==2 else [(0,1)]
     for ai,bi in orientations:
      a=te['x'][parts[ai]];btruth=te['x'][parts[bi]];qa=qu['x'][qp[ai]];qb=qu['x'][qp[bi]]
      alpha=1-de(a,qa)[1];alpha=np.nan_to_num(alpha,nan=0)
      truth=btruth.mean(0,dtype=np.float64);positive=a.mean(0,dtype=np.float64);negative=negatives[u]
      interp=alpha*positive+(1-alpha)*negative
      weightsets={'truth_weights':weights(de(btruth,qb)[0])}
      if k==3:weightsets['independent_weights']=weights(de(te['x'][parts[2]],qu['x'][qp[2]])[0])
      for weight_name,w in weightsets.items():
       mcontrols=metric_matrix(truth,np.stack([negative,positive,interp,ctrl]),ctrl,w)
       for pc,pi in [('technical_duplicate',1),('interpolated_duplicate',2)]:
        for nc,ni in [('target_excluded_mean',0),('query_control_mean',3)]:
         for j,metric in enumerate(METRICS):
          base={'dataset':dataset,'condition':u,'repetition':rep,'scheme':scheme,'orientation':f'{ai}_to_{bi}','weights':weight_name,'positive':pc,'negative':nc,'metric':metric,'positive_score':mcontrols[pi,j],'negative_score':mcontrols[ni,j],'target_cells':len(btruth),'predictor_cells':len(a),'minimum_part_cells':minima}
          cal.add(base|drf(mcontrols[ni,j],mcontrols[pi,j],j))
       for board,block in blocks.items():
        if u not in block['lookup']:continue
        values=block['values'][:,block['lookup'][u]];mat=metric_matrix(truth,values,ctrl,w)
        # All five overlap metrics share exactly the same units. Pearson is separate.
        if not np.all(np.isfinite(mat[:,:5])):continue
        key=(board,weight_name);orientation_scores.setdefault(key,[]).append(mat)
     for (board,weight_name),mats in orientation_scores.items():
      if len(mats)!=len(orientations):continue
      mat=np.mean(mats,axis=0)
      for cutoff in cutoffs:
       key=(board,weight_name,cutoff);accum.setdefault(key,[]).append((u,mat))
      if scheme=='two_way':
       for j,trial in enumerate(blocks[board]['trials']):
        for m,metric in enumerate(METRICS):unitraw.add({'dataset':dataset,'board':board,'condition':u,'model':trial['model'],'seed':trial['seed'],'repetition':rep,'metric':metric,'model_score':mat[j,m],'baseline_score':mat[-1,m],'minimum_part_cells':minima})
    for (board,weight_name,cutoff),records in accum.items():
     matrices=np.stack([r[1] for r in records]);macro=np.mean(matrices,axis=0)
     for j,trial in enumerate(blocks[board]['trials']):
      for m,metric in enumerate(METRICS):modelout.append({'dataset':dataset,'board':board,'model':trial['model'],'seed':trial['seed'],'scheme':scheme+'_'+weight_name,'cutoff':cutoff,'repetition':rep,'metric':metric,'model_score':macro[j,m],'baseline_score':macro[-1,m],'conditions':len(records),'eligible_condition_sha256':hashlib.sha256('\n'.join(r[0] for r in records).encode()).hexdigest()})
   print('SPLIT_DONE',dataset,rep+1,'of',reps,flush=True)
  cal.close();unitraw.close();write_csv(out/(dataset+'_model_scores.csv'),modelout);write_csv(out/(dataset+'_split_coverage.csv'),coverage)
  receipt={'dataset':dataset,'status':'complete','protocol_sha256':digest(ROOT/'protocol.json'),'repetitions':reps,'calibration_rows':cal.n,'model_condition_rows':unitraw.n,'macro_model_rows':len(modelout),'original_prediction_files':sum(len(b['trials']) for b in blocks.values()),'elapsed_seconds':time.time()-start,'resource_lease':lease}
  checkpoint.write_text(json.dumps(receipt,indent=2));summary.append(receipt);print('DATASET_DONE',json.dumps(receipt),flush=True)
 (out/'run_summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--repetitions',type=int);args=ap.parse_args();run(args.dataset,args.repetitions)
