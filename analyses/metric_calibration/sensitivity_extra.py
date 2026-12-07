"""Preplanned top10% and perturbation-versus-rest sensitivity; primary unchanged."""
from pathlib import Path
import os,json,collections,sys
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from calibration_core import *

def main():
 fair=Path(os.environ.get('VC_FAIR_ROOT','/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison'));sys.path.insert(0,str(fair/'code'))
 from resource_lease import acquire_cpu_block
 lease,lock=acquire_cpu_block(8)
 manifest=json.loads((PROFILES/'manifest.json').read_text());inventory=json.loads((fair/'sources/Panel_Inventory.json').read_text());out=ROOT/'results';rows=[];cal=Stream(out/'extra_vsrest_calibration.csv.gz')
 for dataset in json.loads((ROOT/'protocol.json').read_text())['datasets']:
  entry=next(x for x in inventory if x['dataset']==dataset)
  with np.load(entry['roles']['test']['path']) as z:te=dict(z)
  with np.load(entry['roles']['query']['path']) as z:qu=dict(z)
  labels=te['label'].astype(str);groups=te['group'].astype(str);qgroups=qu['group'].astype(str);control=qu['x'].mean(0,dtype=np.float64)
  blocks={};units=set()
  for r in manifest['panels']:
   if r['dataset']!=dataset:continue
   with np.load(PROFILES/r['file']) as z:ref=dict(z)
   trials=[p for p in manifest['predictions'] if p['dataset']==dataset and p['board']==r['board']];vals=[]
   for t in trials:
    with np.load(PROFILES/t['file']) as z:vals.append(z['means'])
   u=ref['units'].astype(str);units.update(u);blocks[r['board']]={'trials':trials,'values':np.stack(vals+[ref['baseline']]),'lookup':{v:i for i,v in enumerate(u)}}
  negatives={r['condition']:r['negative_type'] for r in csv.DictReader((out/(dataset+'_negative_controls.csv')).open())}
  # Persisted primary negative means can be reconstructed from unchanged training inputs.
  with np.load(entry['roles']['train']['path']) as z:train=dict(z)
  tl=train['label'].astype(str);nonctrl=~np.isin(np.char.lower(tl),['control','ctrl','vehicle'])
  for rep in range(10):
   qp=partition(np.arange(len(qu['x'])),qgroups,2,rng_for(20261206,dataset,rep,'two_way','query'))
   parts={u:partition(np.flatnonzero(labels==u),groups,2,rng_for(20261206,dataset,rep,'two_way',u)) for u in sorted(units)}
   eligible=[u for u in sorted(units) if min(map(len,parts[u]))>=10 and min(map(len,qp))>=10]
   pooled={j:np.concatenate([te['x'][parts[u][j]] for u in eligible]) for j in [0,1]} if eligible else {}
   accum=collections.defaultdict(list)
   for u in eligible:
    negative=train['x'][nonctrl&(tl!=u)].mean(0,dtype=np.float64) if np.any(nonctrl&(tl!=u)) else control
    byscenario=collections.defaultdict(list)
    for ai,bi in [(0,1),(1,0)]:
     a=te['x'][parts[u][ai]];b=te['x'][parts[u][bi]];truth=b.mean(0,dtype=np.float64);w=weights(de(b,qu['x'][qp[bi]])[0])
     for board,block in blocks.items():
      if u not in block['lookup']:continue
      mat=metric_matrix(truth,block['values'][:,block['lookup'][u]],control,w,fraction=.1)
      if np.all(np.isfinite(mat[:,:5])):byscenario[(board,'two_way_truth_weights_top10')].append(mat)
     if len(eligible)>=2:
      restA=np.concatenate([te['x'][parts[v][ai]] for v in eligible if v!=u]);restB=np.concatenate([te['x'][parts[v][bi]] for v in eligible if v!=u])
      alpha=np.nan_to_num(1-de(a,restA)[1],nan=0);wrest=weights(de(b,restB)[0]);neg=restA.mean(0,dtype=np.float64);dup=a.mean(0,dtype=np.float64);interp=alpha*dup+(1-alpha)*neg
      cm=metric_matrix(truth,np.stack([neg,dup,interp]),control,wrest)
      for pc,pi in [('technical_duplicate',1),('interpolated_duplicate',2)]:
       for j,m in enumerate(METRICS):cal.add({'dataset':dataset,'condition':u,'repetition':rep,'orientation':str(ai)+'_to_'+str(bi),'positive':pc,'metric':m,'positive_score':cm[pi,j],'negative_score':cm[0,j],'reference':'other_eligible_perturbations_same_half'}|drf(cm[0,j],cm[pi,j],j))
      for board,block in blocks.items():
       if u not in block['lookup']:continue
       mat=metric_matrix(truth,block['values'][:,block['lookup'][u]],control,wrest)
       if np.all(np.isfinite(mat[:,:5])):byscenario[(board,'two_way_vsrest_weights')].append(mat)
    for key,mats in byscenario.items():
     if len(mats)==2:accum[key].append((u,np.mean(mats,axis=0)))
   for (board,scenario),records in accum.items():
    macro=np.mean([x[1] for x in records],axis=0)
    for j,t in enumerate(blocks[board]['trials']):
     for m,metric in enumerate(METRICS):rows.append({'dataset':dataset,'board':board,'model':t['model'],'seed':t['seed'],'scheme':scenario,'cutoff':10,'repetition':rep,'metric':metric,'model_score':macro[j,m],'baseline_score':macro[-1,m],'conditions':len(records),'eligible_condition_sha256':hashlib.sha256('\n'.join(x[0] for x in records).encode()).hexdigest()})
   print('EXTRA_SPLIT',dataset,rep+1,flush=True)
 cal.close();write_csv(out/'extra_model_scores.csv',rows)
 (out/'extra_sensitivity_done.json').write_text(json.dumps({'model_rows':len(rows),'vsrest_rows':cal.n,'top10_datasets':8,'vsrest_datasets':3,'protocol_sha256':digest(ROOT/'protocol.json')}))
 print('EXTRA_SENSITIVITY_DONE',len(rows),cal.n,flush=True)

if __name__=='__main__':main()
