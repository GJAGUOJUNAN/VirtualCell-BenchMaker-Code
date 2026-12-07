"""Frozen temporal Mean MSE, legacy Energy, plus separately labelled matched Energy."""
import argparse,csv,hashlib,json,shutil,time,os
from resource_lease import acquire_cpu_block
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
F=Path(__file__).resolve().parents[1]
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def energy(x,y):
 x=x.astype(np.float64);y=y.astype(np.float64);return float(2*cdist(x,y).mean()-cdist(x,x).mean()-cdist(y,y).mean())
def mse(x,y):return float(np.mean((x.astype(np.float64).mean(0)-y.astype(np.float64).mean(0))**2))
def skill(x,b):return 1-x/b if b>0 else None
def unit(t,d=''):return f'{float(t):g}'+(':'+d if d else '')
ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('dataset');ap.add_argument('model');a=ap.parse_args();out=a.run
assert out.resolve().is_relative_to(F/'runs') and not (out/'scores.csv').exists()
protocol=F/'protocol/temporal_scoring_v1.json';assert protocol.exists()
panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset)
for role in ['test','query','train']:assert sha(Path(panel['roles'][role]['path']))==panel['roles'][role]['sha256']
# Output-only repair: scNODE D065 old native metadata includes validation donors.
# Preserve every original prediction; select only independently frozen test donor/stage metadata.
lease,lock=acquire_cpu_block(8)

for thread in Path('/proc/self/task').iterdir():
 try:assert os.sched_getaffinity(int(thread.name))<=set(lease['cores'])
 except ProcessLookupError:pass
(out/'score_resource_lease.json').write_text(json.dumps(dict(pid=os.getpid(),cpu_resource_lease=lease,all_threads_within_lease=True,scorer_sha256=sha(Path(__file__)),scope='Scoring-only8core lease; no retrospective resource receipt invented.'),indent=2))

if a.dataset=='D065' and a.model=='scNODE':
 raw=read(out/'predictions.npz');ref=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['dataset']==a.dataset and x['model']==a.model);oldmeta=read(Path(ref['run_path'])/'predictions.npz')
 with np.load(panel['roles']['test']['path'],allow_pickle=False) as z:expected=set(zip(map(float,z['label']),map(str,z['group'])))
 pairs=list(zip(map(float,raw['labels']),map(str,raw['donors'])));extra=set(pairs)-expected
 if extra:
  assert len(pairs)==len(set(pairs)) and expected.issubset(pairs)
  oldpairs=set(zip(map(float,oldmeta['labels']),map(str,oldmeta['donors'])));valdonors={d for t,d in oldpairs if t not in {t for t,d in expected}};testdonors={d for t,d in expected}
  assert valdonors.isdisjoint(testdonors) and all(d in valdonors and t in {t for t,d in expected} for t,d in extra)
  assert set(raw)=={'pred','labels','donors','genes'},'Unknown row metadata requires explicit adaptation'
  ids=[i for i,pair in enumerate(pairs) if pair in expected];filtered={k:(v if k=='genes' else v[ids]) for k,v in raw.items()}
  assert set(zip(map(float,filtered['labels']),map(str,filtered['donors'])))==expected
  preserved=out/'predictions_before_d065_donor_mapping_fix.npz';assert not preserved.exists();original_hash=sha(out/'predictions.npz');shutil.copy2(out/'predictions.npz',preserved);assert sha(preserved)==original_hash
  tmp=out/'predictions_d065_donor_mapping_fixed.tmp.npz';np.savez_compressed(tmp,**filtered)
  check=read(tmp);assert np.array_equal(check['pred'],raw['pred'][ids]) and np.array_equal(check['genes'],raw['genes']);tmp.replace(out/'predictions.npz')
  receipt=dict(status='FROZEN_TEST_DONOR_OUTPUT_MAPPING_REPAIRED',original_prediction_sha256=original_hash,preserved_original_path=str(preserved),mapped_prediction_sha256=sha(out/'predictions.npz'),retained_row_indices=ids,retained_endpoints=sorted(expected),excluded_unscored_validation_donor_endpoints=sorted(extra),prediction_values_unchanged=True,fit_sha256=sha(out/'fit.json'),scorer_sha256=sha(Path(__file__)),cpu_resource_lease=lease,scope='Metadata-only donor/stage mapping; all original native predictions preserved. No training, selection, prediction values, test expression, endpoint definition, original baseline or metric formula changed.',checked_unix=time.time())
  (out/'d065_donor_mapping_repair.json').write_text(json.dumps(receipt,indent=2))

test=read(panel['roles']['test']['path']);tr=read(panel['roles']['train']['path']);q=read(panel['roles']['query']['path']);pred=read(out/'predictions.npz');assert np.array_equal(pred['genes'],test['genes']) and set(test['cell_id']).isdisjoint(tr['cell_id'])
roster=[x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['dataset']==a.dataset and x['track']=='C'];history={};sample_ns={}
for item in roster:
 oldrun=Path(item['run_path']);old=read(oldrun/'predictions.npz');scores=list(csv.DictReader((oldrun/'scores.csv').open()));modern='stage' in scores[0]
 for i,t in enumerate(old['labels']):
  donor=str(old['donors'][i]) if 'donors' in old else '';u=unit(t,donor)
  # Some accepted trajectories include their initial (unscored) training time.
  if not np.any(test['label']==t):continue
  matches=[s for s in scores if float(s['stage'])==float(t) and s.get('donor','')==donor] if modern else [s for s in scores if s['label']==(f'{t}:{donor}' if donor else str(t))]
  assert len(matches)==1
  row=matches[0];mask=test['label']==t
  if donor:mask&=test['group'].astype(str)==donor
  truth=test['x'][mask];base=q['x'][q['group'].astype(str)==donor] if donor else np.vstack([tr['x'][tr['label']==min(tr['label'])],tr['x'][tr['label']==max(tr['label'])]]) if a.dataset=='D027' else tr['x'][tr['label']==max(tr['label'])]
  n=min(len(old['pred'][i]),len(truth),len(base),256) if modern else min(len(old['pred'][i]),len(truth),len(base));sample_ns.setdefault(u,[]).append(n)
  if item['model']==a.model:history[u]=dict(index=i,old_rows=len(old['pred'][i]),n=n,seed=20261105+i if modern else 20261104,row=row)
optimized=read(F/'baselines'/a.dataset/'predictions.npz');index={x['unit']:x for x in json.loads((F/'baselines'/a.dataset/'prediction_index.json').read_text())};rows=[];covered=[]
for i,t in enumerate(pred['labels']):
 donor=str(pred['donors'][i]) if 'donors' in pred else '';u=unit(t,donor);covered.append(u);mask=test['label']==t
 if donor:mask&=test['group'].astype(str)==donor
 truth=test['x'][mask];assert len(truth);estimate=pred['pred'][i];oi=index[u]['array_index'];base=optimized['original_'+str(oi)];op=optimized['optimized_'+str(oi)];old=history[u];n=old['n'];assert len(estimate)>=n
 rng=np.random.default_rng(old['seed']);obsidx=rng.choice(len(truth),n,replace=False);rng.choice(old['old_rows'],n,replace=False);baseidx=rng.choice(len(base),n,replace=False)
 br=old['row'];oldbe=float(br.get('baseline_energy') or br['persistence_energy']);bm=mse(base,truth);assert np.isclose(bm,float(br.get('baseline_mean_mse') or br['persistence_mean_mse']),rtol=2e-5,atol=2e-6)
 be=energy(base[baseidx],truth[obsidx]);assert np.isclose(be,oldbe,rtol=2e-5,atol=2e-6)
 modelrng=np.random.default_rng(old['seed']);modelrng.choice(len(truth),n,replace=False);mi=modelrng.choice(len(estimate),n,replace=False);me=energy(estimate[mi],truth[obsidx]);optidx=np.random.default_rng(old['seed']+99).choice(len(op),n,replace=len(op)<n);oe=energy(op[optidx],truth[obsidx]);mm=mse(estimate,truth);om=mse(op,truth)
 sn=min(256,len(truth),len(base),min(sample_ns[u]));seed=int(hashlib.sha256((a.dataset+':'+u).encode()).hexdigest()[:8],16);streams=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)];si=streams[0].choice(len(truth),sn,replace=False);bi=streams[1].choice(len(base),sn,replace=False);pi=streams[2].choice(len(estimate),sn,replace=False);opi=streams[3].choice(len(op),sn,replace=len(op)<sn);se=energy(estimate[pi],truth[si]);sb=energy(base[bi],truth[si]);so=energy(op[opi],truth[si])
 signature=hashlib.sha256(np.sort(obsidx).tobytes()+np.sort(baseidx).tobytes()).hexdigest()
 rows.append(dict(dataset=a.dataset,model=a.model,stage=float(t),donor=donor,unit=u,test_cells=len(truth),predicted_cells=len(estimate),mean_expression_mse=mm,baseline_mean_mse=bm,optimized_baseline_mse=om,skill_vs_original=skill(mm,bm),skill_vs_optimized=skill(mm,om),energy_distance=me,baseline_energy=be,optimized_baseline_energy=oe,energy_sample_size=n,energy_sampling_signature=signature,energy_skill_vs_original=skill(me,be),energy_skill_vs_optimized=skill(me,oe),shared_energy_distance=se,shared_baseline_energy=sb,shared_optimized_baseline_energy=so,shared_energy_sample_size=sn,shared_energy_skill_vs_original=skill(se,sb),shared_energy_skill_vs_optimized=skill(se,so),test_sha256=panel['roles']['test']['sha256'],query_sha256=panel['roles']['query']['sha256'],prediction_sha256=sha(out/'predictions.npz'),temporal_protocol_sha256=sha(protocol)))
assert len(covered)==len(set(covered)) and set(covered)==set(history),'All accepted time/donor endpoints must be predicted'
with (out/'scores.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'score_acceptance.json').write_text(json.dumps(dict(status='SEALED_FROZEN_EXPRESSION_SCORED',conditions=len(rows),original_baseline_unchanged=True,original_energy_baseline_reproduced=True,shared_energy_additional=True,optimized_baseline_additional=True,prediction_sha256=sha(out/'predictions.npz'),scores_sha256=sha(out/'scores.csv'),temporal_protocol_sha256=sha(protocol)),indent=2))
print('NEW_TEMPORAL_PREDICTION_SCORED',a.dataset,a.model,len(rows))
