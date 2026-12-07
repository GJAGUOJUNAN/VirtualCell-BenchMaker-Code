"""Score new sealed expression predictions against unchanged and additional baselines."""
import argparse,csv,hashlib,json,os
from resource_lease import acquire_cpu_block
for envkey in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"]:os.environ[envkey]="8"
cpu_resource_lease,cpu_resource_lock=acquire_cpu_block(8)
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
F=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('dataset');ap.add_argument('model');a=ap.parse_args();out=a.run
assert out.resolve().is_relative_to(F/'runs') and not (out/'scores.csv').exists()

for thread in Path('/proc/self/task').iterdir():
 try:assert os.sched_getaffinity(int(thread.name))<=set(cpu_resource_lease['cores'])
 except ProcessLookupError:pass
(out/'score_resource_lease.json').write_text(json.dumps(dict(pid=os.getpid(),cpu_resource_lease=cpu_resource_lease,all_threads_within_lease=True,scorer_sha256=sha(Path(__file__)),scope='Scoring-only8core lease; does not backfill historical scoring resource evidence.'),indent=2))

panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset)
for role in ['test','query','train']:assert sha(Path(panel['roles'][role]['path']))==panel['roles'][role]['sha256']
test=read(panel['roles']['test']['path']);q=read(panel['roles']['query']['path']);tr=read(panel['roles']['train']['path']);pred=read(out/'predictions.npz')
assert np.array_equal(pred['genes'],test['genes']) and set(test['cell_id']).isdisjoint(tr['cell_id'])
requested=set(map(str,panel['roles']['test']['labels']));actual_labels=list(map(str,pred['labels']));unsupported=set(map(str,pred.get('unsupported_queries',[])))
assert len(actual_labels)==len(set(actual_labels)) and set(actual_labels).isdisjoint(unsupported)
assert set(actual_labels)|unsupported==requested, 'Prediction coverage must be complete or explicitly unsupported'
assert not unsupported or a.model=='GEARS', 'Additional unsupported endpoints need explicit scientific review'
optimized=read(F/'baselines'/a.dataset/'predictions.npz');index={x['unit']:x for x in json.loads((F/'baselines'/a.dataset/'prediction_index.json').read_text())};baseline=q['x'].astype(np.float64).mean(0);rows=[]
for i,label in enumerate(pred['labels'].astype(str)):
 truth=test['x'][test['label'].astype(str)==label].astype(np.float64);assert len(truth)
 estimate=pred['pred'][i].astype(np.float64);mean=estimate.mean(0);target=truth.mean(0);op=optimized['optimized_'+str(index[label]['array_index'])].astype(np.float64).mean(0)
 error=float(np.mean((mean-target)**2));base_error=float(np.mean((baseline-target)**2));opt_error=float(np.mean((op-target)**2));delta=mean-baseline;actual=target-baseline
 rows.append(dict(dataset=a.dataset,model=a.model,condition=label,test_cells=len(truth),predicted_cells=len(estimate),mean_expression_mse=error,delta_mse=error,no_change_mse=base_error,optimized_baseline_mse=opt_error,skill_vs_original=1-error/base_error if base_error else None,skill_vs_optimized=1-error/opt_error if opt_error else None,response_pearson=float(pearsonr(delta,actual)[0]) if delta.std()>0 and actual.std()>0 else None,response_spearman=float(spearmanr(delta,actual)[0]) if delta.std()>0 and actual.std()>0 else None,test_sha256=panel['roles']['test']['sha256'],query_sha256=panel['roles']['query']['sha256'],prediction_sha256=sha(out/'predictions.npz')))
with (out/'scores.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'score_acceptance.json').write_text(json.dumps(dict(status='SEALED_FROZEN_EXPRESSION_SCORED',conditions=len(rows),requested_conditions=len(requested),unsupported_queries=sorted(unsupported),coverage_complete=not unsupported,fair_comparison_requires_shared_conditions=bool(unsupported),original_baseline_unchanged=True,optimized_baseline_additional=True,prediction_sha256=sha(out/'predictions.npz'),scores_sha256=sha(out/'scores.csv')),indent=2))
print('NEW_PREDICTION_SCORED',a.dataset,a.model,len(rows))
