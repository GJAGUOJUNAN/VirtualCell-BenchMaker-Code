"""Replay accepted historical fixtures solely to verify new scoring; no new fits counted."""
import csv,json,shutil,subprocess
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parents[1];results=[]
for item in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows']:
 if item['track']!='C':continue
 d,m=item['dataset'],item['model'];old=Path(item['run_path']);out=F/'runs/verification'/('score_replay_'+d+'_'+m);out.mkdir(parents=True,exist_ok=True)
 if not (out/'scores.csv').exists():
  with np.load(old/'predictions.npz',allow_pickle=False) as z:arrays=dict(z)
  panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==d)
  keep=np.isin(arrays['labels'],np.asarray(panel['roles']['test']['labels'],dtype=arrays['labels'].dtype))
  arrays['pred']=arrays['pred'][keep];arrays['labels']=arrays['labels'][keep]
  if 'donors' in arrays:arrays['donors']=arrays['donors'][keep]
  np.savez_compressed(out/'predictions.npz',**arrays)
 if not (out/'scores.csv').exists():subprocess.run(['/home/gja/最终版_Benchmark_运行环境/envs/vc_map/bin/python',str(F/'code/score_temporal.py'),str(out),d,m],check=True)
 new=list(csv.DictReader((out/'scores.csv').open()));original=list(csv.DictReader((old/'scores.csv').open()))
 for r,s in zip(new,original):
  # New prediction iteration retains old order; stage/donor checks are also enforced by scorer.
  assert np.isclose(float(r['mean_expression_mse']),float(s.get('mean_expression_mse') or s['mean_mse']),rtol=2e-5,atol=2e-6),(d,m,r,s)
  assert np.isclose(float(r['energy_distance']),float(s['energy_distance']),rtol=2e-5,atol=2e-6),(d,m,r,s)
 results.append(dict(dataset=d,model=m,units=len(new),status='HISTORICAL_FIXTURE_REPLAY_PASS_NOT_A_NEW_FIT'))
(F/'protocol/temporal_scorer_verification.json').write_text(json.dumps(dict(status='PASS',matrices=len(results),results=results),indent=2))
print('TEMPORAL_SCORER_REPLAYS_PASSED',len(results))
