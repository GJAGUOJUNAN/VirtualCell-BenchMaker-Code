import json
from pathlib import Path
F=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
for m in ['MAP','PerturbNet','PROFET','TIGON','State','GPerturb']:
 paths=list((F/'runs').glob('*/*_'+m+'/*/fit.json'));v=json.loads((F/'configs/current_trial_versions.json').read_text()).get(m,'');paths=[p for p in paths if p.parent.name.endswith(v)] if v else paths
 print(m,'fits',len(paths),'scores',sum((p.parent/'score_acceptance.json').exists() for p in paths))
 if m=='MAP':
  for p in paths:
   f=json.loads(p.read_text())
   if f.get('adapter_sha256')=='30e5521db0d79887a0daac22b2316e3b1a198435423444cae2dfaaf68200554a':print('MAP_V9',str(p.relative_to(F/'runs')),f.get('steps'),f.get('best_validation_mse'))
for m in ['PerturbNet','PROFET','TIGON']:
 p=F/(m+'_Queue_Status.json');s=json.loads(p.read_text());print('CPU_QUEUE',m,{k:s.get(k) for k in ['pid','workers','active_tasks','pending_tasks','completed_trial_tasks','errors']})
