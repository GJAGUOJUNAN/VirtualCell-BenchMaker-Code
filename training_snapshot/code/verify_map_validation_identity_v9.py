import json,hashlib
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parents[1];R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');rows=[]
old=(F/'code/map_native_trial_v8.py').read_text();new=(F/'code/map_native_trial_v9.py').read_text();assert old.replace('all_conditions=sorted(set(conditions)|set(requested));',"all_conditions=sorted(set(conditions)|set(requested)|(set(map(str,val['label']))-{'control'}));")==new
for panel in json.loads((F/'sources/Panel_Inventory.json').read_text()):
 d=panel['dataset']
 if d not in ['D007','D012','D048','D054']:continue
 with np.load(panel['roles']['train']['path'],allow_pickle=False) as z:tr=set(map(str,z['label']))-{'control'}
 with np.load(panel['roles']['val']['path'],allow_pickle=False) as z:val=set(map(str,z['label']))-{'control'}
 test=set(map(str,panel['roles']['test']['labels']));allc=tr|val|test
 cf=R/('additional_data/D054/combined_chemical_provenance.json' if d=='D054' else 'chemical_assets/chemical_embedding_provenance.json');smiles={x['compound'].lower():x['embedding_smiles'] for x in json.loads(cf.read_text())}
 missing=[]
 for s in allc:
  compounds=s.lower().split('+') if d=='D007' else ['quinestrol' if d=='D054' else 'panobinostat' if d=='D012' else 'belinostat']
  missing += [c for c in compounds if c not in smiles]
 assert not missing,(d,missing)
 rows.append(dict(dataset=d,train_conditions=len(tr),validation_conditions=len(val),test_conditions=len(test),new_validation_only_identities=sorted(val-tr-test),missing_descriptors=missing))
assert any('dasatinib+panobinostat' in r['new_validation_only_identities'] for r in rows)
r=dict(exact_single_expression_change_verified=True,validation_expression_used_for_fitting=False,rows=rows,adapter_sha256=hashlib.sha256((F/'code/map_native_trial_v9.py').read_bytes()).hexdigest());(F/'protocol/MAP_validation_identity_coverage_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))

