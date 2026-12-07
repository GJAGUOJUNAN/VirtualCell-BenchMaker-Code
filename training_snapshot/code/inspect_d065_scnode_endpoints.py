import json,numpy as np
from pathlib import Path
F=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison');panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D065');r=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['dataset']=='D065' and x['model']=='scNODE')
for name,p in [('test',Path(panel['roles']['test']['path'])),('old',Path(r['run_path'])/'predictions.npz'),('new',F/'runs/budget/D065_scNODE/repeat_c2_s11017/predictions.npz')]:
 with np.load(p,allow_pickle=False) as z:
  labels=z['label' if name=='test' else 'labels'];donors=z['group' if name=='test' else 'donors'];print(name,sorted(set(zip(labels.tolist(),donors.astype(str).tolist()))),len(labels))
