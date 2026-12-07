import json,numpy as np
from pathlib import Path
F=Path(__file__).resolve().parents[1]
for p in json.loads((F/'sources/Panel_Inventory.json').read_text()):
 if p['dataset'] not in ['D008','D027','D046','D059','D065']:continue
 print(p['dataset'])
 for role in ['train','val','query','test']:
  with np.load(p['roles'][role]['path'],allow_pickle=False) as z:print(role,z['x'].shape,np.unique(z['label'],return_counts=True),np.unique(z['group']).shape if 'group' in z else '')
