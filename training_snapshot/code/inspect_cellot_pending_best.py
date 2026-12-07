import json,collections
from pathlib import Path
F=Path(__file__).resolve().parents[1]
for root in (F/'runs/best').glob('*_CellOT'):
 h=[json.loads(p.read_text())['candidate'] for p in root.glob('hpo*/fit.json')];rr=[json.loads(p.read_text())['seed'] for p in root.glob('repeat*/fit.json')];print(root.name,'HPO',sorted(h),'REPEATS',sorted(rr))
