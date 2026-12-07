import json,collections
from pathlib import Path
F=Path(__file__).resolve().parents[1];audit=json.loads((F/'protocol/current_artifact_integrity_audit.json').read_text());counts=collections.Counter(note for r in audit['rows'] for note in r['review_notes']);models=collections.Counter(r['matrix'].split('_',1)[1] for r in audit['rows'] if r['review_notes']);print('NOTES',dict(counts));print('MODELS',dict(models))
for model in ['State','GPerturb','CPA','CellOracle','D-SPIN']:
 p=next((F/'runs/budget').glob('*_'+model+'/repeat*/fit.json'),None)
 if p:
  fit=json.loads(p.read_text());print(model,sorted(fit),{k:v for k,v in fit.items() if any(term in k.lower() for term in ['cpu','affinity','thread','lease','adapter'])})
