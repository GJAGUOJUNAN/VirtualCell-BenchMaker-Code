import json
from pathlib import Path
F=Path(__file__).resolve().parents[1]
rows=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows']
for m in ['scNODE','MIOFlow','TIGON','scChronos','PROFET']:
 r=next(x for x in rows if x['model']==m);p=Path(r['run_path'])
 print(m,p)
 fit=json.loads((p/'fit.json').read_text());print(json.dumps(fit,ensure_ascii=False)[:6500]);print((p/'scores.csv').read_text().splitlines()[:2])
 print('NPZ',list(p.glob('*.npz')))
