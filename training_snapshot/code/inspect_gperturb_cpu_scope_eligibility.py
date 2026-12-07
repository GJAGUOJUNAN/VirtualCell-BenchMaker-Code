import json
from pathlib import Path
F=Path(__file__).resolve().parents[1];v=json.loads((F/'configs/current_trial_versions.json').read_text())['GPerturb'];r=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];rows=[]
for x in r:
 if x['model']!='GPerturb' or x['status']!='REAL_PREDICTION_SCORED':continue
 p=F/'runs/best'/(x['dataset']+'_GPerturb');current=[str(z) for z in p.glob('*'+v+'/fit.json')];allfits=list(p.glob('*/fit.json'));rows.append(dict(dataset=x['dataset'],suffix=v,current_fit_paths=current,historical_fits=len(allfits)))
print(json.dumps(rows))
