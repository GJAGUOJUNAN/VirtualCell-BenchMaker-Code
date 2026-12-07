import os,json
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from pathlib import Path
import numpy as np,pandas as pd,anndata as ad
F=Path(__file__).resolve().parents[1];p=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D048')
with np.load(p['roles']['train']['path'],allow_pickle=False) as z:labels=z['label'].astype(str);data=ad.AnnData(z['x'],obs=pd.DataFrame({'split':['train']*len(labels),'condition':labels,'cov_drug_name':['pooled_'+s for s in labels]},index=z['cell_id']))
t=data[data.obs['split']=='train'];it=dict(zip(t.obs.index,range(len(t))));result={}
for key in ['condition','cov_drug_name']:
 g=t.obs.groupby(key,observed=False);apply=g.apply(lambda group:[it[i] for i in group.index]);result[key]={'groups':[repr(k) for k in g.groups.keys()],'apply_type':str(type(apply)),'dict_keys':[repr(k) for k in dict(apply).keys()],'obs_labels':[repr(v) for v in t.obs[key].unique()]}
(F/'protocol/CRISP_native_sampler_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
