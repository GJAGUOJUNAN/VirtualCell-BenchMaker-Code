"""Recover original cells and normalization, then select larger training-only panels."""
from pathlib import Path
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='8'
import hashlib,json,time
import anndata as ad
import numpy as np
from scipy import sparse
R=Path('/data/gja/最终版_Benchmark');F=R/'reports/15_Fair_Model_Comparison'
OUT=Path('sensitivity/expanded_panels')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def main():
 OUT.mkdir(exist_ok=True);inventory=json.loads((F/'sources/Panel_Inventory.json').read_text());records=[]
 for d in ['D036','D045']:
  cached=sorted((OUT/'panels'/d).glob('*/manifest.json'))
  if len(cached)==4:
   records.extend(json.loads(p.read_text()) for p in cached);print('VERIFIED_PANEL_REUSE',d,flush=True);continue
  prior=next(x for x in inventory if x['dataset']==d)
  source=R/'12_Global_Benchmark_Preparation_v1/retained_data'/d/('NormanWeissman2019_filtered.h5ad' if d=='D036' else 'replogle.h5ad')
  expected=prior['manifest'].get('source_sha256',prior['manifest'].get('sha256'));assert sha(source)==expected
  data=ad.read_h5ad(source,backed='r');lookup={str(x):i for i,x in enumerate(data.obs_names)}
  assert len(lookup)==data.n_obs
  roles={};norm={}
  for role in ['train','val','query','test']:
   ref=Path(prior['roles'][role]['path']);assert sha(ref)==prior['roles'][role]['sha256']
   with np.load(ref) as z:roles[role]=dict(z)
   rows=np.array([lookup[str(x)] for x in roles[role]['cell_id']]);order=np.argsort(rows)
   matrix=data.layers['counts'] if d=='D045' and 'counts' in data.layers else data.X
   raw=sparse.csr_matrix(matrix[rows[order]])[np.argsort(order)]
   if d=='D036':raw=raw.astype('float32')
   depth=np.asarray(raw.sum(1)).ravel();assert np.all(depth>0)
   z=raw.multiply((10000/depth)[:,None]).tocsr();z.data=np.log1p(z.data);norm[role]=z.astype('float32')
  t=norm['train'];variance=(np.asarray(t.power(2).mean(0))-np.asarray(t.mean(0))**2).ravel()
  if d=='D045':variance=t.toarray().var(axis=0)
  ranked=np.argsort(variance)[::-1] if d=='D045' else np.argsort(-variance,kind='stable')
  sizes=[256,512,1000,2000] if data.n_vars>=2000 else [256,512,1000,data.n_vars]
  for g in sizes:
   cols=np.sort(ranked[:g]);genes=np.asarray(data.var_names[cols],dtype=str)
   dest=OUT/'panels'/d/str(g);dest.mkdir(parents=True,exist_ok=True);checks={};refs={}
   for role in roles:
    old=roles[role];values=norm[role][:,cols].toarray().astype('float32')
    if g==256:
     assert np.array_equal(genes,old['genes']),d+' gene axis mismatch'
     error=float(np.max(np.abs(values-old['x'])));assert error<=2e-6,(d,role,error)
     checks[role]={'gene_axis_identical':True,'maximum_expression_difference':error,'cell_order_identical':True}
    target=dest/(role+'.npz');np.savez_compressed(target,x=values,label=old['label'],group=old['group'],cell_id=old['cell_id'],genes=genes)
    refs[role]={'path':str(target),'rows':len(values),'genes':g,'sha256':sha(target),'labels':np.unique(old['label']).tolist(),'original_file_sha256':sha(Path(prior['roles'][role]['path']))}
   record={'dataset':d,'genes':g,'source_genes':data.n_vars,'source_path':str(source),'source_sha256':expected,'roles':refs,'training_only_variance_selection':True,'nested_in_larger_panels':True,'normalization':'original full released source-matrix denominator, log1p(10000*counts/depth)','original_256_reconstruction':checks,'test_expression_used_for_gene_selection':False,'maximum_requested_2000_available':data.n_vars>=2000}
   (dest/'manifest.json').write_text(json.dumps(record,indent=2));records.append(record)
   print('PANEL_READY',d,g,flush=True)
  data.file.close()
 (OUT/'panel_inventory.json').write_text(json.dumps(records,indent=2));print('ALL_PANELS_READY',len(records),flush=True)

if __name__=='__main__':main()
