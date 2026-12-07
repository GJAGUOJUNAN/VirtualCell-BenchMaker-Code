"""Prepare full native official scGPT CRISP inputs,never test RNA; charge recorded cold cost to each later fit."""
import os,sys,time,json,hashlib,fcntl,traceback
from pathlib import Path
F=Path(__file__).resolve().parents[1];sys.path.insert(0,str(F/'runtime/repos/scGPT'))
from resource_lease import acquire_cpu_block

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
INITIAL_CPU_AFFINITY=set(os.sched_getaffinity(0))
def main():
 import numpy as np,pandas as pd,torch,anndata as ad
 from scgpt.tasks import embed_data
 assets=F/'runtime/assets/scGPT_pan_cancer';asset=json.loads((assets/'local_transfer_verified.json').read_text());panels={p['dataset']:p for p in json.loads((F/'sources/Panel_Inventory.json').read_text())};roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];datasets=[r['dataset'] for r in roster if r['model']=='CRISP' and r['status']=='REAL_PREDICTION_SCORED'];root=F/'runtime/cache/CRISP_scGPT';root.mkdir(parents=True,exist_ok=True)
 with (root/'batch.lock').open('a') as batchlock:
  try:fcntl.flock(batchlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('CRISP_NATIVE_FEATURE_BATCH_ALREADY_RUNNING')
  for d in datasets:
   panel=panels[d];out=root/d;out.mkdir(exist_ok=True);receipt=out/'receipt.json'
   if receipt.exists():
    old=json.loads(receipt.read_text());assert old['checkpoint_sha256']==asset['files']['best_model.pt']['sha256'];assert all(sha(Path(panel['roles'][r]['path']))==old['input_sha256'][r] for r in ['train','val','query']);assert sha(out/'features.npz')==old['features_sha256'];continue
   lease,cpulock=acquire_cpu_block(8)
   try:
    torch.set_num_threads(8);torch.manual_seed(77129);np.random.seed(77129);arrays={};genes=None;input_sha={};sizes={}
    for r in ['train','val','query']:
     p=Path(panel['roles'][r]['path']);assert sha(p)==panel['roles'][r]['sha256'];input_sha[r]=sha(p)
     with np.load(p,allow_pickle=False) as z:arrays[r]={k:z[k] for k in ['x','cell_id','genes']}
     if genes is None:genes=arrays[r]['genes'].astype(str)
     assert np.array_equal(genes,arrays[r]['genes']);sizes[r]=len(arrays[r]['x'])
    symbols=genes.copy()
    if d=='D007':
     p=Path('/data/gja/最终版_Benchmark/12_Global_Benchmark_Preparation_v1/retained_data/D007/GSE206741_gene_metadata.tsv.gz');meta=pd.read_csv(p,sep='\t');lookup=dict(zip(meta['id'].astype(str),meta.gene_short_name.astype(str)));symbols=np.array([lookup.get(g,'') for g in genes])
    vocab=json.loads((assets/'vocab.json').read_text());matched=sum(g in vocab for g in symbols);assert matched>0,(d,'No genuine gene symbols in official vocabulary')
    data=ad.AnnData(np.vstack([arrays[r]['x'] for r in ['train','val','query']]));data.var['gene_name']=symbols;beg=time.monotonic();print('ENCODING',d,sizes,'matched',matched,flush=True)
    result=embed_data(data,assets,gene_col='gene_name',batch_size=64,device='cpu',use_fast_transformer=False,return_new_adata=True);features=np.asarray(result.X);cold=time.monotonic()-beg;assert features.shape==(sum(sizes.values()),512) and np.isfinite(features).all();result_arrays={};offset=0
    for r in ['train','val','query']:result_arrays[r+'_features']=features[offset:offset+sizes[r]];result_arrays[r+'_cell_id']=arrays[r]['cell_id'];offset+=sizes[r]
    tmp=out/'features.tmp.npz';np.savez_compressed(tmp,**result_arrays);tmp.replace(out/'features.npz');record=dict(dataset=d,status='NATIVE_OFFICIAL_SCGPT_FEATURES_PREPARED_NOT_CRISP_FIT',roles=sizes,matched_genes=matched,genes=len(genes),input_sha256=input_sha,checkpoint_sha256=asset['files']['best_model.pt']['sha256'],features_sha256=sha(out/'features.npz'),cold_encoding_seconds=cold,per_fit_charge_policy='Every fit must charge this complete cold encoding cost even on cache hit; query cost disclosed separately; no cached budget evasion',cpu_resource_lease=lease,test_expression_loaded=False,source_sha256=sha(F/'runtime/repos/scGPT/scgpt/tasks/cell_emb.py'),pretraining_exposure='Unknown benchmark overlap; disclose',completed_unix=time.time());temp=out/'receipt.tmp';temp.write_text(json.dumps(record,indent=2));temp.replace(receipt);print('NATIVE_FEATURES_COMPLETE',d,cold,flush=True)
   finally:
    cpulock.close()
    # Restore full allowed cores before computing canonical block IDs for next dataset.
    for task in Path('/proc/self/task').iterdir():
     try:os.sched_setaffinity(int(task.name),INITIAL_CPU_AFFINITY)
     except ProcessLookupError:pass
if __name__=='__main__':main()
