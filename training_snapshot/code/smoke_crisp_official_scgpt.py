"""Actual official scGPT native embedding smoke; never a CRISP fit acceptance."""
import os,sys,json,time,hashlib,traceback
from pathlib import Path
F=Path(__file__).resolve().parents[1];sys.path.insert(0,str(F/'runtime/repos/scGPT'))
from resource_lease import acquire_cpu_block
lease,lock=acquire_cpu_block(8)
import torch,numpy as np,anndata as ad
from scgpt.tasks import embed_data
root=F/'runtime/assets/scGPT_pan_cancer';receipt=json.loads((root/'local_transfer_verified.json').read_text());panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D048')
with np.load(panel['roles']['train']['path'],allow_pickle=False) as z:x=z['x'][:4].copy();genes=z['genes'].astype(str)
a=ad.AnnData(x);a.var['gene_name']=genes;torch.set_num_threads(8);torch.manual_seed(44089);np.random.seed(44089);beg=time.monotonic()
vocab=json.loads((root/'vocab.json').read_text());matched=sum(g in vocab for g in genes);assert matched>0
result=embed_data(a,root,gene_col='gene_name',batch_size=4,device='cpu',use_fast_transformer=False,return_new_adata=True)
features=np.asarray(result.X);assert features.shape==(4,512) and np.isfinite(features).all() and np.all(np.linalg.norm(features,axis=1)>0)
np.save(F/'protocol/CRISP_official_scGPT_native_smoke_features.npy',features)
out=dict(status='OFFICIAL_SCGPT_NATIVE_512D_EMBEDDING_CPU_SMOKE_PASS',cells=4,dataset='D048',role='train',shape=list(features.shape),matched_genes=matched,total_genes=len(genes),seconds=time.monotonic()-beg,cpu_resource_lease=lease,checkpoint_sha256=receipt['files']['best_model.pt']['sha256'],frozen_endpoint_unchanged=True,not_a_CRISP_training_or_NPU_parity_acceptance=True,pretraining_exposure='Unknown benchmark exposure in official pretraining; disclose in report')
(F/'protocol/CRISP_official_scGPT_native_smoke.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
