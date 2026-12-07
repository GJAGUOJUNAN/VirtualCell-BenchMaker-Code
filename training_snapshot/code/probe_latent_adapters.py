"""Actual frozen training RNA smoke checks; not benchmark fits or new scored matrices."""
import json,sys
from pathlib import Path
import anndata as ad,numpy as np,pandas as pd,torch
F=Path(__file__).resolve().parents[1];torch.set_num_threads(8)
p=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D048')
with np.load(p['roles']['train']['path'],allow_pickle=False) as z:tr=dict(z)
name=sys.argv[1]
if name=='scVIDR':
 import scvidr_native_trial as adapter
 m=adapter.module('cpu',len(tr['genes']));m.eval();x=torch.tensor(tr['x'][:16]);i=m.inference(x);g=m.generative(i['z']);loss=m.loss({'X':x},i,g).loss;assert torch.isfinite(loss);loss.backward()
else:
 import scpilot_native_trial as adapter
 data=ad.AnnData(tr['x'],obs=pd.DataFrame({'condition':tr['label'],'context':tr['group'].astype(str)},index=tr['cell_id']),var=pd.DataFrame(index=tr['genes']));m=adapter.place(adapter.EGD_model(data,n_latent=100,n_hidden=800,use_discriminator=True),'cpu');m.module.eval();loss=m.module(torch.tensor(tr['x'][:16]))[-1];parts=adapter.gradients(m.module,loss);assert torch.isfinite(loss['VAE_loss']) and torch.isfinite(loss['dl']) and all(torch.isfinite(g).all() for g in list(parts[1])+list(parts[3]) if g is not None)
print('FROZEN_TRAIN_RNA_NATIVE_CPU_FORWARD_BACKWARD_PASS',name,'NOT_A_BENCHMARK_FIT')
