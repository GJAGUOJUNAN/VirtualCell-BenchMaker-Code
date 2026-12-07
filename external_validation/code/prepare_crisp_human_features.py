"""Full native scGPT features on a parity-approved backend, with measured per-fit cold charge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'runs/Fergusson2025_CRISP_v1'
BENCH=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
sys.path.insert(0,str(WORK/'code'))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int,required=True);parser.add_argument('--card',type=int,required=True);args=parser.parse_args()
    gate=json.loads((ROOT/'sources/CRISP_scGPT_npu_gate_v4.json').read_text());assert gate['status']=='PASS'
    from resource_lease import acquire_cpu_block
    lease,lock=acquire_cpu_block(8)
    import anndata as ad
    import numpy as np
    import torch
    import torch_npu
    from crisp_scgpt_fast_import import load_native_scgpt
    embed_data=load_native_scgpt()
    torch.set_num_threads(8);torch.backends.mha.set_fastpath_enabled(False);torch.manual_seed(77129);np.random.seed(77129)
    device=f'npu:{args.card}';torch.npu.set_device(device);torch.npu.manual_seed_all(77129)
    panel=json.loads((WORK/'sources/Panel_Inventory.json').read_text())[args.fold]
    arrays={};symbols=None;input_sha={};sizes={}
    for role in ['train','val','query']:
        path=Path(panel['roles'][role]['path']);assert sha(path)==panel['roles'][role]['sha256'];input_sha[role]=sha(path)
        with np.load(path,allow_pickle=False) as z:arrays[role]={k:z[k] for k in ['x','cell_id','genes','gene_symbols']}
        if symbols is None:symbols=arrays[role]['gene_symbols']
        assert np.array_equal(symbols,arrays[role]['gene_symbols']);sizes[role]=len(arrays[role]['x'])
    assets=BENCH/'runtime/assets/scGPT_pan_cancer';asset=json.loads((assets/'local_transfer_verified.json').read_text())
    vocab=json.loads((assets/'vocab.json').read_text());matched=sum(g in vocab for g in symbols);assert matched>128
    data=ad.AnnData(np.vstack([arrays[r]['x'] for r in ['train','val','query']]));data.var['gene_name']=symbols
    out=WORK/'runtime/cache/CRISP_scGPT'/panel['dataset'];out.mkdir(parents=True,exist_ok=True)
    assert not (out/'receipt.json').exists(), 'Do not recompute completed immutable features'
    status=dict(status='FULL_NATIVE_FEATURE_ENCODING',fold=args.fold,card=args.card,roles=sizes,
                matched_genes=matched,started_unix=time.time(),cpu_resource_lease=lease,test_expression_loaded=False)
    (out/'status.json').write_text(json.dumps(status,indent=2))
    torch.npu.synchronize();started=time.monotonic()
    result=embed_data(data,assets,gene_col='gene_name',batch_size=64,device=device,
                      use_fast_transformer=False,return_new_adata=True)
    torch.npu.synchronize();cold=time.monotonic()-started;features=np.asarray(result.X)
    assert features.shape==(sum(sizes.values()),512) and np.isfinite(features).all()
    assert cold<1800, 'Full original feature preparation alone exceeds fixed per-fit budget'
    payload={};offset=0
    for role in ['train','val','query']:
        payload[role+'_features']=features[offset:offset+sizes[role]]
        payload[role+'_cell_id']=arrays[role]['cell_id'];offset+=sizes[role]
    np.savez_compressed(out/'features.npz',**payload)
    receipt=dict(status='NATIVE_OFFICIAL_SCGPT_FEATURES_PREPARED_NOT_CRISP_FIT',dataset=panel['dataset'],fold=args.fold,
                 roles=sizes,matched_genes=matched,genes=256,features_sha256=sha(out/'features.npz'),input_sha256=input_sha,
                 checkpoint_sha256=asset['files']['best_model.pt']['sha256'],cold_encoding_seconds=cold,
                 cpu_resource_lease=lease,backend=device,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 peak_npu_allocated_bytes=torch.npu.max_memory_allocated(args.card),
                 backend_gate_sha256=sha(ROOT/'sources/CRISP_scGPT_npu_gate_v4.json'),
                 import_facade_sha256=sha(ROOT/'code/crisp_scgpt_import.py'),
                 source_sha256=sha(BENCH/'runtime/repos/scGPT/scgpt/tasks/cell_emb.py'),
                 test_expression_loaded=False,cells_removed=0,pretraining_exposure='Unknown official scGPT source-study overlap; disclose',
                 per_fit_charge_policy='Every seed fit is charged this full original-panel encoding interval, even on cache hit; native head CPU time added within1800s gate',
                 completed_unix=time.time())
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2));status.update(status='FEATURES_COMPLETE',cold_encoding_seconds=cold)
    (out/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
