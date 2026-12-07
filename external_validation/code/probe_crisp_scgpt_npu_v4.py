"""Check unchanged official scGPT embeddings on CPU and Ascend using train cells only."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
BENCH=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
SOURCE=Path('/data/gja/virtual_cell_independent_validation_20261202')
sys.path.insert(0,str(ROOT/'runs/temporal_native_v1/code'))
sys.path.insert(0,str(BENCH/'runtime/repos/scGPT'))


def main():
    output=ROOT/'sources/CRISP_scGPT_npu_gate_v4.json'
    assert not output.exists(), 'Preserve completed native gate evidence'
    from resource_lease import acquire_cpu_block
    lease,lock=acquire_cpu_block(8)
    state=dict(status='RUNNING',training_started=False,test_expression_loaded=False,started_unix=time.time())
    output.write_text(json.dumps(state,indent=2))
    try:
        import anndata as ad
        import numpy as np
        import torch
        import torch_npu
        from crisp_scgpt_fast_import import load_native_scgpt
        embed_data=load_native_scgpt()
        torch.set_num_threads(8)
        with np.load(SOURCE/'panels/fold0/train.npz',allow_pickle=False) as z:
            symbols=z['gene_symbols'];barcodes=z['barcode'];matrix=z['x']
        ids=sorted(range(len(barcodes)),key=lambda i:hashlib.sha256(str(barcodes[i]).encode()).hexdigest())[:32]
        data=ad.AnnData(matrix[ids].copy());data.var['gene_name']=symbols
        assets=BENCH/'runtime/assets/scGPT_pan_cancer'
        vocab=json.loads((assets/'vocab.json').read_text())
        assert len(symbols)==256 and sum(g in vocab for g in symbols)>128
        results=[];elapsed=[]
        for device in ['cpu','npu:0']:
            torch.manual_seed(77129);np.random.seed(77129)
            if device.startswith('npu'):
                torch.backends.mha.set_fastpath_enabled(False)
                torch.npu.set_device(device);torch.npu.manual_seed_all(77129);torch.npu.synchronize()
            state.update(stage='ENCODING_'+device,stage_started_unix=time.time());output.write_text(json.dumps(state,indent=2))
            tick=time.monotonic()
            result=embed_data(data.copy(),assets,gene_col='gene_name',batch_size=64,device=device,
                              use_fast_transformer=False,return_new_adata=True)
            if device.startswith('npu'):torch.npu.synchronize()
            results.append(np.asarray(result.X));elapsed.append(time.monotonic()-tick)
        cpu,npu=results
        assert cpu.shape==npu.shape==(32,512) and np.isfinite(cpu).all() and np.isfinite(npu).all()
        diff=float(np.max(np.abs(cpu-npu)))
        passed=bool(np.allclose(cpu,npu,atol=.005,rtol=.005))
        state.update(status='PASS' if passed else 'FAILED_NATIVE_FEATURE_PARITY',native_device_only=True,npu_attention='Dense native Transformer path, MHA fastpath disabled on NPU only to avoid unsupported NestedTensor. Original CPU fastpath retained as reference; masks and equations unchanged',import_facade='Skip unused scBank imports; construct same full official token IDs once with exact dictionary equality. Model/collator/embedding functions unchanged',
                     max_abs_error=diff,absolute_tolerance=.005,relative_tolerance=.005,
                     cpu_seconds=elapsed[0],npu_seconds=elapsed[1],cpu_resource_lease=lease,
                     cells=32,matched_genes=sum(g in vocab for g in symbols),source_genes=256,
                     barcodes=[str(barcodes[i]) for i in ids],
                     official_api='embed_data unchanged, batch64, use_fast_transformer=False; same seeded DataCollator and full512D normalized CLS feature',
                     input_selection='First32 SHA256-sorted original training barcodes; no model score or test outcome used',
                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     source_sha256=hashlib.sha256((BENCH/'runtime/repos/scGPT/scgpt/tasks/cell_emb.py').read_bytes()).hexdigest(),
                     torch_version=torch.__version__,completed_unix=time.time())
        output.write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
        if not passed:raise SystemExit(2)
    except Exception:
        state.update(status='FAILED_INTERFACE_OR_BACKEND',error=traceback.format_exc(),completed_unix=time.time())
        output.write_text(json.dumps(state,indent=2));raise


if __name__=='__main__':main()
