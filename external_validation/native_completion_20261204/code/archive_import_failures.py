"""Keep startup failures before an environment-only retry; never discard a fit."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    assert ROOT==Path('/data/gja/virtual_cell_native_completion_20261204')
    dest=ROOT/'logs/import_failure_before_CANN_environment'
    assert not dest.exists();dest.mkdir()
    status=json.loads((ROOT/'sources/dispatch_status.json').read_text());records=[]
    assert status['counts']['RUNNING']==0
    for job in status['jobs']:
        if job['model']!='MAP':continue
        assert job['status']=='REVIEW_REQUIRED' and job['exit_code']!=0
        native=Path(job['work'])/'runs/budget'/(job['dataset']+'_MAP')
        assert str(native.resolve()).startswith(str(ROOT.resolve())+'/work/')
        assert not list(native.glob('repeat*/fit.json')) and not list(native.glob('repeat*/training_trace.json'))
        log=ROOT/'logs'/(job['name']+'.log');text=log.read_text()
        assert 'libhccl.so: cannot open shared object file' in text
        copied=[]
        for suffix in ['.log','.launch.json','.result.json']:
            source=ROOT/'logs'/(job['name']+suffix);target=dest/source.name
            assert source.resolve().parent==(ROOT/'logs').resolve() and target.resolve().parent==dest.resolve()
            digest=hashlib.sha256(source.read_bytes()).hexdigest();source.rename(target);copied.append(dict(file=target.name,sha256=digest))
        records.append(dict(job=job['name'],original_failure_preserved=copied,optimizer_steps=0,native_training_entered=False,model_test_expression_loaded=False))
    assert len(records)==12
    receipt=dict(status='PRE_TRAINING_IMPORT_FAILURES_PRESERVED',recorded_utc=datetime.now(timezone.utc).isoformat(),jobs=records,
        correction='Load existing CANN runtime environment before imports, including CPU MAP because transformers probes installed torch_npu',
        model_or_asset_files_modified=False,data_splits_or_seeds_changed=False,optimizer_restart=False)
    (ROOT/'sources/MAP_import_failure_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(dict(status=receipt['status'],jobs=len(records))),flush=True)

if __name__=='__main__':main()
