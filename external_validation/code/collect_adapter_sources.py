"""Archive the exact externally executed source/provenance, not checkpoints or raw RNA."""
import hashlib
import json
from pathlib import Path
from complete_tcdd_ranges import ROOT, REMOTE, connect

WORKS=['temporal_native_v1','TCDD2022_CPA_v2','TCDD2022_CellOT_v1','TCDD2022_scVIDR_v1',
       'TCDD2022_scPILOT_v1','TCDD2022_chemCPA_v1','TCDD2022_PRnet_v1',
       'TCDD2022_CMonge_v1','TCDD2022_D-SPIN_v1','TCDD2022_scDiffusion_v1',
       'Fergusson2025_CRISP_v1']


def main():
    client=connect();sftp=client.open_sftp();sftp.get_channel().settimeout(30)
    manifest={}
    def copy(remote,local):
        with sftp.open(REMOTE+'/'+remote,'rb') as handle:content=handle.read()
        local.parent.mkdir(parents=True,exist_ok=True);local.write_bytes(content)
        manifest[str(local.relative_to(ROOT)).replace('\\','/')]=dict(remote=remote,sha256=hashlib.sha256(content).hexdigest(),bytes=len(content))
    try:
        for work in WORKS:
            base=f'runs/{work}'
            for folder in ['code','sources','protocol']:
                for name in sftp.listdir(REMOTE+'/'+base+'/'+folder):
                    if Path(name).suffix not in ['.py','.json']:continue
                    copy(f'{base}/{folder}/{name}',ROOT/'sources/adapter_snapshots'/work/folder/name)
        for model,slug in [('CellOT','cellot'),('chemCPA','chemcpa'),('PRnet','prnet')]:
            for path in (ROOT/f'results/tcdd_{slug}/fit_metadata').glob('*.json'):
                fit=json.loads(path.read_text(encoding='utf-8'))
                original=fit.get('failed_training_attempt_preserved',fit.get('failed_attempt_preserved'))
                assert original.startswith(REMOTE+'/runs/')
                original=original[len(REMOTE)+1:]
                for name in ['status.json','training_trace.json']:
                    copy(original+'/'+name,ROOT/f'sources/failures/{slug}'/path.stem/name)
        failures=ROOT/'sources/failures/tcell';failures.mkdir(parents=True,exist_ok=True)
        for name in ['tcell_counts.err','tcell_counts_resumed.err','tcell_counts_pooled.err','tcell_counts_pooled.log']:
            old=ROOT/'logs'/name
            if old.exists():
                dest=failures/name;dest.write_bytes(old.read_bytes())
                manifest[str(dest.relative_to(ROOT)).replace('\\','/')]=dict(local_source='logs/'+name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size)
        (ROOT/'sources/executed_source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(dict(archived_files=len(manifest),total_bytes=sum(r['bytes'] for r in manifest.values()),raw_data_or_weights_copied=False)))
    finally:sftp.close();client.close()


if __name__=='__main__':main()
