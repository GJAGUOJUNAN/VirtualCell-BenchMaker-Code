"""Copy full read-only human panels into the native CRISP input schema, values unchanged."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/data/gja/virtual_cell_independent_validation_20261202')
WORK=ROOT/'runs/Fergusson2025_CRISP_v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest=json.loads((SOURCE/'panels/manifest.json').read_text())
    protocol=json.loads((ROOT/'protocol/Fergusson2025_CRISP_task.json').read_text())
    assert protocol['external_hpo'] is False and protocol['independent_donors']==6
    inventory=[]
    for receipt in manifest['folds']:
        fold=receipt['fold']['fold'];dataset=f'EVB_Fergusson2025_F{fold}'
        panel=dict(dataset=dataset,fold=fold,roles={},celltypes=manifest['selected_celltypes'],donor_roles=receipt['fold'])
        for role in ['train','val','query']:
            original=SOURCE/f'panels/fold{fold}/{role}.npz'
            assert sha(original)==receipt['roles'][role]['sha256']
            with np.load(original,allow_pickle=False) as z:old=dict(z)
            assert len(old['x'])==receipt['roles'][role]['rows']
            data=dict(old,cell_id=old['barcode'],group=old['donor'])
            destination=ROOT/f'panels/Fergusson2025_CRISP/fold{fold}/{role}.npz'
            destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():np.savez_compressed(destination,**data)
            else:
                with np.load(destination,allow_pickle=False) as z:
                    assert all(np.array_equal(z[k],v) for k,v in data.items()), 'Existing derived panel differs'
            panel['roles'][role]=dict(path=str(destination),sha256=sha(destination),rows=len(data['x']),
                                       labels=sorted(set(map(str,data['label']))),source_sha256=sha(original))
            if role=='train':
                assert set(data['celltype'])==set(manifest['selected_celltypes'])
                treatments=sorted(set(map(str,data['label']))-{'control'})
                assert len(treatments)==1
        # Only metadata and the archived checksum are used for the test role.
        # Test expression is not loaded during preparation or fitting.
        panel['roles']['test']=dict(path=str(SOURCE/f'panels/fold{fold}/test.npz'),
                                    sha256=receipt['roles']['test']['sha256'],rows=receipt['roles']['test']['rows'],labels=treatments)
        inventory.append(panel)
    for name in ['code','sources','protocol']:(WORK/name).mkdir(parents=True,exist_ok=True)
    (WORK/'sources/Panel_Inventory.json').write_text(json.dumps(inventory,indent=2))
    (WORK/'protocol/effective_protocol.json').write_text(json.dumps(dict(training_budget_seconds=1800)))
    lease=(ROOT/'runs/temporal_native_v1/code/resource_lease.py').read_text()
    assert 'GLOBAL_PROTOCOL' in lease and ".open('r')" in lease
    (WORK/'code/resource_lease.py').write_text(lease)
    result=dict(status='FULL_HUMAN_PANELS_READY',folds=inventory,test_expression_loaded=False,
                cells_removed=0,feature_selection_changed=False,normalization_changed=False,
                source_manifest_sha256=sha(SOURCE/'panels/manifest.json'),task_protocol_sha256=sha(ROOT/'protocol/Fergusson2025_CRISP_task.json'))
    (ROOT/'sources/Fergusson2025_CRISP_panels.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(status=result['status'],folds=len(inventory),training_rows=[p['roles']['train']['rows'] for p in inventory])))


if __name__=='__main__':main()
