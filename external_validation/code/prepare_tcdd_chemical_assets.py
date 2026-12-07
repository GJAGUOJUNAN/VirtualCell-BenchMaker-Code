"""Genuine PubChem TCDD structure and native RDKit2D reference transform.

No expression, validation or test scores enter chemical feature construction.
This is a fresh native CMonge transform, not a reproduced chemCPA checkpoint.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FROZEN=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1')
REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/CMonge/repo')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out=ROOT/'assets/TCDD2022';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'receipt.json').exists(), 'Do not overwrite existing chemical assets'
    data=json.loads((ROOT/'sources/metadata/TCDD_PubChem_CID15625.json').read_text())['PropertyTable']['Properties'][0]
    assert data['CID']==15625 and data['MolecularFormula']=='C12H4Cl4O2'
    assert data['InChIKey']=='HGUFODBRKLSHSI-UHFFFAOYSA-N'
    smiles=data['ConnectivitySMILES']
    source=FROZEN/'additional_data/D054/descriptor_transform.npz'
    shutil.copyfile(source,out/'native_reference_transform.npz')
    with np.load(source,allow_pickle=False) as z:reference=dict(z)
    assert len(reference['reference_smiles'])==186
    spec=importlib.util.spec_from_file_location('native_cmonge_rdkit',REPO/'cmonge/models/rdkit.py')
    rdkit=importlib.util.module_from_spec(spec);spec.loader.exec_module(rdkit)
    started=time.monotonic()
    raw=np.asarray(rdkit.rdkit_feats(smiles),dtype=np.float64)
    raw=np.where(np.isfinite(raw),raw,0)
    assert raw.shape==reference['mean'].shape==(201,)
    columns=reference['columns']
    assert len(columns)==178 and np.all(reference['std'][columns]>.01)
    descriptor=((raw[columns]-reference['mean'][columns])/reference['std'][columns]).astype(np.float32)
    assert descriptor.shape==(178,) and np.isfinite(descriptor).all()
    np.savez_compressed(out/'tcdd_embedding.npz',tcdd=descriptor)
    (out/'chemical_provenance.json').write_text(json.dumps([dict(compound='tcdd',pubchem_cid=15625,embedding_smiles=smiles)],indent=2))
    receipt=dict(status='GENUINE_STRUCTURE_NATIVE_DESCRIPTOR_READY',compound='2,3,7,8-TCDD',pubchem_cid=15625,
                 source_url='https://pubchem.ncbi.nlm.nih.gov/compound/15625',smiles=smiles,inchikey=data['InChIKey'],
                 pubchem_response_sha256=sha(ROOT/'sources/metadata/TCDD_PubChem_CID15625.json'),
                 native_descriptor_source_sha256=sha(REPO/'cmonge/models/rdkit.py'),reference_transform_sha256=sha(source),
                 descriptor_sha256=sha(out/'tcdd_embedding.npz'),features=178,reference_molecules=186,
                 normalization='Native RDKit2D, nonfinite to0, drop validity flag, sample std ddof1, keep reference std>.01; same frozen reference transform used for D054',
                 scope='Fresh native CMonge RDKit descriptors. Not the published chemCPA embedding checkpoint; not asserted to reproduce its numeric values.',
                 chemical_feature_seconds=time.monotonic()-started,expression_or_model_scores_used=False)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))


if __name__=='__main__':main()
