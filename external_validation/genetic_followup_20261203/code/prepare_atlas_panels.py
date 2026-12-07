"""One immutable animal-disjoint Atlas panel, training-only output genes and real raw counts."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def normalize(counts):
    ar=counts.astype(np.float32);ar=ar.multiply(10000/np.maximum(1,np.asarray(ar.sum(1)).ravel())[:,None]).tocsr();ar.data=np.log1p(ar.data);return ar


def main():
    protocol=json.loads((ROOT/'protocol/Atlas2026_cohort.json').read_text(encoding='utf-8'))
    receipt=json.loads((ROOT/'sources/atlas_count_extraction_status.json').read_text(encoding='utf-8'));assert receipt['status']=='ORIGINAL_SELECTED_COUNTS_READY'
    selected=pd.read_csv(ROOT/'protocol/Atlas2026_selected_cells.csv');folder=ROOT/'raw/Atlas2026_selected'
    matrices=[];ids=[];genes=None;gene_ids=None
    for row in receipt['shards']:
        name=row['shard'];p=folder/(name+'_counts.npz');assert sha(p)==row['counts_sha256']
        ident=read(folder/(name+'_identity.npz'));assert sha(folder/(name+'_identity.npz'))==row['identity_sha256']
        if genes is None:genes=ident['genes'];gene_ids=ident['gene_ids']
        assert np.array_equal(genes,ident['genes']) and np.array_equal(gene_ids,ident['gene_ids'])
        matrices.append(sparse.load_npz(p));ids.extend(ident['cell_id'])
    assert len(ids)==len(set(ids))==len(selected)==4608
    lookup={str(x):i for i,x in enumerate(ids)};counts=sparse.vstack(matrices).tocsr()[np.array([lookup[x] for x in selected.cell_id])]
    labels=selected.gene_target.replace({'Non_target':'control'}).to_numpy(dtype=str)
    symbols=genes.copy();freq=Counter(genes);genes=np.array([g if freq[g]==1 else g+'__'+i for g,i in zip(genes,gene_ids)])
    assert len(set(genes))==len(genes)
    role=selected.role.to_numpy();groups=selected.source.to_numpy(dtype=str)
    masks=dict(train=role=='train',val=role=='val',query=(role=='test')&(labels=='control'),test=(role=='test')&(labels!='control'))
    norm=normalize(counts[masks['train']]);variance=np.asarray(norm.multiply(norm).mean(0)).ravel()-np.asarray(norm.mean(0)).ravel()**2
    required=[int(np.flatnonzero(genes==g)[0]) for g in protocol['targets'] if np.any(genes==g)]
    cols=np.array((required+[int(i) for i in np.argsort(-variance,kind='stable') if i not in set(required)])[:256])
    paneldir=ROOT/'panels/Atlas2026';paneldir.mkdir(parents=True,exist_ok=True)
    cr=ROOT/'runtime/native_counts'/protocol['dataset'];cr.mkdir(parents=True,exist_ok=True)
    roles={};crroles={}
    for name,mask in masks.items():
        raw=counts[mask];x=normalize(raw)[:,cols].toarray().astype(np.float32);path=paneldir/(name+'.npz')
        assert not path.exists(),'Completed derived panel immutable'
        cells=selected.cell_id.to_numpy(dtype=str)[mask]
        np.savez_compressed(path,x=x,genes=genes[cols],gene_ids=gene_ids[cols],gene_symbols=symbols[cols],cell_id=cells,label=labels[mask],group=groups[mask],mouse=groups[mask],
                            sample_label=selected.sample_label.to_numpy(dtype=str)[mask],scp_name=selected.scp_name.to_numpy(dtype=str)[mask])
        roles[name]=dict(path=str(path),sha256=sha(path),rows=len(x),labels=sorted(set(labels[mask])),animals=sorted(set(groups[mask])))
        if name in ['train','query','val']:
            cp=cr/(name+'_counts.npz');sparse.save_npz(cp,raw)
            np.savez_compressed(cr/(name+'_identity.npz'),cell_id=cells,selected_columns=cols,genes=genes,gene_ids=gene_ids)
            crroles[name]=dict(panel_sha256=sha(path),counts_sha256=sha(cp))
    (cr/'manifest.json').write_text(json.dumps(dict(roles=crroles,raw_RNA_genes=19070,output_genes=256,normalization='Full-gene original counts retained, per-cell library totals, logCP10K output projection'),indent=2))
    panel=dict(dataset=protocol['dataset'],study='Shi2026',fold=0,roles=roles,targets=protocol['targets'],native_counts=str(cr),
               train_mice=protocol['train_animals'],val_mice=protocol['validation_animals'],test_mice=protocol['test_animals'])
    (ROOT/'sources/Panel_Inventory.json').write_text(json.dumps([panel],indent=2))
    result=dict(status='FROZEN_ATLAS_PANELS_READY',dataset=protocol['dataset'],independent_animals=16,train_animals=6,val_animals=2,test_animals=8,
                targets=protocol['targets'],role_rows={r:v['rows'] for r,v in roles.items()},output_genes=256,raw_RNA_genes=19070,
                missing_measured_target_genes=[g for g in protocol['targets'] if g not in set(genes)],protocol_sha256=sha(ROOT/'protocol/Atlas2026_cohort.json'),
                feature_selection='Training-only logRNA variance plus measured target genes; no test DE or model outcomes',
                original_counts_preserved=True,model_training_started=False,completed_utc=datetime.now(timezone.utc).isoformat())
    (ROOT/'sources/atlas_panel_receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
