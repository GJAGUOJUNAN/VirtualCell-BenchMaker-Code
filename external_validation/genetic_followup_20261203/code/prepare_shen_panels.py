"""Prepare mouse-disjoint known-target panels from complete original integer counts."""
from datetime import datetime,timezone
from collections import Counter
import gzip,hashlib,io,json,time,tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
ALIASES={'mSafe':'control','Trem2':'Trem2','Rraga':'Rraga','Fasn':'Fasn','Clu':'Clu','Dpp6':'Dpp6',
         'Tbk1':'Tbk1','Flcn':'Flcn','Gfap':'Gfap','C9orf72':'C9orf72','Cfap410':'Cfap410',
         'Stk39':'Stk39','Lrrk2':'Lrrk2','Ndufaf':'Ndufaf2','Sh3gl2':'Sh3gl2','Srf':'Srf','Rbfox':'Rbfox3','Olig2':'Olig2'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def order(mouse,barcode):return hashlib.sha256(f'Shen2026|{mouse}|{barcode}'.encode()).hexdigest()
def read_member(archive,keyword):
    members=[m for m in archive.getmembers() if m.isfile() and keyword in m.name];assert len(members)==1
    content=archive.extractfile(members[0]).read()
    return gzip.decompress(content) if members[0].name.endswith('.gz') else content


def main():
    started=time.time();design=json.loads((ROOT/'protocol/Shen2026_design.json').read_text())
    receipt=json.loads((ROOT/'sources/shen_download_status.json').read_text());assert receipt['status']=='ORIGINAL_RNA_ARCHIVES_READY'
    data={};coverage=[];qc_rows=[]
    with threadpool_limits(limits=8):
        for mouse in design['mice']:
            item=receipt['files'][mouse];path=ROOT/'raw/Shen2026'/item['file'];assert sha(path)==item['sha256']
            with tarfile.open(path,'r:gz') as archive:
                features=np.array([s.split('\t') for s in read_member(archive,'features.tsv').decode().splitlines()])
                barcodes=np.array(read_member(archive,'barcodes.tsv').decode().splitlines(),dtype=str)
                matrix=mmread(io.BytesIO(read_member(archive,'matrix.mtx'))).tocsr()
            assert matrix.shape==(len(features),len(barcodes)) and np.all(matrix.data>=0) and np.array_equal(matrix.data,np.rint(matrix.data))
            rna=np.flatnonzero(np.char.startswith(features[:,0].astype(str),'ENSMUSG'))
            ids=features[rna,0].astype(str);symbols=features[rna,1].astype(str);frequencies=Counter(symbols)
            genes=np.array([g if frequencies[g]==1 else g+'__'+identifier for g,identifier in zip(symbols,ids)])
            assert len(set(genes))==len(genes) and len(set(ids))==len(ids)
            if mouse==design['mice'][0]:
                duplicate_map=[dict(symbol=g,ensembl=identifier,unique_input_name=name) for g,identifier,name in zip(symbols,ids,genes) if frequencies[g]>1]
                (ROOT/'sources/shen_duplicate_symbols.json').write_text(json.dumps(dict(
                    policy='Retain each original integer-count row and stable ENSEMBL ID; append stable ID only where a symbol is duplicated. No count merging or arbitrary row dropping.',
                    mappings=duplicate_map),indent=2))
            counts=matrix[rna].T.tocsr().astype(np.int32)
            guide_idx=np.flatnonzero(np.char.endswith(features[:,1].astype(str),'_gRNA'));assert len(guide_idx)>=18
            guide=(matrix[guide_idx].T>0).tocsr();ng=np.asarray(guide.sum(1)).ravel()
            labels=np.repeat('EXCLUDED',len(barcodes));single=np.flatnonzero(ng==1)
            for cell in single:
                name=features[guide_idx[guide[cell].indices[0]],1].removesuffix('_gRNA')
                if name in ALIASES:labels[cell]=ALIASES[name]
            # dtype must hold the longest real target, including Ndufaf2 and Cfap410.
            labels=np.array([str(v) for v in labels],dtype=str)
            total=np.asarray(counts.sum(1)).ravel();detected=np.asarray((counts>0).sum(1)).ravel()
            mt=np.char.startswith(np.char.lower(genes),'mt-');mito=np.asarray(counts[:,mt].sum(1)).ravel()/np.maximum(total,1)
            qc=(detected>=200)&(detected<=7000)&(mito<.15)&(labels!='EXCLUDED')
            for label in ['control']+sorted(set(ALIASES.values())-{'control'}):
                coverage.append(dict(mouse=mouse,batch=mouse.split('_')[0],condition=label,cells=int(np.sum(qc&(labels==label)))))
            qc_rows.append(dict(mouse=mouse,original_cells=len(barcodes),single_guide_cells=int(len(single)),QC_assigned_cells=int(qc.sum()),
                                excluded_Myrf_or_other=int(np.sum((ng==1)&(labels=='EXCLUDED'))),multiple_guide_cells=int(np.sum(ng>1))))
            data[mouse]=dict(counts=counts,genes=genes,gene_ids=ids,barcodes=barcodes,labels=labels,qc=qc,total=total)
            print(json.dumps(qc_rows[-1]),flush=True)
    table=pd.DataFrame(coverage);table.to_csv(ROOT/'sources/shen_mouse_condition_coverage.csv',index=False)
    pd.DataFrame(qc_rows).to_csv(ROOT/'sources/shen_QC.csv',index=False)
    assert all(table[(table.condition=='control')].cells>=32), 'Insufficient mSafe controls for the frozen five-mouse panel'
    matrix=table.pivot(index='condition',columns='mouse',values='cells')
    eligible=[g for g in matrix.index if g!='control' and np.all(matrix.loc[g]>=16)]
    TFs=[g for g in ['Srf','Olig2'] if g in eligible]
    remaining=sorted(set(eligible)-set(TFs),key=lambda g:hashlib.sha256(('Shen2026|'+g).encode()).hexdigest())
    targets=(TFs+remaining)[:8];assert len(targets)>=2,'No sufficiently covered multitarget panel under the frozen rule'
    selected={};selection=[]
    for mouse,d in data.items():
        ix=[]
        for label in ['control']+targets:
            eligible_cells=np.flatnonzero(d['qc']&(d['labels']==label))
            chosen=sorted(eligible_cells,key=lambda i:order(mouse,str(d['barcodes'][i])))[:64]
            ix.extend(chosen)
            selection.extend(dict(mouse=mouse,condition=label,barcode=str(d['barcodes'][i])) for i in chosen)
        selected[mouse]=np.array(ix,dtype=int)
    (ROOT/'protocol/Shen2026_selected_cells.json').write_text(json.dumps(selection,indent=2))
    (ROOT/'sources/shen_guide_mapping.json').write_text(json.dumps(dict(mapping=ALIASES,
        evidence=['GSE274058 original feature names and GEO library target list','Author SupplementaryData1 actual18locus library'],
        excluded='Myrf_gRNA not in author18locus panel; GFP and guides never RNA features'),indent=2))
    inventory=[]
    for fold in range(5):
        test=design['mice'][fold];val=design['mice'][(fold+1)%5];train=[m for m in design['mice'] if m not in [test,val]]
        first=data[train[0]];genes=first['genes']
        assert all(np.array_equal(d['genes'],genes) and np.array_equal(d['gene_ids'],first['gene_ids']) for d in data.values())
        def raw(mice,role):
            parts=[];metadata=[]
            for mouse in mice:
                d=data[mouse];ix=selected[mouse]
                if role=='query':ix=ix[d['labels'][ix]=='control']
                elif role=='test':ix=ix[d['labels'][ix]!='control']
                parts.append(d['counts'][ix]);metadata.extend((mouse,str(d['barcodes'][i]),str(d['labels'][i])) for i in ix)
            return sparse.vstack(parts).tocsr(),metadata
        raw_roles={r:raw(ms,r) for r,ms in [('train',train),('val',[val]),('query',[test]),('test',[test])]}
        def normalized(counts):
            ar=counts.astype(np.float32);ar=ar.multiply(10000/np.maximum(1,np.asarray(ar.sum(1)).ravel())[:,None]).tocsr();ar.data=np.log1p(ar.data);return ar
        trnorm=normalized(raw_roles['train'][0]);variance=np.asarray(trnorm.multiply(trnorm).mean(0)).ravel()-np.asarray(trnorm.mean(0)).ravel()**2
        required=[int(np.flatnonzero(genes==g)[0]) for g in targets if np.any(genes==g)]
        order_genes=list(required)+[int(i) for i in np.argsort(-variance,kind='stable') if i not in set(required)]
        cols=np.asarray(order_genes[:256]);assert len(set(cols))==256
        dataset=f'EVG_Shen2026_F{fold}';folder=ROOT/f'panels/Shen2026/fold{fold}';folder.mkdir(parents=True,exist_ok=True)
        count_folder=ROOT/'runtime/native_counts'/dataset;count_folder.mkdir(parents=True,exist_ok=True)
        roles={};count_receipt={}
        for role,(counts,meta) in raw_roles.items():
            x=normalized(counts)[:,cols].toarray().astype(np.float32);mice=np.array([m[0] for m in meta]);bc=np.array([m[1] for m in meta]);ls=np.array([m[2] for m in meta])
            cells=np.array([m+'::'+b for m,b,_ in meta]);path=folder/(role+'.npz')
            assert not path.exists(),'Derived panels immutable once written'
            np.savez_compressed(path,x=x,genes=genes[cols],gene_ids=first['gene_ids'][cols],cell_id=cells,label=ls,group=mice,mouse=mice,barcode=bc)
            roles[role]=dict(path=str(path),sha256=sha(path),rows=len(x),labels=sorted(set(ls)))
            if role in ['train','query']:
                cp=count_folder/(role+'_counts.npz');sparse.save_npz(cp,counts)
                np.savez_compressed(count_folder/(role+'_identity.npz'),cell_id=cells,selected_columns=cols,genes=genes)
                count_receipt[role]=dict(panel_sha256=sha(path),counts_sha256=sha(cp))
        (count_folder/'manifest.json').write_text(json.dumps(dict(roles=count_receipt),indent=2))
        inventory.append(dict(dataset=dataset,fold=fold,study='Shen2026',roles=roles,targets=targets,train_mice=train,val_mice=[val],test_mice=[test],native_counts=str(count_folder)))
    (ROOT/'sources/Panel_Inventory.json').write_text(json.dumps(inventory,indent=2))
    result=dict(status='FROZEN_PANELS_READY',independent_mice=5,folds=5,targets=targets,eligible_targets=eligible,selected_cells=len(selection),
                selected_cells_sha256=sha(ROOT/'protocol/Shen2026_selected_cells.json'),protocol_sha256=sha(ROOT/'protocol/Shen2026_design.json'),
                observed_RNA_scope='QC and training-only features; no DE/effect analysis or model/test scores',model_training_started=False,
                elapsed_seconds=time.time()-started,completed_utc=datetime.now(timezone.utc).isoformat())
    (ROOT/'sources/shen_panel_receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
