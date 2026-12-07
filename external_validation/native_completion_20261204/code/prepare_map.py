"""Real human drug/culture RNA from immutable-pinned official GEO H5AD ranges."""
import hashlib
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from common import ROOT,REPO,CHECK,REMOTE,sha,write

sys.path.insert(0,str(CHECK/'code'))
from geo_h5_ranges import GEOHTTPFile

def array(node,indices=None):
    if isinstance(node,h5py.Dataset):
        reader=node.asstr() if h5py.check_string_dtype(node.dtype) else node
        return reader[:] if indices is None else reader[indices]
    categories=array(node['categories']);codes=node['codes'][:] if indices is None else node['codes'][indices]
    assert (codes>=0).all();return categories[codes]

def main():
    design=json.loads((ROOT/'protocol/design.json').read_text(encoding='utf-8'))['MAP']
    prepared=ROOT/'panels/MAP_source_selected.npz';prepared.parent.mkdir(parents=True,exist_ok=True)
    if not prepared.exists():
        wells=pd.read_csv(CHECK/'sources/GSE306429/pseudobulk_obs.csv')
        plates=sorted(wells.loc[wells.cell_id.isin(design['cell_lines_in_hash_order'])&wells.plate.str.startswith('ILD1-'),'plate'].unique())
        assert len(plates)==8
        url='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE306nnn/GSE306429/suppl/GSE306429_combined_demuxed.h5ad'
        handle=GEOHTTPFile(url,CHECK/'sources/GSE306429/h5_ranges',bound=2*1024**3)
        with h5py.File(handle,'r',rdcc_nbytes=64*1024**2) as file:
            genes=np.array(array(file['var/_index']),dtype=str)
            plate=array(file['obs/plate']);compound=array(file['obs/compound_name']);cellline=array(file['obs/cell_id'])
            chosen=[];counts=[]
            for unit in plates:
                for condition in ['DMSO']+design['compounds']:
                    candidates=np.flatnonzero((plate==unit)&(compound==condition));n=design['cells_per_plate_condition'];assert len(candidates)>=n,(unit,condition,len(candidates))
                    ids=sorted(candidates,key=lambda i:hashlib.sha256(('GSE306429|'+unit+'|'+condition+'|'+str(i)).encode()).hexdigest())[:n]
                    chosen.extend(ids)
            chosen=np.array(sorted(chosen),dtype=np.int64)
            doses=array(file['obs/dose_uM'],chosen);times=array(file['obs/timepoint_hr'],chosen)
            for condition,dose in design['dose_uM'].items():assert np.allclose(doses[compound[chosen]==condition],dose)
            assert np.allclose(times,24)
            index=str(file['obs'].attrs['_index']);barcodes=np.asarray(array(file['obs'][index],chosen),dtype=str)
            ids=np.array([str(plate[i])+'|'+str(bc) for i,bc in zip(chosen,barcodes)]);assert len(set(ids))==len(ids)
            source=file['layers/counts'];assert str(source.attrs['encoding-type'])=='csr_matrix'
            indptr=source['indptr'][:];matrix=np.zeros((len(chosen),len(genes)),np.int32)
            for j,row in enumerate(chosen):
                start,end=int(indptr[row]),int(indptr[row+1]);values=source['data'][start:end];columns=source['indices'][start:end]
                assert (values>=0).all() and np.isfinite(values).all() and np.all(values==np.rint(values))
                matrix[j,columns]=values.astype(np.int32)
                if j%32==0:print(json.dumps(dict(stage='REAL_UMI_ROW_EXTRACTION',cells_done=j,total_cells=len(chosen),downloaded_bytes=handle.transferred)),flush=True)
            totals=matrix.sum(1,dtype=np.int64);assert (totals>0).all()
            normalized=np.log1p(10000*matrix/totals[:,None]).astype(np.float32)
            label=np.array(['control' if c=='DMSO' else str(c) for c in compound[chosen]])
            np.savez_compressed(prepared,x=normalized,genes=genes,cell_id=ids,unit=np.array(plate[chosen],dtype=str),label=label,context=np.array(cellline[chosen],dtype=str),source_row=chosen,source_full_UMI_sum=totals)
            sparse.save_npz(ROOT/'panels/MAP_source_real_counts.npz',sparse.csr_matrix(matrix))
            write(ROOT/'sources/MAP_source_preparation.json',dict(source_url=url,last_modified=handle.modified,source_bytes=handle.size,selected_cells=len(chosen),source_genes=len(genes),
                count_source='Authentic layers/counts CSR entries in source H5AD; no pseudobulk-as-cell substitution',downloaded_bytes_this_process=handle.transferred,
                plates=plates,selected_source_rows=chosen.tolist(),source_cell_ids=ids.tolist(),counts_sha256=sha(ROOT/'panels/MAP_source_real_counts.npz'),normalized_sha256=sha(prepared),model_training_started=False))
    assert sha(prepared)==json.loads((ROOT/'sources/MAP_source_preparation.json').read_text(encoding='utf-8'))['normalized_sha256']
    with np.load(prepared,allow_pickle=False) as source:data=dict(source)
    vocab=set(json.loads((CHECK/'sources/native_assets/MAP_official_gene_vocabulary.json').read_text(encoding='utf-8'))['gene_symbols'])
    inventory=[]
    for i,context in enumerate(design['test_cell_lines']):
        name='EVMAP_Cellarity_'+context;folder=ROOT/'panels'/name;folder.mkdir(exist_ok=True)
        val_context=design['validation_cell_line'][context];train=~np.isin(data['context'],[context,val_context]);val=data['context']==val_context;test=data['context']==context
        variance=data['x'][train].var(0,dtype=np.float64)
        order=sorted([i for i,g in enumerate(data['genes']) if str(g) in vocab],key=lambda i:(-variance[i],str(data['genes'][i])))
        columns=np.array(order[:256]);assert len(columns)==256 and set(data['genes'][columns])<=vocab
        remote_folder=REMOTE+'/panels/'+name;roles={}
        for role,mask in [('train',train),('val',val),('query',test&(data['label']=='control')),('test',test&(data['label']!='control'))]:
            fields={k:data[k][mask] for k in ['cell_id','unit','label','context','source_row','source_full_UMI_sum']}
            np.savez_compressed(folder/(role+'.npz'),x=data['x'][mask][:,columns],genes=data['genes'][columns],**fields)
            np.savez_compressed(folder/(role+'_full.npz'),x=data['x'][mask],genes=data['genes'],**fields)
            roles[role]=dict(path=remote_folder+'/'+role+'.npz',sha256=sha(folder/(role+'.npz')),labels=sorted(set(map(str,data['label'][mask]))))
        manifest=dict(test_target=design['compounds'],source='GSE306429',test_cell_line=context,validation_cell_line=val_context)
        write(folder/'manifest.json',manifest)
        inventory.append(dict(dataset=name,model='MAP',source_study='GSE306429',fold=context,roles=roles,manifest=manifest,targets=design['compounds'],
            train_units=sorted(set(map(str,data['unit'][train]))),val_units=sorted(set(map(str,data['unit'][val]))),test_units=sorted(set(map(str,data['unit'][test]))),
            paired_training_units=True,gene_selection_used_test_RNA=False))
    write(ROOT/'sources/MAP_Panel_Inventory.json',inventory)
    print(json.dumps(dict(status='MAP_REAL_RNA_AND_EXACT_INPUTS_READY',folds=len(inventory),cells=len(data['cell_id']),total_test_plates=8,genes=256,drugs=design['compounds'])),flush=True)

if __name__=='__main__':main()
