"""Real sample-specific Tcf4 RNA, harmonized without inventing raw counts."""
import csv
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path
import numpy as np
from common import ROOT,REPO,CHECK,REMOTE,sha,write


def main():
    design=json.loads((ROOT/'protocol/design.json').read_text(encoding='utf-8'))['CellOracle']
    source=CHECK/'sources/GSE147247/counts.tar'
    prepared=ROOT/'panels/CellOracle_source_selected.npz'
    prepared.parent.mkdir(parents=True,exist_ok=True)
    if not prepared.exists():
        specs=json.loads((CHECK/'sources/GSE147247/normalization_inspection.json').read_text(encoding='utf-8'))
        assert sha(source)==specs['archive_sha256'], 'Source must match the frozen normalization inspection'
        genes=sorted(set.intersection(*[set(json.loads(p.read_text(encoding='utf-8'))) for p in (CHECK/'sources/GSE147247').glob('*_genes.json')]))
        index={g:i for i,g in enumerate(genes)};arrays=[];ids=[];units=[];labels=[];blocks=[];provenance=[]
        by={r['file']:r for r in specs['samples']}
        with tarfile.open(source) as archive:
            for member in archive.getmembers():
                info=by[member.name]
                with gzip.open(archive.extractfile(member),'rt',encoding='utf-8') as stream:
                    cells=next(csv.reader([stream.readline()]))[1:]
                    chosen=sorted(sorted(range(len(cells)),key=lambda i:hashlib.sha256(('GSE147247|'+member.name+'|'+cells[i]).encode()).hexdigest())[:design['cells_per_sample']])
                    assert len(chosen)==design['cells_per_sample']
                    matrix=np.zeros((len(chosen),len(genes)),np.float32);totals=np.zeros(len(chosen),np.float64)
                    for line in stream:
                        gene,text=line.rstrip().split(',',1);gene=gene.strip('"');values=np.fromstring(text,sep=',')[chosen]
                        assert np.isfinite(values).all() and (values>=0).all()
                        totals+=values
                        if gene in index:matrix[:,index[gene]]=values
                if info['all_integer']:
                    matrix=np.log1p(10000*matrix/totals[:,None]).astype(np.float32)
                    mode='True integer UMI, full-source CP10K then log1p'
                else:
                    assert abs(info['expm1_column_sum_min']-10000)<1e-5 and abs(info['expm1_column_sum_max']-10000)<1e-5
                    mode='Source log expression preserved; verified expm1 full-column sum10000'
                group=member.name.split('_Seurat')[0];block=group.split('_')[-1]
                condition='control' if '_WT_' in member.name else 'Tcf4'
                arrays.append(matrix);ids.extend(cells[i] for i in chosen);units.extend([group]*len(chosen));labels.extend([condition]*len(chosen));blocks.extend([block]*len(chosen))
                provenance.append(dict(file=member.name,condition=condition,block=block,selected_source_columns=chosen,normalization=mode,cells=len(chosen)))
        assert len(ids)==len(set(ids))
        np.savez_compressed(prepared,x=np.vstack(arrays),genes=np.array(genes),cell_id=np.array(ids),unit=np.array(units),label=np.array(labels),block=np.array(blocks))
        write(ROOT/'sources/CellOracle_source_preparation.json',dict(archive_sha256=sha(source),prepared_sha256=sha(prepared),samples=provenance,source_gene_intersection=len(genes),RNA_UMI_reconstructed=False))
    assert sha(prepared)==json.loads((ROOT/'sources/CellOracle_source_preparation.json').read_text(encoding='utf-8'))['prepared_sha256']
    with np.load(prepared,allow_pickle=False) as f:data=dict(f)
    sys.path.insert(0,str(REPO/'external_validation/genetic_followup_20261203/runtime/analysis_deps'))
    import pyarrow.parquet as pq
    prior=pq.read_table(CHECK/'sources/native_assets/celloracle_mm10.parquet').to_pandas()
    inventory=[]
    for block in design['test_blocks']:
        name='EVCO_Tcf4_'+block;folder=ROOT/'panels'/name;folder.mkdir(exist_ok=True)
        train=~np.isin(data['block'],[block,design['validation_block'][block]])
        val=data['block']==design['validation_block'][block];test=data['block']==block
        wt=train&(data['label']=='control');variance=data['x'][wt].var(0,dtype=np.float64)
        order=sorted(range(len(variance)),key=lambda i:(-variance[i],str(data['genes'][i])))
        output=np.array(order[:design['output_genes']]);native=list(order[:design['native_input_genes']])
        tcf=int(np.flatnonzero(data['genes']=='Tcf4')[0])
        if tcf not in native:native[-1]=tcf
        native=np.array(native);native_genes=data['genes'][native]
        regulators=[g for g in native_genes if g in prior.columns and g not in ['gene_short_name','peak_id']]
        tf={str(g):[] for g in native_genes}
        for gene,rows in prior[prior.gene_short_name.isin(native_genes)].groupby('gene_short_name'):
            tf[str(gene)]=[str(r) for r in regulators if bool((rows[r]>0).any())]
        tf={g:r for g,r in tf.items() if r};assert any('Tcf4' in rs for rs in tf.values())
        write(folder/'TFdict.json',tf)
        roles={};remote_folder=REMOTE+'/panels/'+name
        for role,mask in [('train',train),('val',val),('query',test&(data['label']=='control')),('test',test&(data['label']!='control'))]:
            fields={k:data[k][mask] for k in ['cell_id','unit','label','block']}
            np.savez_compressed(folder/(role+'.npz'),x=data['x'][mask][:,output],genes=data['genes'][output],**fields)
            np.savez_compressed(folder/(role+'_full.npz'),x=data['x'][mask],genes=data['genes'],**fields)
            np.savez_compressed(folder/(role+'_native.npz'),x=data['x'][mask][:,native],genes=native_genes,**fields)
            roles[role]=dict(path=remote_folder+'/'+role+'.npz',sha256=sha(folder/(role+'.npz')),labels=sorted(set(map(str,data['label'][mask]))))
        vq=val&(data['label']=='control')
        np.savez_compressed(folder/'validation_query_native.npz',x=data['x'][vq][:,native],genes=native_genes,cell_id=data['cell_id'][vq],unit=data['unit'][vq])
        manifest=dict(target_gene='Tcf4',test_target=['Tcf4'],source='GSE147247',source_genotype=design['source_genotype'])
        write(folder/'manifest.json',manifest)
        inventory.append(dict(dataset=name,model='CellOracle',source_study='GSE147247',fold=block,roles=roles,manifest=manifest,targets=['Tcf4'],
            CellOracle_prior=remote_folder+'/TFdict.json',CellOracle_native_train=remote_folder+'/train_native.npz',CellOracle_native_query=remote_folder+'/query_native.npz',validation_query_native=remote_folder+'/validation_query_native.npz',
            train_units=sorted(set(map(str,data['unit'][train]))),val_units=sorted(set(map(str,data['unit'][val]))),test_units=sorted(set(map(str,data['unit'][test&(data['label']!='control')]))),
            train_reference_units=sorted(set(map(str,data['unit'][wt]))),paired_training_units=False,
            native_Tcf4_prior_targets=sum('Tcf4' in rs for rs in tf.values()),gene_selection_used_test_RNA=False))
    write(ROOT/'sources/CellOracle_Panel_Inventory.json',inventory)
    print(json.dumps(dict(status='CELLORACLE_REAL_RNA_AND_PRIOR_READY',folds=len(inventory),selected_cells=len(data['cell_id']),input_genes=1000,output_genes=256,prior_targets=[r['native_Tcf4_prior_targets'] for r in inventory])),flush=True)

if __name__=='__main__':main()
