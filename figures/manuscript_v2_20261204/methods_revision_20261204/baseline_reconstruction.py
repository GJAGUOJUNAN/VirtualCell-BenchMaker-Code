"""Reconstruct available original roles; lock validation choice before test RNA access.

No models are imported or fitted. Raw source matrices and frozen role files are read-only.
The optional test check runs only after the validation choice receipt has been written.
"""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

OUT=Path(__file__).resolve().parent;REPO=OUT.parents[2];PROJECT=REPO.parent
ROUND=OUT/'round3';ROUND.mkdir(exist_ok=True)
CACHE=REPO/'tmp/baseline_reconstruction';CACHE.mkdir(parents=True,exist_ok=True)
PANELS={p['dataset']:p for p in json.loads((OUT.parent/'methods_sources/core_panel_inventory.json').read_text(encoding='utf-8'))}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strings(v):return np.asarray(v).astype(str)
def column(group,key):
    item=group[key]
    if isinstance(item,h5py.Group):
        categories=column(item,'categories');return categories[item['codes'][()]]
    return item.asstr()[()] if item.dtype.kind in ['O','S'] else item[()]

def read_rows(file,ids):
    node=file['layers/counts'] if 'counts' in file['layers'] else file['X']
    if isinstance(node,h5py.Dataset):
        parts=[node[ids[i:i+512],:] for i in range(0,len(ids),512)]
        return np.concatenate(parts) if parts else np.empty((0,node.shape[1]),dtype=node.dtype)
    assert node.attrs['encoding-type']=='csr_matrix'
    ptr=node['indptr'][()];values=[];indices=[];newptr=[0]
    for i in ids:
        lo,hi=int(ptr[i]),int(ptr[i+1]);values.append(node['data'][lo:hi]);indices.append(node['indices'][lo:hi]);newptr.append(newptr[-1]+hi-lo)
    data=np.concatenate(values) if values else np.empty(0,dtype=node['data'].dtype)
    ix=np.concatenate(indices) if indices else np.empty(0,dtype=node['indices'].dtype)
    return sparse.csr_matrix((data,ix,np.array(newptr,dtype=node['indptr'].dtype)),shape=(len(ids),int(node.attrs['shape'][1])))

def normalize(counts):
    depth=np.asarray(counts.sum(axis=1)).ravel();assert (depth>0).all()
    if sparse.issparse(counts):
        z=counts.multiply((10000/depth)[:,None]).tocsr();z.data=np.log1p(z.data);return z.toarray().astype(np.float32)
    return np.log1p(np.asarray(counts)*10000/depth[:,None]).astype(np.float32)

def rna_rows(source,ids):
    if source.suffix=='.csv':
        keep=set(map(int,ids));frame=pd.read_csv(source,dtype=np.float32,skiprows=lambda n:n>0 and n-1 not in keep)
        return frame.to_numpy()
    with h5py.File(source,'r') as file:return read_rows(file,ids)

def luhmes_metadata():
    base=PROJECT/'08_66套数据下载与24模型独立部署/data/official_processed/D029'
    infofile=base/'LUHMES_cell_information.csv';info=pd.read_csv(infofile,index_col=0)
    lookup=pd.read_csv(base/'LUHMES_filtered_gene_lookup.csv',index_col=0)
    conditions=pd.read_csv(base/'LUHMES_perturbation_mat.csv')
    labels=conditions.columns.to_numpy(dtype=str)[conditions.to_numpy().argmax(axis=1)];labels[labels=='Nontargeting']='control'
    groups=info.batch.to_numpy(dtype=str);units=sorted(set(groups));roles=np.full(len(info),'excluded',dtype='U8')
    roles[groups==units[0]]='train';roles[groups==units[1]]='val';roles[groups==units[2]]='test'
    roles[(groups==units[2])&(labels=='control')]='query';roles[(groups==units[1])&(labels=='control')]='excluded'
    known=set(labels[roles=='train']);roles[~np.isin(labels,list(known))]='excluded'
    rng=np.random.default_rng(20261105);chosen=[]
    for role in ['train','val','test','query']:
        for label in np.unique(labels[roles==role]):
            candidates=np.flatnonzero((roles==role)&(labels==label));chosen.extend(rng.choice(candidates,min(len(candidates),128),replace=False).tolist())
    chosen=np.array(sorted(chosen));ids={role:chosen[roles[chosen]==role] for role in ['train','val','query','test']}
    source=PROJECT/'12_Global_Benchmark_Preparation_v1/selected_data/D029/LUHMES_counts_filtered_raw.csv'
    assert pd.read_csv(source,nrows=0).columns.tolist()==lookup.filtered_genes.astype(str).tolist()
    symbols=lookup.feature_name_lookup_filtered.astype(str).to_numpy(dtype=str)
    unique=(~lookup.feature_name_lookup_filtered.duplicated(keep=False)&lookup.feature_name_lookup_filtered.notna()).to_numpy()
    extra=dict(unambiguous=unique,mandatory=np.flatnonzero(unique&np.isin(symbols,sorted(known-{'control'}))),
               gene_ids=lookup.filtered_genes.astype(str).to_numpy(dtype=str),
               metadata_sha256={name:sha(base/name) for name in ['LUHMES_cell_information.csv','LUHMES_filtered_gene_lookup.csv','LUHMES_perturbation_mat.csv']})
    return source,info.index.to_numpy(dtype=str),groups,labels,symbols,ids,infofile,extra

def metadata(d):
    if d=='D029':return luhmes_metadata()
    specs={'D012':('crossPatient.h5ad','patient','perturbation','PW040'),
           'D015':('crossSpecies.h5ad','species','perturbation','mouse3'),
           'D045':('replogle.h5ad','gem_group','gene',None)}
    name,unit,label,testunit=specs[d]
    source=PROJECT/'12_Global_Benchmark_Preparation_v1/selected_data'/d/name
    with h5py.File(source,'r') as f:
        cells=strings(column(f['obs'],f['obs'].attrs['_index']))
        groups=strings(column(f['obs'],unit));labels=strings(column(f['obs'],label))
        genes=strings(column(f['var'],f['var'].attrs['_index']))
    if d=='D045':labels[np.isin(np.char.lower(labels),['non-targeting','nontargeting','control'])]='control'
    rolesfile=PROJECT/'14_Priority96_Real_Runs_v1/frozen_splits'/(d+'_cell_roles.csv.gz')
    roles=pd.read_csv(rolesfile,index_col='cell_id').loc[cells].role.to_numpy(dtype='U8')
    rng=np.random.default_rng(20261105)
    if testunit:roles[(roles=='query')&(groups!=testunit)]='excluded'
    else:
        controls=np.flatnonzero((roles=='train')&(labels=='control'))
        roles[rng.choice(controls,min(128,len(controls)//3),replace=False)]='query'
        roles[np.isin(roles,['val','test'])&(labels=='control')]='excluded'
    selected=[]
    for role in ['train','val','test','query']:
        eligible=np.flatnonzero(roles==role)
        strata=labels if d=='D045' else np.char.add(np.char.add(groups,'|'),labels)
        for group in np.unique(strata[eligible]):
            ix=eligible[strata[eligible]==group];selected.extend(rng.choice(ix,min(128 if d=='D045' else 512,len(ix)),replace=False).tolist())
    selected=np.array(sorted(selected));ids={role:selected[roles[selected]==role] for role in ['train','val','query','test']}
    return source,cells,groups,labels,genes,ids,rolesfile,{}

def candidates(tr,val,q,label,c,validation=False):
    source=val['x'][val['label']=='control'] if validation else q['x']
    ctrl=tr['x'][tr['label']=='control'];source=source if len(source) else ctrl
    if c==0:return source.copy()
    target=tr['x'][tr['label']==label].astype(np.float64).mean(0)
    if c==1:return target.astype(np.float32)[None]
    return np.maximum(0,source+target-ctrl.astype(np.float64).mean(0)).astype(np.float32)

def run(d,check_test):
    source,cells,groups,labels,genes,ids,rolesfile,extra=metadata(d)
    print(d,'metadata reconstructed; test RNA unopened',flush=True)
    folder=CACHE/d;folder.mkdir(exist_ok=True)
    arrays={}
    if True:
        # Exactly the training RNA rows are used for feature variance.
        xx=normalize(rna_rows(source,ids['train']))
        if d=='D029':
            mandatory=extra['mandatory'];rank=np.argsort(xx.var(axis=0))[::-1]
            other=[i for i in rank if extra['unambiguous'][i] and i not in set(mandatory)]
            top=np.array(sorted(list(mandatory)+other[:256-len(mandatory)]))
        else:top=np.sort(np.argsort(xx.var(axis=0))[-256:])
        chosen_genes=np.asarray(genes[top].tolist(),dtype=str)
        for role in ['train','val','query']:
            values=xx[:,top] if role=='train' else normalize(rna_rows(source,ids[role]))[:,top]
            arrays[role]=dict(x=values,label=labels[ids[role]],group=groups[ids[role]],
                              cell_id=np.asarray(cells[ids[role]].tolist(),dtype=str),genes=chosen_genes)
            if d=='D029':arrays[role]['gene_ids']=extra['gene_ids'][top]
            np.savez_compressed(folder/(role+'.npz'),**arrays[role])
    exact={r:sha(folder/(r+'.npz'))==PANELS[d]['roles'][r]['sha256'] for r in arrays}
    receipt=dict(dataset=d,phase='VALIDATION_CHOICE_LOCKED_BEFORE_TEST_RNA_READ',source_path=str(source),
                 source_size=source.stat().st_size,roles_metadata_sha256=sha(rolesfile),
                 exact_role_byte_hash_match=exact,expected_role_sha256={r:PANELS[d]['roles'][r]['sha256'] for r in arrays},
                 reconstructed_role_sha256={r:sha(folder/(r+'.npz')) for r in arrays},test_rna_loaded=False,
                 role_cells={r:len(a['x']) for r,a in arrays.items()},source_preparation='Original prepare_new_panels.py algorithm, fixed20261105 roles/caps/training variance',
                 no_test_based_selection=True)
    tr,val,q=[arrays[r] for r in ['train','val','query']];scores=[]
    for c in range(3):
        errors=[]
        for label in sorted(set(val['label'])):
            if label=='control':continue
            pred=candidates(tr,val,q,label,c,True);truth=val['x'][val['label']==label]
            errors.append(float(np.mean((pred.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
        scores.append(float(np.mean(errors)) if errors else None)
    receipt.update(validation_mse=scores,selected_candidate=int(np.argmin(scores)) if all(v is not None for v in scores) else 0,
                   baseline_names=['original_no_change','known_condition_training_mean','query_anchored_response_transfer'])
    manifest=PANELS[d]['manifest']
    original_source=source.with_name(source.name+'.gz') if d in ['D012','D015'] else source
    assert sha(original_source)==manifest.get('source_sha256',manifest.get('source_counts_sha256'))
    if d!='D029':assert sha(rolesfile)==manifest['inherited_cell_roles_sha256']
    else:receipt['metadata_sha256']=extra['metadata_sha256']
    reference=REPO/'validation/biological/profiles'/(d+'_best_reference.npz')
    with np.load(reference,allow_pickle=False) as fixed:
        # Only fixed genes and training/control summaries are accessed here, never truth.
        genes_match=np.array_equal(chosen_genes,fixed['genes'])
        reconstructed_scale=np.maximum(tr['x'][tr['label']=='control'].astype(np.float64).std(0,ddof=1),.1)
        scale_difference=float(np.abs(reconstructed_scale-fixed['scale']).max())
        query_difference=float(np.abs(q['x'].astype(np.float64).mean(0)-fixed['control']).max())
    receipt.update(source_sha256=sha(original_source),frozen_gene_axis_match=genes_match,
                   training_control_scale_max_difference=scale_difference,query_control_mean_max_difference=query_difference,
                   role_counts_match=all(len(arrays[r]['x'])==PANELS[d]['roles'][r]['rows'] for r in arrays))
    receipt['exact_reconstruction_accepted']=all(exact.values())
    receipt['training_summary_absolute_tolerance']=1e-6
    receipt['independent_reconstruction_checks_pass']=bool(genes_match and scale_difference<=1e-6 and query_difference<=1e-6 and receipt['role_counts_match'])
    receipt['archive_scope']='Original role-file byte hashes may differ; source/role metadata, genes and training/query summaries are independently checked. Byte identity is not asserted.'
    locked=ROUND/(d+'_validation_reconstruction.json')
    locked.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(d,'train/val/query byte hashes',exact,'validation',scores,'choice',receipt['selected_candidate'],flush=True)
    if not check_test or not receipt['independent_reconstruction_checks_pass']:
        print(d,'Test comparison skipped; training/source checks failed or not requested.',flush=True);return
    # The test stage is reached only after the receipt was saved; never changes the choice.
    testx=normalize(rna_rows(source,ids['test']))[:,top]
    test=dict(x=testx,label=labels[ids['test']],group=groups[ids['test']],cell_id=np.asarray(cells[ids['test']].tolist(),dtype=str),genes=chosen_genes)
    np.savez_compressed(folder/'test.npz',**test)
    test_byte_match=sha(folder/'test.npz')==PANELS[d]['roles']['test']['sha256']
    snapshot=json.loads(gzip.decompress((REPO/'data/score_snapshot.json.gz').read_bytes()))
    existing={}
    for _,_,dataset,models in snapshot['groups']:
        if dataset!=d:continue
        for seeds in models.values():
            for units in seeds.values():
                for u,v in units.items():
                    base=tuple(v[1:3]);assert u not in existing or np.allclose(existing[u],base,rtol=1e-12,atol=1e-12)
                    existing[u]=base
    comparisons=[]
    with np.load(reference,allow_pickle=False) as fixed:
        reference_units=list(map(str,fixed['units']));saved_truth=fixed['truth'];saved_baseline=fixed['baseline']
    source_conditions=sorted(set(test['label'])-{'control'})
    for label in sorted(set(test['label'])):
        if label=='control':continue
        truth=testx[test['label']==label].astype(np.float64).mean(0)
        values=[float(np.mean((candidates(tr,val,q,label,c).astype(np.float64).mean(0)-truth)**2)) for c in range(3)]
        selected=values[receipt['selected_candidate']]
        if label not in reference_units:continue
        idx=reference_units.index(label)
        selected_mean=candidates(tr,val,q,label,receipt['selected_candidate']).astype(np.float64).mean(0)
        strong=float(np.mean((saved_baseline[idx]-saved_truth[idx])**2))
        # The baseline arrays carry original condition identities, avoiding an
        # undocumented reverse mapping of compact u0001 snapshot identifiers.
        old=next(iter(existing.values()))[0] if len(existing)==1 else np.nan
        comparisons.append(dict(dataset=d,unit=label,original_recomputed=values[0],original_saved=old,
                                selected_recomputed=selected,strong_saved=strong,
                                original_match=bool(np.isclose(values[0],old,rtol=2e-5,atol=2e-6)) if np.isfinite(old) else None,
                                selected_match=bool(np.isclose(selected,strong,rtol=2e-5,atol=2e-6)),
                                truth_mean_max_difference=float(np.abs(truth-saved_truth[idx]).max()),
                                selected_prediction_mean_max_difference=float(np.abs(selected_mean-saved_baseline[idx]).max())))
    frame=pd.DataFrame(comparisons);frame.to_csv(ROUND/(d+'_independent_baseline_test_check.csv'),index=False,encoding='utf-8-sig')
    result=dict(dataset=d,selection_receipt_sha256=sha(locked),test_role_sha256=sha(folder/'test.npz'),
                units_compared=len(frame),expected_saved_units=len(existing),reference_profile_units=len(reference_units),
                original_mse_checked=len(existing)==1,all_original_match=bool(frame.original_match.all()) if len(existing)==1 else None,
                all_selected_match=bool(frame.selected_match.all()),
                max_absolute_selected_error_difference=float((frame.selected_recomputed-frame.strong_saved).abs().max()),
                selection_unchanged=True,independent_reconstruction=True,test_role_byte_hash_match=test_byte_match,
                original_runtime_test_isolation='Not retrospectively established; this independent reconstruction locks validation before test RNA')
    (ROUND/(d+'_test_check_receipt.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['D012','D015','D029','D045'],required=True);ap.add_argument('--check-test',action='store_true');args=ap.parse_args()
    run(args.dataset,args.check_test)
