"""Second Methods review: static provenance and existing-prediction comparisons only."""
from pathlib import Path
import argparse,gzip,hashlib,json,shutil,sys,urllib.request
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[2];PROJECT=REPO.parent
ROUND=OUT/'round2';ROUND.mkdir(exist_ok=True)
sys.path.insert(0,str(REPO))
from pipeline.analyze_cross_dataset_advantage import common_units,macro,SEEDS

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def matched_baselines():
    snapshot=json.loads(gzip.decompress((REPO/'data/score_snapshot.json.gz').read_bytes()))
    rows=[]
    for track,board,dataset,models in snapshot['groups']:
        for model,ss in models.items():
            if model not in ['CellOracle','RegVelo']:continue
            seeds={int(s):{u:tuple(v) for u,v in units.items()} for s,units in ss.items()}
            units=common_units(list(seeds.values()))
            for seed,z in seeds.items():
                error=macro(z,units,0)
                for field,level,name in [(1,'control_information_matched','no_change'),(2,'task_available_information','selected_strong_baseline')]:
                    baseline=macro(z,units,field)
                    rows.append(dict(track=track,board=board,dataset=dataset,model=model,seed=seed,
                                     comparison_level=level,reference=name,common_units=len(units),
                                     model_mse=error,baseline_mse=baseline,relative_mse=error/baseline,
                                     gain_pct=100*(1-error/baseline),absolute_mse_difference=error-baseline,
                                     scope='No-change shares query-control RNA; model additionally has regulatory prior and RegVelo splicing inputs; validation intervention RNA remains available for model selection'))
    df=pd.DataFrame(rows)
    df.to_csv(ROUND/'information_matched_core_seed.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    for key,r in df.groupby(['board','dataset','model','comparison_level','reference']):
        summaries.append(dict(zip(['board','dataset','model','comparison_level','reference'],key),
                              mean_gain_pct=r.gain_pct.mean(),minimum_gain_pct=r.gain_pct.min(),maximum_gain_pct=r.gain_pct.max(),
                              all_seed_improve=bool(r.gain_pct.gt(0).all()),all_seed_worse=bool(r.gain_pct.lt(0).all()),
                              model_mse_mean=r.model_mse.mean(),baseline_mse=r.baseline_mse.iloc[0]))
    summary=pd.DataFrame(summaries)
    summary.to_csv(ROUND/'information_matched_core_summary.csv',index=False,encoding='utf-8-sig')
    source=REPO/'external_validation/native_completion_20261204/results/score_vectors.json.gz'
    vectors=json.loads(gzip.decompress(source.read_bytes()))['records'];external=[]
    for r in vectors:
        if r['model']!='CellOracle':continue
        original_folder=source.parents[1]/'baselines'/r['dataset']
        folder=ROUND/'external_baseline_inputs'/r['dataset']
        if not folder.exists():
            folder.mkdir(parents=True)
            for name in ['selection.json','predictions.npz']:shutil.copy2(original_folder/name,folder/name)
        selection=json.loads((folder/'selection.json').read_text())
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:
            candidates=z['all_candidates'];assert list(z['genes'].astype(str))==r['genes']
            assert list(z['units'].astype(str))==r['units']
        truth=np.array(r['truth']);pred=np.array(r['prediction'])
        assert np.allclose(candidates[:,:,selection['selected_candidate']],r['baseline'],rtol=1e-12,atol=1e-12)
        for index,level in [(0,'control_information_matched'),(selection['selected_candidate'],'task_available_information')]:
            err=((pred-truth)**2).mean(2);be=((candidates[:,:,index]-truth)**2).mean(2)
            for i,unit in enumerate(r['units']):
                for j,target in enumerate(r['targets']):
                    external.append(dict(dataset=r['dataset'],fold=r['fold'],model=r['model'],seed=r['seed'],unit=unit,target=target,
                                         comparison_level=level,baseline_name=selection['names'][index],model_mse=err[i,j],baseline_mse=be[i,j],
                                         baseline_selection_sha256=sha(folder/'selection.json'),
                                         baseline_predictions_sha256=sha(folder/'predictions.npz'),
                                         classification='EXPLORATORY_SOURCE_QC_UNRESOLVED'))
    ext=pd.DataFrame(external);ext.to_csv(ROUND/'information_matched_external_units.csv',index=False,encoding='utf-8-sig')
    es=[]
    for (seed,level),r in ext.groupby(['seed','comparison_level']):
        a=r.model_mse.mean();b=r.baseline_mse.mean()
        es.append(dict(seed=seed,comparison_level=level,model='CellOracle',test_libraries=r.unit.nunique(),
                       model_mse=a,baseline_mse=b,gain_pct=100*(1-a/b),
                       classification='EXPLORATORY_SOURCE_QC_UNRESOLVED'))
    pd.DataFrame(es).to_csv(ROUND/'information_matched_external_seed.csv',index=False,encoding='utf-8-sig')
    manifest=dict(source_vectors=source.relative_to(REPO).as_posix(),source_vectors_sha256=sha(source),
                  core_snapshot_sha256=sha(REPO/'data/score_snapshot.json.gz'),
                  saved_candidate_inputs=[dict(path=p.relative_to(OUT).as_posix(),sha256=sha(p)) for p in sorted((ROUND/'external_baseline_inputs').rglob('*')) if p.is_file()],
                  new_fit_or_inference=False)
    (ROUND/'matched_information_provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(summary[['board','dataset','model','comparison_level','mean_gain_pct','all_seed_improve']].to_string(index=False))
    print(pd.DataFrame(es).to_string(index=False))

def d045_provenance():
    directory=PROJECT/'12_Global_Benchmark_Preparation_v1'
    original=directory/'selected_data/D045/replogle.h5ad'
    receipt_path=directory/'selected_data/D045/replogle.h5ad.audit.json'
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    catalogue_path=directory/'GPerturb_catalog.json';catalogue=json.loads(catalogue_path.read_text(encoding='utf-8'))
    entry=next(r for r in catalogue['files'] if r['id']==48168541)
    sh=hashlib.sha256();md=hashlib.md5()
    with original.open('rb') as stream:
        while block:=stream.read(8*1024*1024):sh.update(block);md.update(block)
    panel=next(r for r in json.loads((OUT.parent/'methods_sources/core_panel_inventory.json').read_text(encoding='utf-8')) if r['dataset']=='D045')
    assert sh.hexdigest()==receipt['sha256']==panel['manifest']['source_sha256']
    assert md.hexdigest()==receipt['md5']==entry['computed_md5']
    assert original.stat().st_size==entry['size']==receipt['actual_bytes']
    import h5py
    with h5py.File(original,'r') as data:
        shape=list(data['X'].attrs['shape']) if isinstance(data['X'],h5py.Group) else list(data['X'].shape)
        shape=[int(n) for n in shape]
        obs_columns=list(data['obs'].keys())
    assert shape==panel['manifest']['source_shape']
    shutil.copy2(receipt_path,ROUND/'D045_original_download_receipt.json')
    metadata=dict(status='LOCAL_BYTES_AND_AUTHOR_RELEASE_FILE_MATCHED',
                  author_release_doi=catalogue['doi'],author_release_url=catalogue['figshare_url'],
                  figshare_article_id=26491588,figshare_version=3,file=entry,
                  sha256=sh.hexdigest(),md5=md.hexdigest(),bytes=original.stat().st_size,
                  panel_shape=panel['manifest']['source_shape'],direct_hdf5_matrix_shape=shape,obs_columns=obs_columns,
                  original_catalogue_sha256=sha(catalogue_path),download_receipt_sha256=sha(receipt_path),
                  excluded_registry_lead='GSE146194 is not used as the verified accession of this processed file',
                  scope='Processed source file is verified; exact upstream experimental accession/cell-line crosswalk remains unresolved')
    # Optional current official metadata verification; no expression matrix download.
    url='https://api.figshare.com/v2/articles/26491588/versions/3'
    try:
        with urllib.request.urlopen(url,timeout=20) as response:body=response.read(500000)
        remote=json.loads(body);file=next(r for r in remote['files'] if r['id']==48168541)
        assert file['computed_md5']==md.hexdigest() and file['size']==original.stat().st_size
        metadata['official_metadata_check']=dict(url=url,response_sha256=hashlib.sha256(body).hexdigest(),
                                                status='VERSION3_FILE_ID_SIZE_MD5_MATCH',file=file,doi=remote['doi'])
    except (OSError,ValueError,KeyError,StopIteration) as exc:
        metadata['official_metadata_check']=dict(url=url,status='UNAVAILABLE',error=str(exc))
    (ROUND/'D045_processed_source_provenance.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('D045_PROCESSED_SOURCE',metadata['status'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--skip-source-verification',action='store_true');args=parser.parse_args()
    matched_baselines()
    if not args.skip_source_verification:d045_provenance()
