"""Independent validation-only baseline recheck on original server panels.

Writes audit artifacts only; never imports a model or changes original baselines.
All validation choices are locked before this process opens any test RNA role.
"""
from pathlib import Path
import csv,hashlib,json,os,sys,time
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
F=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
OUT=F/'results/methods_baseline_recheck_20261204'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def write(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
def csvfile(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def units(data,track,d):
    for label in sorted(set(data['label'])):
        if track!='C' and label=='control':continue
        if d=='D065':
            for donor in sorted(set(data['group'][data['label']==label].astype(str))):
                yield label,donor,(data['label']==label)&(data['group'].astype(str)==donor)
        else:yield label,'',data['label']==label

def predict(candidate,label,donor,validation,d,track,tr,val,q):
    if track!='C':
        base=val['x'][val['label']=='control'] if validation else q['x']
        ctrl=tr['x'][tr['label']=='control'];base=base if len(base) else ctrl
    elif d=='D065':base=q['x'][q['group'].astype(str)==donor]
    else:
        ts=np.unique(tr['label'])
        base=np.vstack([tr['x'][tr['label']==ts[0]],tr['x'][tr['label']==ts[-1]]]) if d=='D027' else tr['x'][tr['label']==ts[-1]]
    assert len(base)
    if candidate==0:return base.copy()
    if track=='C':
        times=np.unique(tr['label']).astype(float);means=np.array([tr['x'][tr['label']==t].astype(np.float64).mean(0) for t in times]);at=float(label)
        if times[0]<=at<=times[-1]:
            hi=min(np.searchsorted(times,at,side='right'),len(times)-1);lo=max(0,hi-1)
            fraction=(at-times[lo])/(times[hi]-times[lo]);target=means[lo]+fraction*(means[hi]-means[lo])
        else:
            design=np.c_[np.ones(len(times)),times-times.mean()];coef=np.linalg.lstsq(design,means,rcond=None)[0]
            target=np.array([1,at-times.mean()])@coef
        return np.maximum(0,base+(target-base.astype(np.float64).mean(0))*(1 if candidate==1 else .5)).astype(np.float32)
    mask=tr['label'].astype(str)==str(label)
    if mask.any():
        target=tr['x'][mask].astype(np.float64).mean(0)
        return target.astype(np.float32)[None] if candidate==1 else np.maximum(0,base+target-ctrl.astype(np.float64).mean(0)).astype(np.float32)
    atoms=str(label).lower().split('+');known=np.char.lower(tr['label'].astype(str))
    assert len(atoms)>1 and all(np.any(known==atom) for atom in atoms)
    anchor=base.astype(np.float64).mean(0) if d=='D036' else ctrl.astype(np.float64).mean(0)
    delta=sum(tr['x'][known==a].astype(np.float64).mean(0)-anchor for a in atoms)
    return np.maximum(0,base+delta*(1 if candidate==1 else .5)).astype(np.float32)

def main():
    OUT.mkdir(parents=True,exist_ok=True);started=time.time()
    inventory=F/'sources/Panel_Inventory.json';panels=json.loads(inventory.read_text())
    choices_file=F/'baselines/Baseline15_Selections.json';original=json.loads(choices_file.read_text())
    choices={r['dataset']:r for r in original};locked={};validation=[];hashes=[]
    # Stage 1: only training, validation and permitted query-control covariates.
    for panel in panels:
        d=panel['dataset'];track=choices[d]['track'];data={}
        for role in ['train','val','query']:
            p=Path(panel['roles'][role]['path']);actual=sha(p);assert actual==panel['roles'][role]['sha256']
            hashes.append(dict(dataset=d,role=role,sha256=actual,matches_inventory=True));data[role]=load(p)
        tr,val,q=[data[r] for r in ['train','val','query']];metrics=[]
        for candidate in range(3):
            errors=[]
            for label,donor,mask in units(val,track,d):
                array=predict(candidate,label,donor,True,d,track,tr,val,q)
                errors.append(float(np.mean((array.astype(np.float64).mean(0)-val['x'][mask].astype(np.float64).mean(0))**2)))
            metrics.append(float(np.mean(errors)) if errors else None)
        chosen=int(np.argmin(metrics)) if all(m is not None for m in metrics) else 0
        old=choices[d];scorematch=all((a is None and b is None) or (a is not None and b is not None and np.isclose(a,b,rtol=1e-10,atol=1e-12)) for a,b in zip(metrics,old['validation_mean_mse']))
        result=dict(dataset=d,track=track,validation_cells=len(val['x']),validation_mse=metrics,selected_candidate=chosen,
                    original_selected_candidate=old['selected_candidate'],selection_matches=chosen==old['selected_candidate'],
                    validation_mse_matches_original=bool(scorematch),training_sha256=sha(Path(panel['roles']['train']['path'])),
                    validation_sha256=sha(Path(panel['roles']['val']['path'])),test_expression_loaded_during_selection=False,
                    selection_basis='validation_only' if metrics[0] is not None else 'default_candidate0_no_independent_validation',
                    original_individual_choice_sha256=sha(F/'baselines'/d/'selection.json'))
        assert result['selection_matches'] and scorematch
        assert result['training_sha256']==old['training_sha256'] and result['validation_sha256']==old['validation_sha256']
        locked[d]=result;validation.append(result)
        write(d+'_independent_validation_choice.json',result)
        print('VALIDATION_LOCKED',d,'candidate',chosen,'matches',True,flush=True)
    lockfile=OUT/'all15_validation_choices_before_test.json';write(lockfile.name,validation);lockhash=sha(lockfile)
    # Stage 2: only now open test RNA and compare every saved prediction/candidate.
    endpoints_file=F/'baselines/Baseline15_Endpoint_Results.csv'
    with endpoints_file.open(encoding='utf-8-sig',newline='') as stream:endpoints={(r['dataset'],r['unit']):r for r in csv.DictReader(stream)}
    comparisons=[];dataset_results=[]
    for panel in panels:
        d=panel['dataset'];track=choices[d]['track'];chosen=locked[d]['selected_candidate']
        roles={role:load(Path(panel['roles'][role]['path'])) for role in ['train','val','query','test']}
        tr,val,q,test=[roles[r] for r in ['train','val','query','test']]
        test_path=Path(panel['roles']['test']['path']);assert sha(test_path)==panel['roles']['test']['sha256']
        hashes.append(dict(dataset=d,role='test',sha256=sha(test_path),matches_inventory=True))
        folder=F/'baselines'/d;indices=json.loads((folder/'prediction_index.json').read_text());index={r['unit']:r['array_index'] for r in indices}
        with np.load(folder/'predictions.npz',allow_pickle=False) as saved:
            assert np.array_equal(saved['genes'],tr['genes'])
            for label,donor,mask in units(test,track,d):
                unit=(f'{float(label):g}' if track=='C' else str(label))+(':'+donor if donor else '')
                i=index[unit];truth=test['x'][mask].astype(np.float64).mean(0);expected=endpoints[d,unit]
                arrays=[predict(c,label,donor,False,d,track,tr,val,q) for c in range(3)]
                errors=[float(np.mean((a.astype(np.float64).mean(0)-truth)**2)) for a in arrays]
                array_matches=[bool(np.array_equal(a,saved['candidate'+str(c)+'_'+str(i)])) for c,a in enumerate(arrays)]
                max_array_diff=max(float(np.max(np.abs(a-saved['candidate'+str(c)+'_'+str(i)]))) for c,a in enumerate(arrays))
                err=np.array(errors)-np.array([float(expected['candidate'+str(c)+'_mse']) for c in range(3)])
                comparisons.append(dict(dataset=d,unit=unit,selected_candidate=chosen,recorded_selected_candidate=int(expected['selected_candidate']),
                                         all_candidate_predictions_exact=all(array_matches),max_candidate_mse_difference=float(np.abs(err).max()),
                                         max_candidate_array_difference=max_array_diff,
                                         original_prediction_exact=bool(np.array_equal(arrays[0],saved['original_'+str(i)])),
                                         selected_prediction_exact=bool(np.array_equal(arrays[chosen],saved['optimized_'+str(i)])),
                                         selected_mse_recomputed=errors[chosen],selected_mse_saved=float(expected['optimized_baseline_mse']),
                                         original_mse_recomputed=errors[0],original_mse_saved=float(expected['original_baseline_mse']),
                                         selection_sha_matches_endpoint=locked[d]['original_individual_choice_sha256']==expected['selection_sha256'],
                                         test_sha_matches_endpoint=sha(test_path)==expected['test_sha256']))
        sub=[r for r in comparisons if r['dataset']==d]
        outcome=dict(dataset=d,units=len(sub),selected_candidate=chosen,
                     validation_selection_matches=locked[d]['selection_matches'],validation_mse_matches=locked[d]['validation_mse_matches_original'],
                     all_prediction_arrays_exact=all(r['all_candidate_predictions_exact'] and r['original_prediction_exact'] and r['selected_prediction_exact'] for r in sub),
                     all_selected_arrays_exact=all(r['selected_prediction_exact'] for r in sub),
                     all_original_arrays_exact=all(r['original_prediction_exact'] for r in sub),
                     max_candidate_array_difference=max(r['max_candidate_array_difference'] for r in sub),
                     all_endpoint_hashes_match=all(r['selection_sha_matches_endpoint'] and r['test_sha_matches_endpoint'] for r in sub),
                     max_mse_difference=max(r['max_candidate_mse_difference'] for r in sub))
        dataset_results.append(outcome);print('TEST_CHECKED',d,json.dumps(outcome),flush=True)
    assert sha(lockfile)==lockhash
    csvfile('all_candidate_test_comparisons.csv',comparisons);csvfile('all_role_hashes.csv',hashes)
    write('dataset_results.json',dataset_results)
    summary=dict(status='ALL15_INDEPENDENT_VALIDATION_SELECTION_AND_PREDICTION_RECHECK_PASS',datasets=len(panels),
                 validation_selected_datasets=sum(r['validation_cells']>0 for r in validation),default_datasets=sum(r['validation_cells']==0 for r in validation),
                 test_units=len(comparisons),all60_role_hashes_match=all(r['matches_inventory'] for r in hashes),
                 all15_choices_match=all(r['selection_matches'] and r['validation_mse_matches_original'] for r in validation),
                 all_candidate_prediction_arrays_exact=all(r['all_prediction_arrays_exact'] for r in dataset_results),
                 all_selected_prediction_arrays_exact=all(r['all_selected_arrays_exact'] for r in dataset_results),
                 all_original_prediction_arrays_exact=all(r['all_original_arrays_exact'] for r in dataset_results),
                 all_endpoint_hashes_match=all(r['all_endpoint_hashes_match'] for r in dataset_results),
                 maximum_candidate_mse_difference=max(r['max_mse_difference'] for r in dataset_results),
                 validation_lock_sha256=lockhash,original_selection_summary_sha256=sha(choices_file),
                 endpoint_table_sha256=sha(endpoints_file),inventory_sha256=sha(inventory),
                 original_baseline_code_sha256=sha(F/'code/optimized_baselines.py'),audit_code_sha256=sha(Path(__file__)),
                 python=sys.version.split()[0],numpy=np.__version__,seconds=time.time()-started,
                 original_files_modified=False,new_model_fit_or_inference=False,
                 historical_test_access_scope='Existing source order/choice hashes and this independent pre-test lock; not a complete historical OS access trace')
    assert summary['all_selected_prediction_arrays_exact'] and summary['all_original_prediction_arrays_exact'] and summary['all_endpoint_hashes_match']
    assert summary['maximum_candidate_mse_difference']<1e-10
    write('summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
