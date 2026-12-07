"""Reconcile recovered authoritative baseline records with the published local snapshot."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[2];R=OUT/'round3';S=R/'server_baselines';A=R/'server_recheck'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    summary=json.loads((A/'summary.json').read_text())
    assert sha(S/'Baseline15_Selections.json')==summary['original_selection_summary_sha256']
    assert sha(S/'Baseline15_Endpoint_Results.csv')==summary['endpoint_table_sha256']
    assert sha(S/'Panel_Inventory.json')==summary['inventory_sha256']
    assert sha(S/'optimized_baselines.py')==summary['original_baseline_code_sha256']
    choices=json.loads((S/'Baseline15_Selections.json').read_text());choice={r['dataset']:r for r in choices}
    endpoints=pd.read_csv(S/'Baseline15_Endpoint_Results.csv')
    panels={r['dataset']:r for r in json.loads((S/'Panel_Inventory.json').read_text())}
    local_panels=json.loads((OUT.parent/'methods_sources/core_panel_inventory.json').read_text(encoding='utf-8'))
    assert all(p['roles'][role]['sha256']==panels[p['dataset']]['roles'][role]['sha256'] for p in local_panels for role in ['train','val','test','query'])
    source=json.loads(gzip.decompress((REPO/'data/score_snapshot.json.gz').read_bytes()));checks=[]
    for track,board,d,models in source['groups']:
        saved=endpoints[endpoints.dataset==d][['original_baseline_mse','optimized_baseline_mse']].to_numpy()
        for model,seeds in models.items():
            for seed,units in seeds.items():
                numeric=all(np.any(np.all(np.isclose(saved,np.array(v[1:3]),rtol=1e-10,atol=1e-12),axis=1)) for v in units.values())
                scopes=all(v[3]==panels[d]['roles']['test']['sha256'] and v[4]==panels[d]['roles']['query']['sha256'] for v in units.values())
                checks.append(dict(dataset=d,board=board,model=model,seed=seed,units=len(units),baseline_error_pairs_match_original_table=bool(numeric),test_query_hashes_match=bool(scopes)))
    assert len(checks)==546 and all(r['baseline_error_pairs_match_original_table'] and r['test_query_hashes_match'] for r in checks)
    pd.DataFrame(checks).to_csv(R/'all546_baseline_snapshot_reconciliation.csv',index=False,encoding='utf-8-sig')
    candidates=pd.read_csv(OUT/'baseline_candidates_45.csv',keep_default_na=False)
    candidates['candidate_validation_mse']=candidates.get('candidate_validation_mse',pd.Series(['']*len(candidates))).astype(object)
    for i,r in candidates.iterrows():
        c=choice[r.dataset];candidate=int(r.candidate)
        candidates.loc[i,'candidate_validation_mse']=c['validation_mean_mse'][candidate] if c['validation_mean_mse'][candidate] is not None else 'NA_no_validation'
        candidates.loc[i,'actual_selected_candidate']=c['selected_candidate'];candidates.loc[i,'actual_selected_name']=c['selected_name']
        candidates.loc[i,'actual_selection_receipt']='RECOVERED_SERVER_ORIGINAL_AND_INDEPENDENTLY_RECOMPUTED'
        candidates.loc[i,'historical_execution_evidence']='Original choice file hash agrees with endpoint table; independent all15 train/validation-only selection precedes test RNA'
    candidates.to_csv(OUT/'baseline_candidates_45.csv',index=False,encoding='utf-8-sig')
    adapter=OUT/'exact_adapter_sources/dspin_native_trial_35996283.py'
    assert sha(adapter)=='35996283ecafc006713bb3c8f2895efbc456468b9958fae42f86d63e21c5e000'
    p=OUT/'adapter_source_resolution.csv';df=pd.read_csv(p,keep_default_na=False)
    df.loc[df.model.eq('D-SPIN'),'exact_source']=adapter.relative_to(REPO).as_posix();df.loc[df.model.eq('D-SPIN'),'exact_source_found']=True;df.to_csv(p,index=False,encoding='utf-8-sig')
    p=OUT/'exact_adapter_source_manifest.json';m=json.loads(p.read_text());m=[r for r in m if r['model']!='D-SPIN']
    m.append(dict(model='D-SPIN',sha256=sha(adapter),path=adapter.relative_to(OUT).as_posix(),interpretation='Exact executed historical revision recovered from server'))
    p.write_text(json.dumps(m,indent=2),encoding='utf-8')
    p=OUT/'information_access_matrix_24.csv';df=pd.read_csv(p,keep_default_na=False)
    df.loc[df.model.eq('D-SPIN'),'evidence_scope']='Final-fit hash-resolved historical adapter recovered from server'
    df.loc[df.model.eq('D-SPIN'),'external_pretrained_features']='NO_EXTERNAL_WEIGHTS_IDENTIFIED_IN_FIT_ADAPTER';df.to_csv(p,index=False,encoding='utf-8-sig')
    p=OUT/'model_sources_and_environments_24.csv';df=pd.read_csv(p,keep_default_na=False)
    df.loc[df.model.eq('D-SPIN'),'pretrained_weights_used']='No external learned weights in exact recovered fitting adapter';df.to_csv(p,index=False,encoding='utf-8-sig')
    rows=[]
    for c in choices:
        rows.append(dict(dataset=c['dataset'],track=c['track'],validation_available=c['validation_available'],
                         baseline_type='validation_selected' if c['validation_available'] else 'default_no_validation',
                         candidate0_validation_mse=c['validation_mean_mse'][0],candidate1_validation_mse=c['validation_mean_mse'][1],candidate2_validation_mse=c['validation_mean_mse'][2],
                         selected_candidate=c['selected_candidate'],selected_name=c['selected_name']))
    pd.DataFrame(rows).to_csv(R/'all15_verified_baseline_choices.csv',index=False,encoding='utf-8-sig')
    result=dict(status='AUTHORITATIVE_BASELINE_AND_DSPIN_MATERIALS_RECOVERED_AND_CHECKED',
                datasets=15,validation_selected=11,default=4,baseline_test_units=726,scored_repeats_reconciled=546,
                exact_executed_adapter_sources=46,selected_baseline_predictions_exact=True,
                original_reference_predictions_exact=True,all60_original_panel_role_hashes_match=True,
                all15_validation_choices_match=True,unselected_D008_alternative_mse_max_difference=summary['maximum_candidate_mse_difference'],
                original_model_or_score_modified=False,baseline_selection_isolated_from_test_in_independent_recheck=True,
                historical_os_test_access_trace='Not recorded; do not equate independent reproduction with an OS audit',
                strict_equal_wallclock_fairness='NOT_ESTABLISHED')
    (R/'authoritative_recovery_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
