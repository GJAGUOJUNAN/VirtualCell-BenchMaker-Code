"""Complete baseline definitions and update processed-source evidence for the review."""
from pathlib import Path
import hashlib,json
import pandas as pd
OUT=Path(__file__).resolve().parent;ROUND=OUT/'round2'

def main():
    baseline=pd.read_csv(OUT/'baseline_candidates_45.csv',keep_default_na=False)
    formulas={
        'known':{0:'x_q',1:'mu_train_c',2:'max(0, x_q + mu_train_c - mu_train_control)'},
        'combo':{0:'x_q',1:'max(0, x_q + sum_a(mu_train_a - mu_train_control))',2:'max(0, x_q + 0.5*sum_a(mu_train_a - mu_train_control))'},
        'D036':{0:'x_q',1:'max(0, x_q + sum_a(mu_train_a - mean(x_q)))',2:'max(0, x_q + 0.5*sum_a(mu_train_a - mean(x_q)))'},
        'temporal':{0:'x_source',1:'max(0, x_source + mu_linear(t) - mean(x_source))',2:'max(0, x_source + 0.5*(mu_linear(t) - mean(x_source)))'}}
    for i,r in baseline.iterrows():
        family='temporal' if r.track=='C' else 'D036' if r.dataset=='D036' else 'combo' if r.dataset=='D007' else 'known'
        baseline.loc[i,'formula']=formulas[family][int(r.candidate)]
        baseline.loc[i,'source_state']='Donor-matched query state' if r.dataset=='D065' else 'Pooled training day2/day6 cells' if r.dataset=='D027' else 'Latest training stage cells' if r.track=='C' else 'Query control; validation uses validation controls, falling back to training controls'
        baseline.loc[i,'validation_aggregation']='Arithmetic mean of validation unit/condition MSE; stage-donor units for D065'
        baseline.loc[i,'tie_rule']='np.argmin, first candidate at exactly equal validation MSE'
        baseline.loc[i,'test_isolation_implementation']='Source code writes selection.json before loading test role'
        baseline.loc[i,'historical_execution_evidence']='Original selection artifact and independent historical ordering receipt not recovered'
    baseline.to_csv(OUT/'baseline_candidates_45.csv',index=False,encoding='utf-8-sig')
    ds=pd.read_csv(OUT/'dataset_sources_15.csv',keep_default_na=False)
    mask=ds.dataset.eq('D045');proof=json.loads((ROUND/'D045_processed_source_provenance.json').read_text(encoding='utf-8'))
    for key,value in dict(accession_or_source='GPerturb processed release 10.6084/m9.figshare.26491588.v3; file 48168541',
                          source_urls=proof['file']['download_url'],source_landing_url=proof['author_release_url'],
                          linked_reference_doi=proof['author_release_doi'],official_accession_title='GPerturb: Gaussian process modelling of single-cell perturbation data (processed Replogle file)',
                          processed_file_crosswalk_status='VERIFIED author release file ID + size + MD5 + local SHA256 + analysis panel source hash; upstream experimental accession unresolved').items():
        ds.loc[mask,key]=value
    ds.loc[mask,'processed_source_sha256']=proof['sha256'];ds.loc[mask,'processed_source_md5']=proof['md5']
    ds.to_csv(OUT/'dataset_sources_15.csv',index=False,encoding='utf-8-sig')
    access=pd.read_csv(OUT/'information_access_matrix_24.csv',keep_default_na=False)
    for i,r in access.iterrows():
        access.loc[i,'control_information_matched_reference']='No-change query-control RNA; model additionally has prior/RegVelo U-S; KO validation still used for model selection' if r.model in ['CellOracle','RegVelo'] else 'Not the target of the present two-model matched-information supplement'
    access.to_csv(OUT/'information_access_matrix_24.csv',index=False,encoding='utf-8-sig')
    blockers=dict(status='CORE_BASELINE_SELECTION_RECEIPTS_STILL_UNAVAILABLE',client_date='2026-12-04',
        source_code= 'source_records/optimized_baselines.py',source_sha256=hashlib.sha256((OUT/'source_records/optimized_baselines.py').read_bytes()).hexdigest(),
        candidate_formulas='Recovered 45 candidate definitions for 15 datasets',
        validation_candidate_scores='Not recovered for the core 15-dataset benchmark',
        selected_candidate_per_dataset='Not authenticated; validation-empty default0 is a code rule, not a historical selection receipt',
        test_separation='Implementation writes selection before test load; historical independent execution ordering not authenticated',
        search_scope=['Project files including ignored files','20261126 code/config archive','20261201 closeout archive','20261106 prediction checkpoint archive'],
        read_only_server_attempt='ssh huawei-pcos ConnectTimeout=10 BatchMode=yes: connection timeout',
        inference_from_test_mse=False,new_training_or_inference=False)
    (ROUND/'core_baseline_recovery_status.json').write_text(json.dumps(blockers,indent=2),encoding='utf-8')
    print('45 formulas and D045 processed-source proof packaged; missing selection receipts remain explicit.')

if __name__=='__main__':main()
