"""Integrate verified server receipts into existing reproducibility tables.

Edits documentation and audit tables only. It never changes scored data or figures.
"""
from pathlib import Path
import csv,hashlib,json

OUT=Path(__file__).resolve().parent
SERVER=OUT/'round3/server_full_methods_20261205'

def readrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    summary=json.loads((SERVER/'summary.json').read_text())
    assert summary['fit_records']==546 and summary['selection_receipts_found']==182
    for key in ['fit_hash_mismatches','score_snapshot_mismatches','source_hash_gaps',
                'seed_identity_issues','candidate_identity_issues','core_lease_issues','selection_rule_issues']:
        assert not summary[key],key
    receipts=readrows(SERVER/'model_selection_checks_182.csv')
    by={(r['model'],r['dataset'],r['board']):r for r in receipts}
    selected=readrows(OUT/'selected_configurations_182.csv')
    for r in selected:
        s=by[r['model'],r['dataset'],r['board']]
        p=SERVER/'selected_configuration_receipts'/Path(s['receipt_path']).name
        assert sha(p)==s['receipt_sha256'] and s['exact_suffix_receipt']=='True'
        r['hpo_validation_triplet_receipt']=p.relative_to(OUT).as_posix()
        r['selection_receipt_sha256']=s['receipt_sha256']
        r['validation_results_json']=json.dumps(json.loads(s['complete_receipt_json']).get('validation_results',[]))
        r['selection_rule_reproduces']=s['selection_rule_reproduces']
        r['no_independent_validation']=s['no_independent_validation']
        r['test_used_for_selection']=s['test_used_flag']
    writecsv(OUT/'selected_configurations_182.csv',selected)
    artifacts=readrows(SERVER/'extended_artifact_correspondence.csv')
    matched={'EXACT_EXPECTED_PATH','EXACT_COLLECTED_COPY_DIFFERENT_PATH','IDENTICAL_JSON_CONTENT'}
    bio=[r for r in artifacts if r['local_path'].startswith('validation/biological/')]
    fitmeta=[r for r in artifacts if '/fit_metadata/' in r['local_path']]
    assert len(bio)==379 and all(r['status']=='EXACT_EXPECTED_PATH' for r in bio)
    assert len(fitmeta)==105 and all(r['status'] in matched for r in fitmeta)
    scientific=[]
    for r in artifacts:
        p=r['local_path']
        if '/results/' in p and p.endswith(('mouse_scores.csv','donor_scores.csv','seed_scores.csv','unit_scores.csv',
                                          'baseline_selection.json','score_vectors.json.gz','mean_expression_source.json.gz')):
            assert r['status'] in matched,(p,r['status'])
            scientific.append(r)
    writecsv(SERVER/'active_endpoint_correspondence.csv',scientific)
    notes=[
      ('external_validation/model_scope.json','Historical server registry predates local completed results; final coverage is derived from the latest immutable scored endpoints, not this registry.'),
      ('external_validation/model_scope.csv','Same historical registry difference as model_scope.json; not a score table.'),
      ('external_validation/genetic_followup_20261203/code/inspect_atlas_coverage.py','Local version adds optional dependency path, explicit UTF-8, and observed=True to categorical summaries. Preserve server copy. Actual selected panels and endpoint files verified separately.'),
      ('external_validation/native_completion_20261204/code/collect.py','Local collector additionally retrieves two MAP import-failure receipts; no scoring change.'),
      ('external_validation/native_completion_20261204/code/prepare_celloracle.py','Local version adds source/archive and prepared-file hash assertions. Preserve executed server copy; values and selected panels were not replaced.'),
      ('validation/independent/results/summary.json','JSON values identical; serialization differs.')]
    writecsv(SERVER/'version_difference_dispositions.csv',[dict(local_path=p,interpretation=t,original_overwritten=False) for p,t in notes])
    sections=[
      ('2.1','Framework and analysis units','VERIFIED_WITH_SCOPE_LIMITS','546 fits; 182 complete groups; NA/cNA distinction; mean RNA endpoint only','fit_and_score_checks_546.csv'),
      ('2.2','Model eligibility and implementations','VERIFIED_WITH_SCOPE_LIMITS','24 purposively selected models; 46 exact adapter sources; not a systematic literature search','../../exact_adapter_source_manifest.json'),
      ('2.3','Dataset eligibility and sources','PARTIALLY_VERIFIED_SOURCE_MAPPING','15 role inventories verified. D045 processed release verified; original experimental accession remains unresolved. Upstream QC is not reconstructed','role_schema_hashes.csv'),
      ('2.4','Panel roles and feature axes','VERIFIED_PANEL_LEVEL','60 original hashes, shapes, finite values, shared gene axes and cell identities verified; no train/val/test cell-identity overlap. Does not exclude all upstream or pretraining leakage','cell_identity_roles.csv'),
      ('2.5','Hyperparameter selection and information access','VERIFIED_WITH_PRETRAINING_LIMIT','182 exact-version receipts: 134 contain three validation scores, 48 default c0; all choices and final candidate identities agree. Pretraining overlap not comprehensively excluded','model_selection_checks_182.csv'),
      ('2.6','Budgets and hardware','VERIFIED_RECORDS_NOT_EQUAL_COMPUTE','546 fit hashes, seed identities and 8-core leases agree; 309 CPU and 237 CPU+NPU fits. Native clocks and hardware differ; current host inventory is not a historical per-job environment capture','fit_and_score_checks_546.csv'),
      ('2.7','Baseline construction and selection','INDEPENDENT_RECOMPUTATION_MATCH','15 choices, 726 selected predictions exact, 546 score links; 11 validation-selected plus four default datasets. Tiny unselected D008 trend differences retained','../authoritative_recovery_summary.json'),
      ('2.8','Metrics and descriptive uncertainty','VERIFIED_SAVED_OUTPUT_ANALYSES','Threshold, small denominator, missingness, validation-only and conditional bootstrap results exist; conditional intervals do not account for retraining','../analysis_output_figure_correspondence.csv'),
      ('2.9','Rank reversals and donor case','VERIFIED_SAVED_OUTPUT_ANALYSES','64 common-scope ranks unchanged; reversals 86/84/73; D065 donor bootstrap and all 5 models retained','../../ranking_common_scope.csv'),
      ('2.10','External assessments','VERIFIED_ACTIVE_ENDPOINTS_WITH_LIMITS','Active per-unit outcomes and baseline choices agree; 105 collected fit metadata JSON values agree; earlier paired CMonge summary agrees semantically. Old server model_scope registry not used for final coverage','active_endpoint_correspondence.csv'),
      ('2.11','Observed response and programs','VERIFIED_WITH_COVERAGE_LIMIT','379 biological artifacts byte-identical, including protocol, scripts, profiles and results. Program findings depend on coverage criteria','extended_artifact_correspondence.csv'),
      ('2.12','Resource records and reproducibility','VERIFIED_WITH_ENVIRONMENT_LIMIT','Single-final-fit cost only; excludes HPO. Exact sources and configuration receipts available; some final dependency versions and full training replay remain incomplete','../../fit_clock_and_hardware_546.csv')]
    writecsv(SERVER/'methods_12_section_evidence.csv',[dict(section=n,topic=t,status=s,finding=f,evidence=e) for n,t,s,f,e in sections])
    result=dict(sections_checked=12,original_fit_records=546,selection_groups=182,
                validation_selected_model_groups=134,default_model_groups=48,
                baseline_datasets=15,selected_baseline_test_units=726,
                biological_artifacts_exact=379,external_collected_fit_metadata_verified=105,
                active_endpoint_artifacts=len(scientific),strict_equal_compute_established=False,
                pretraining_overlap_comprehensively_excluded=False,new_model_fits=0,original_scores_modified=False)
    (SERVER/'integrated_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
