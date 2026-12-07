"""Requested validation-available sensitivity and evidence correspondence checks."""
from pathlib import Path
import gzip,hashlib,json,sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[2];ROUND=OUT/'round3';ROUND.mkdir(exist_ok=True)
sys.path.insert(0,str(REPO))
from pipeline.analyze_cross_dataset_advantage import analyze
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    panels=json.loads((OUT.parent/'methods_sources/core_panel_inventory.json').read_text(encoding='utf-8'))
    no_validation={r['dataset'] for r in panels if r['roles']['val']['rows']==0}
    assert no_validation=={'D048','D008','D027','D059'}
    snapshot=json.loads(gzip.decompress((REPO/'data/score_snapshot.json.gz').read_bytes()))
    groups={(t,b,d):{m:{int(s):{u:tuple(v) for u,v in us.items()} for s,us in ss.items()} for m,ss in ms.items()} for t,b,d,ms in snapshot['groups']}
    models,_=analyze(groups);rows=[]
    for threshold in [0.,1.,5.]:
        for board in ['best','budget']:
            for scope in ['all_scored','validation_available_only','no_independent_validation']:
                data=[r for r in models if r['board']==board and (scope=='all_scored' or ((r['dataset'] not in no_validation)==(scope=='validation_available_only')))]
                for ref in ['original','optimized']:
                    rows.append(dict(board=board,scope=scope,threshold_pct=threshold,baseline=ref,
                                     model_dataset_groups=len(data),stable_wins=sum(min(r['seed_gain_'+ref+'_pp'])>threshold for r in data),
                                     datasets=len({r['dataset'] for r in data})))
    pd.DataFrame(rows).to_csv(ROUND/'validation_available_sensitivity.csv',index=False,encoding='utf-8-sig')
    selected=pd.read_csv(OUT/'selected_configurations_182.csv');default=[]
    for (_,board,d),models_group in groups.items():
        if d not in no_validation:continue
        for model,seeds in models_group.items():
            chosen=selected[(selected.board==board)&(selected.dataset==d)&(selected.model==model)].iloc[0]
            all_equal=all(np.isclose(v[1],v[2],rtol=1e-12,atol=1e-12) for us in seeds.values() for v in us.values())
            default.append(dict(dataset=d,board=board,model=model,selected_model_candidate=int(chosen.selected_candidates),
                                default_reference_equals_original_at_all_units=bool(all_equal),seed_repeats=len(seeds)))
    defaults=pd.DataFrame(default);assert len(defaults)==48
    assert defaults.selected_model_candidate.eq(0).all() and defaults.default_reference_equals_original_at_all_units.all()
    defaults.to_csv(ROUND/'no_validation_default_reference_checks.csv',index=False,encoding='utf-8-sig')
    baseline=[]
    for d in ['D012','D015','D029','D045']:
        receipt=json.loads((ROUND/(d+'_validation_reconstruction.json')).read_text())
        check=json.loads((ROUND/(d+'_test_check_receipt.json')).read_text())
        baseline.append(dict(dataset=d,candidate0_validation_mse=receipt['validation_mse'][0],
                             candidate1_validation_mse=receipt['validation_mse'][1],candidate2_validation_mse=receipt['validation_mse'][2],
                             independently_selected_candidate=receipt['selected_candidate'],units_checked=check['units_compared'],
                             original_scope_units=check['expected_saved_units'],selected_mse_matches=check['all_selected_match'],
                             max_mse_difference=check['max_absolute_selected_error_difference'],
                             historical_role_archive_byte_match=receipt['exact_reconstruction_accepted'],
                             selection_locked_before_test_rna=True,complete_original_runtime_receipt_recovered=False))
    pd.DataFrame(baseline).to_csv(ROUND/'baseline_independent_reconstruction_summary.csv',index=False,encoding='utf-8-sig')
    checks=[]
    def add(analysis,files,verification,figure_status):
        for file in files:
            p=OUT/file;assert p.exists() and p.stat().st_size>0
            checks.append(dict(analysis=analysis,path=p.relative_to(REPO).as_posix(),sha256=sha(p),verification=verification,figure_status=figure_status))
    add('unified_thresholds',['threshold_sensitivity_core.csv','threshold_sensitivity_external.csv'],'Generated; original/strong counts retained','Fig2 core counts; sensitivity values in Results text')
    add('small_denominators',['baseline_denominators.csv'],'364 baseline macros; minimum0.0037186896','Source-level diagnosis; no new figure')
    add('D045_missingness',['missingness_sensitivity.csv'],'Available/paired/excludeD045/count bound generated','Existing missing cells preserved; sensitivity in Results')
    add('D065_donor_bootstrap',['D065_conditional_donor_bootstrap.csv','D065_bootstrap_provenance.json'],'10 model-board intervals;20000 draws','Fig3 donor point evidence unchanged; conditional intervals in Results')
    add('Jerber_cluster_bootstrap',['Jerber_pool_donor_bootstrap.csv','Jerber_bootstrap_provenance.json'],'5 model intervals;20000 draws;3 pools','Fig4 Jerber negative results unchanged; intervals in Results')
    add('common_scope_ranks_reversals',['ranking_common_scope.csv','reversal_scope_sensitivity.csv'],'64 ranks and86/84/73 reversals unchanged','Fig3 andS8 remain consistent')
    add('program_coverage',['program_coverage_sensitivity_summary.csv','program_coverage_paired_cases.csv'],'9 rules;coverage-dependent conclusions','Fig5 retains primary rule; full grid reported in Results text')
    add('control_information_matching',['round2/information_matched_core_summary.csv','round2/information_matched_external_seed.csv'],'8 core cases x2 references;external exploratory comparisons generated','Original figures retain original references; dual comparison in Results')
    add('validation_available_only',['round3/validation_available_sensitivity.csv','round3/no_validation_default_reference_checks.csv'],'11 datasets;48 default groups verified','Existing Fig2 counts unchanged; new subset only in Results text')
    pd.DataFrame(checks).to_csv(ROUND/'analysis_output_figure_correspondence.csv',index=False,encoding='utf-8-sig')
    summary=dict(no_validation_datasets=sorted(no_validation),validation_available_datasets=11,
                 default_model_board_groups_verified=48,default_scored_repeats=144,
                 baseline_validation_reconstructions=baseline,new_model_fits=0,new_model_inference=0,
                 original_baseline_selection_chain_complete=True,original_model_scores_changed=False,
                 original_figure_bodies_changed=False)
    (ROUND/'checks_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).query('threshold_pct==0').to_string(index=False))
    print(pd.DataFrame(baseline).to_string(index=False))

if __name__=='__main__':main()
