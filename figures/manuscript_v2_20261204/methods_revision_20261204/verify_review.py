"""Independent integrity/count checks for the added review; no model or figure mutation."""
from pathlib import Path
import csv, hashlib, json, re
OUT=Path(__file__).resolve().parent
REPO=OUT.parents[2]
def rows(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    summary=json.loads((OUT/'audit_summary.json').read_text())
    for file,h in summary['inputs_sha256'].items():assert sha(REPO/file)==h,file
    rank=rows('ranking_common_scope.csv')
    assert len(rank)==64 and all(x['rank_unchanged']=='True' and x['ratio_unchanged']=='True' for x in rank)
    assert [int(r['pair_common_reversals']) for r in rows('reversal_scope_sensitivity.csv')]==[86,84,73]
    assert all(r['pair_common_reversals']==r['all_model_common_reversals'] for r in rows('reversal_scope_sensitivity.csv'))
    assert len(rows('information_access_matrix_24.csv'))==24
    assert len(rows('dataset_sources_15.csv'))==15
    selected=rows('selected_configurations_182.csv')
    assert len(selected)==182 and sum(int(r['repeats']) for r in selected)==546
    fits=[f for r in selected for f in json.loads(r['full_recorded_fit_fields_json'])]
    assert len(fits)==546 and len(rows('fit_clock_and_hardware_546.csv'))==546
    for file in ['exact_adapter_source_manifest.json','exact_configuration_sources.json','environment_lock_manifest.json']:
        manifest=json.loads((OUT/file).read_text())
        for r in manifest:assert sha(OUT/r['path'])==r['sha256'],r['path']
    assert len(json.loads((OUT/'exact_adapter_source_manifest.json').read_text()))==46
    assert len(rows('baseline_candidates_45.csv'))==45
    threshold=rows('threshold_sensitivity_core.csv')
    strong={(r['board'],float(r['threshold_pct'])):int(r['stable_wins']) for r in threshold if r['baseline']=='optimized'}
    assert [strong['best',x] for x in [0.,1.,5.]]==[13,12,9]
    assert [strong['budget',x] for x in [0.,1.,5.]]==[12,12,9]
    response=rows('response_fraction_sensitivity.csv')
    assert [(int(x['mse_wins']),int(x['joint_wins']),int(x['overlap'])) for x in response]==[(24,16,6),(24,14,6)]
    primary=[r for r in rows('program_coverage_sensitivity_summary.csv') if int(r['min_genes'])==10 and float(r['min_fraction'])==.1][0]
    assert (int(primary['scorable']),int(primary['all_seed_improve']))==(70,14)
    method=(OUT.parent/'METHODS_ZH.md').read_text(encoding='utf-8')
    assert re.findall(r'^## (2\.\d+) ',method,re.M)==['2.'+str(i) for i in range(1,13)]
    assert '计算预算、资源配置与比较条件' in method and '## 2.10 外部数据集评估' in method
    assert '未完成评估（cNA）' in method
    assert all(phrase not in method for phrase in ['闭合','不由写作消除','不作补造','附近来源','14:02:04','14:30:54'])
    assert all(value in method for value in ['20261204','20261205','20000','95%','97.5%','2.5%'])
    assert all(r['formula'] for r in rows('baseline_candidates_45.csv'))
    matched=rows('round2/information_matched_core_summary.csv');assert len(matched)==16
    co=[r for r in matched if r['dataset']=='D055' and r['model']=='CellOracle' and r['comparison_level']=='control_information_matched']
    assert len(co)==2 and all(7.4671<float(r['mean_gain_pct'])<7.4673 and r['all_seed_improve']=='True' for r in co)
    assert not any(r['all_seed_improve']=='True' for r in matched if r['comparison_level']=='task_available_information')
    seedrows=rows('round2/information_matched_core_seed.csv');assert len(seedrows)==48
    from collections import defaultdict
    fixed_errors=defaultdict(set)
    for r in seedrows:fixed_errors[r['board'],r['dataset'],r['model'],r['seed']].add(float(r['model_mse']))
    assert len(fixed_errors)==24 and all(len(v)==1 for v in fixed_errors.values())
    ext=rows('round2/information_matched_external_seed.csv');assert len(ext)==6
    assert all(float(r['gain_pct'])<0 for r in ext if r['comparison_level']=='control_information_matched')
    assert all(float(r['gain_pct'])>0 for r in ext if r['comparison_level']=='task_available_information')
    provenance=json.loads((OUT/'round2/matched_information_provenance.json').read_text())
    assert provenance['source_vectors_sha256']==sha(REPO/provenance['source_vectors'])
    for r in provenance['saved_candidate_inputs']:assert sha(OUT/r['path'])==r['sha256']
    d045=json.loads((OUT/'round2/D045_processed_source_provenance.json').read_text(encoding='utf-8'))
    assert d045['sha256']=='24960f4ef9e9a42f5533e01b4e5327a450c9efb46550fa8eeba28d936c92250f'
    assert d045['file']['id']==48168541 and d045['direct_hdf5_matrix_shape']==[118641,1187]
    assert d045['md5']==d045['file']['computed_md5']
    recovered=json.loads((OUT/'round3/authoritative_recovery_summary.json').read_text())
    assert recovered['datasets']==15 and recovered['scored_repeats_reconciled']==546
    assert recovered['selected_baseline_predictions_exact'] and recovered['all15_validation_choices_match']
    subset=rows('round3/validation_available_sensitivity.csv')
    vals={(r['board'],r['baseline']):(int(r['model_dataset_groups']),int(r['stable_wins'])) for r in subset if r['scope']=='validation_available_only' and float(r['threshold_pct'])==0}
    assert vals=={('best','original'):(66,25),('best','optimized'):(66,11),('budget','original'):(68,25),('budget','optimized'):(68,10)}
    assert '表4' in method and '## 2.12 计算效率与研究可重复性' in method
    assert '主基准最终基线选择文件、D-SPIN精确执行源码及部分最终依赖版本缺少' not in method
    server=json.loads((OUT/'round3/server_full_methods_20261205/integrated_summary.json').read_text())
    assert server['sections_checked']==12 and server['original_fit_records']==546
    assert server['selection_groups']==182 and server['biological_artifacts_exact']==379
    assert not server['strict_equal_compute_established'] and not server['new_model_fits']
    for r in selected:
        assert r['selection_rule_reproduces']=='True' and r['test_used_for_selection']=='False'
        assert sha(OUT/r['hpo_validation_triplet_receipt'])==r['selection_receipt_sha256']
        assert len(json.loads(r['validation_results_json']))==(0 if r['no_independent_validation']=='True' else 3)
    # Embedded tables must render with a consistent column count.
    tables=re.findall(r'(?:^\|.*\|\n)+',method,re.M)
    assert len(tables)==4
    for table in tables:
        lines=table.strip().splitlines();counts=[line.count('|') for line in lines]
        assert len(set(counts))==1,counts
    for file in [OUT.parent/'METHODS_ZH.md',OUT.parent/'SUPPLEMENTARY_METHODS_ZH.md',OUT/'README.md',OUT/'REVIEW_REPORT_ZH.md']:
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf-8')):
            if not link.startswith(('http:','https:','#')):assert (file.parent/link.split('#')[0]).exists(),(file.name,link)
    print(json.dumps(dict(status='METHODS_REVIEW_CHECK_PASS',new_model_fits=0,method_sections=12,
                         model_rows=24,dataset_rows=15,fit_records=546,ranks_verified=64,matched_information_groups=8,
                         final_fairness_acceptance='NOT_ESTABLISHED'),ensure_ascii=False))
if __name__=='__main__':main()
