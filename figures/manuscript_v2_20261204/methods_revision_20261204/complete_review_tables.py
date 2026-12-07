"""Package exact recorded sources and summarize evidence gaps; never execute adapters."""
from pathlib import Path
import csv, gzip, hashlib, json, shutil
import pandas as pd

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]

def main():
    adapters = pd.read_csv(OUT / 'adapter_source_resolution.csv').fillna('')
    copies = []
    for row in adapters.to_dict('records'):
        if not row['exact_source']:
            continue
        src = REPO / row['exact_source']
        assert hashlib.sha256(src.read_bytes()).hexdigest() == row['adapter_sha256']
        dest = OUT / 'exact_adapter_sources' / src.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(src, dest)
        copies.append(dict(model=row['model'], sha256=row['adapter_sha256'],
                           path=dest.relative_to(OUT).as_posix(),
                           interpretation='Exact executed source; inspect full candidate factory and fixed settings without executing it'))
    (OUT/'exact_adapter_source_manifest.json').write_text(json.dumps(copies, indent=2), encoding='utf-8')
    info = pd.read_csv(OUT/'information_access_matrix_24.csv')
    info.loc[info.model.eq('D-SPIN'), 'evidence_scope'] = 'Exact final adapter source NOT recovered; adjacent archived revision and fit records only; information-access interpretation remains provisional'
    info.to_csv(OUT/'information_access_matrix_24.csv', index=False, encoding='utf-8-sig')
    model_sources=pd.read_csv(OUT/'model_sources_and_environments_24.csv')
    model_sources.loc[model_sources.model.eq('D-SPIN'),'pretrained_weights_used']='Exact final source not recovered; no external learned weights in adjacent archived implementation'
    model_sources.to_csv(OUT/'model_sources_and_environments_24.csv',index=False,encoding='utf-8-sig')
    fits=json.loads(gzip.decompress((REPO/'figures/source_data/recorded_compute_metadata.json.gz').read_bytes()))['records']
    selected=pd.read_csv(OUT/'selected_configurations_182.csv')
    selected['full_recorded_fit_fields_json']=[json.dumps([
        dict(seed=f['seed'],candidate=f['candidate'],fit_sha256=f['fit_sha256'],fit=f['fit'])
        for f in fits if (f['model'],f['dataset'],f['board'])==(r['model'],r['dataset'],r['board'])
    ],ensure_ascii=False) for r in selected.to_dict('records')]
    selected.to_csv(OUT/'selected_configurations_182.csv',index=False,encoding='utf-8-sig')
    specs = pd.read_csv(OUT/'candidate_specifications_from_exact_source.csv')
    specs['interpretation'] = 'Static candidate-dependent expression; not a complete configuration or HPO validation receipt'
    for model in ['State', 'CMonge']:
        mask = specs.model.eq(model)
        # These expressions are learning-rate multipliers; base 1e-4 is matched to
        # the executed official-configuration SHA, not inferred from test scores.
        specs.loc[mask, 'matched_official_base_lr'] = 1e-4
        specs.loc[mask, 'absolute_lr_candidate0'] = 1e-4
        specs.loc[mask, 'absolute_lr_candidate1'] = 5e-5
        specs.loc[mask, 'absolute_lr_candidate2'] = 2e-4
    specs.to_csv(OUT/'candidate_specifications_from_exact_source.csv', index=False, encoding='utf-8-sig')
    panels = json.loads((OUT.parent/'methods_sources/core_panel_inventory.json').read_text(encoding='utf-8'))
    shutil.copy2(OUT.parent/'methods_sources/core_panel_inventory.json', OUT/'source_records/core_panel_inventory.json')
    strategy = {
        'A': ['original_no_change', 'known_target_mean_or_additive_singles', 'query_anchored_full_or_half_additive_response'],
        'B': ['original_no_change', 'known_stimulus_mean_or_additive_singles', 'query_anchored_response_transfer'],
        'C': ['original_persistence_or_pooled_flanks', 'linear_training_time_mean_translation', 'half_linear_training_time_mean_translation'],
        'D': ['original_no_change', 'known_intervention_training_mean', 'query_anchored_known_intervention_response']}
    tracks = {d:t for t,ds in {'A':['D029','D036','D045'], 'B':['D007','D012','D015','D048','D054'], 'C':['D008','D027','D046','D059','D065'], 'D':['D055','D060']}.items() for d in ds}
    rows = []
    for p in panels:
        d = p['dataset']; t = tracks[d]
        for c, name in enumerate(strategy[t]):
            rows.append(dict(dataset=d, track=t, candidate=c, name=name,
                             validation_cells=p['roles']['val']['rows'],
                             selection_rule='Lowest validation unit-macro MSE; candidate0 if validation empty',
                             actual_selection_receipt='NOT_RECOVERED_LOCALLY',
                             no_validation_default_by_rule=0 if not p['roles']['val']['rows'] else '',
                             source='source_records/optimized_baselines.py',
                             warning='Default prescribed by code is distinguished from an authenticated selection receipt'))
    pd.DataFrame(rows).to_csv(OUT/'baseline_candidates_45.csv', index=False, encoding='utf-8-sig')
    shutil.copy2(REPO/'training_snapshot/code/optimized_baselines.py', OUT/'source_records/optimized_baselines.py')
    hardware = json.loads((OUT/'source_records/hardware_inventory_historical.json').read_text(encoding='utf-8'))
    (OUT/'hardware_evidence.json').write_text(json.dumps(dict(
        historical_inventory_utc=hardware['utc'], platform=hardware['platform'],
        cpu_architecture=hardware['machine'], cpu_logical_count=hardware['cpu_count'],
        cpu_model='NOT_RECORDED', host_memtotal_KiB=525699148,
        accelerator='Ascend 910B4', cards_in_inventory=8, device_memory_GiB=32,
        npu_smi_version='25.2.0',
        per_job_protocol=dict(cpu_cores=8, host_memory_cap_GiB=64, max_npu_cards=1),
        scope='Historical host inventory and protocol entitlement, not proof of identical effective speed or per-fit memory enforcement',
        final_per_fit_versions='NOT_COMPLETELY_RECOVERED'), indent=2), encoding='utf-8')
    frame = pd.read_csv(OUT/'program_coverage_sensitivity_cases.csv')
    keys = ['dataset','board','model']
    primary = frame[(frame.min_genes==10)&(frame.min_fraction==.1)][keys+['scorable','all_seed_improve','mean_ratio']]
    paired = []
    for (n,f), sub in frame.groupby(['min_genes','min_fraction']):
        pair = primary.merge(sub, on=keys, suffixes=('_primary','_alternative'))
        pair = pair[pair.scorable_primary & pair.scorable_alternative]
        paired.append(dict(min_genes=n, min_fraction=f, common_scorable_cases=len(pair),
                           primary_allseed_improve=int(pair.all_seed_improve_primary.sum()),
                           alternative_allseed_improve=int(pair.all_seed_improve_alternative.sum()),
                           classification_changed=int((pair.all_seed_improve_primary!=pair.all_seed_improve_alternative).sum()),
                           scope='Same model-dataset-budget cases; eligible program sets can still change'))
    pd.DataFrame(paired).to_csv(OUT/'program_coverage_paired_cases.csv', index=False, encoding='utf-8-sig')
    print(json.dumps(dict(exact_adapter_copies=len(copies), baseline_candidates=len(rows), paired_sensitivity_rows=len(paired))))

if __name__=='__main__': main()
