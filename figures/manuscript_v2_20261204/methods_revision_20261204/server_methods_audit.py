"""Read original server artifacts for a section-wide Methods check. Never starts models."""
from pathlib import Path
import csv,gzip,hashlib,json,os,re,sys
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
F=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
OUT=F/'results/methods_full_recheck_20261205'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def csvfile(name,rows):
    if not rows:return
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def write(name,data):(OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=read(Path('/tmp/vc_methods_audit_inputs.json'))
    records=json.loads(gzip.decompress(Path('/tmp/vc_methods_compute_metadata.json.gz').read_bytes()))['records']
    snapshot=json.loads(gzip.decompress(Path('/tmp/vc_methods_score_snapshot.json.gz').read_bytes()))
    expected={(t,b,d):ms for t,b,d,ms in snapshot['groups']}
    panels=read(F/'sources/Panel_Inventory.json');panel={r['dataset']:r for r in panels}
    role_rows=[];identity=[]
    for p in panels:
        ids={};gene_reference=None
        for role,ref in p['roles'].items():
            path=Path(ref['path'])
            with np.load(path,allow_pickle=False) as z:
                x=z['x'];genes=z['genes'];ids[role]=set(map(str,z['cell_id']))
                if gene_reference is None:gene_reference=genes
                row=dict(dataset=p['dataset'],role=role,rows=x.shape[0],genes=x.shape[1],
                         metadata_rows=ref['rows'],metadata_genes=ref['genes'],
                         shape_matches=x.shape==(ref['rows'],ref['genes']),
                         byte_hash_matches=sha(path)==ref['sha256'],gene_axis_shared=bool(np.array_equal(genes,gene_reference)),
                         finite_expression=bool(np.isfinite(x).all()),unique_cell_ids=len(ids[role])==len(x))
                role_rows.append(row)
        identity.append(dict(dataset=p['dataset'],train_test_overlap=len(ids['train']&ids['test']),
                             train_validation_overlap=len(ids['train']&ids['val']),validation_test_overlap=len(ids['val']&ids['test']),
                             query_training_overlap=len(ids['query']&ids['train']),query_test_overlap=len(ids['query']&ids['test'])))
    csvfile('role_schema_hashes.csv',role_rows);csvfile('cell_identity_roles.csv',identity)
    fit_rows=[];selection_rows=[];seen=set();copies=OUT/'selected_configuration_receipts';copies.mkdir(exist_ok=True)
    for r in records:
        run=F/r['path'];fit=read(run/'fit.json');fit_hash=sha(run/'fit.json')
        with (run/'scores.csv').open(encoding='utf-8-sig',newline='') as f:scores=list(csv.DictReader(f))
        actual=[]
        for s in scores:
            orig=s.get('baseline_mean_mse') or s.get('no_change_mse') or s.get('persistence_mean_mse')
            actual.append((float(s.get('mean_expression_mse') or s['mean_mse']),float(orig),float(s['optimized_baseline_mse']),s['test_sha256'],s['query_sha256'],s.get('stage') or ''))
        old=expected[r['track'],r['board'],r['dataset']][r['model']][str(r['seed'])]
        frozen=sorted(tuple(v) for v in old.values());actual=sorted(actual)
        lease=fit.get('cpu_resource_lease',r.get('cpu_resource_lease',{}))
        seed=fit.get('seed',fit.get('training_seed'))
        fit_rows.append(dict(model=r['model'],dataset=r['dataset'],board=r['board'],seed=r['seed'],candidate=r['candidate'],
                             fit_sha_matches=fit_hash==r['fit_sha256'],score_values_match_snapshot=actual==frozen,
                             score_units=len(actual),recorded_seed_matches=seed==r['seed'],recorded_candidate_matches=fit.get('candidate')==r['candidate'],
                             adapter_source_available=fit.get('adapter_sha256') in inputs['adapter_hashes'],
                             eight_core_lease=lease.get('threads')==8,
                             training_test_expression_flag=fit.get('test_expression_loaded','NOT_RECORDED'),
                             budget_cap_seconds=fit.get('budget_cap_seconds'),training_seconds=fit.get('training_seconds'),
                             stop_reason=fit.get('stop_reason','NOT_RECORDED'),hardware='CPU' if fit.get('card') is None else 'CPU+NPU'))
        key=r['model'],r['board'],r['dataset']
        if key in seen:continue
        seen.add(key);model,board,d=key;stem=f'{model}_{board}_{d}'
        suffix=run.name.removeprefix(f"repeat_c{r['candidate']}_s{r['seed']}")
        exact=F/'configs'/(stem+suffix+'_selected.json')
        fallback=F/'configs'/(stem+'_selected.json')
        matching=[]
        for path in sorted((F/'configs').glob(stem+'*_selected.json')):
            cfg=read(path)
            if cfg.get('selected_candidate')==r['candidate']:matching.append((path,cfg))
        chosen=next(((p,c) for p,c in matching if p==exact),None) or next(((p,c) for p,c in matching if p==fallback),None) or (matching[-1] if matching else None)
        if chosen:
            path,cfg=chosen;no_val=panel[d]['roles']['val']['rows']==0;values=cfg.get('validation_results',[])
            try:
                pairs=[(float(x[0]),int(x[1])) for x in values]
                rule=(r['candidate']==0) if no_val else (len(pairs)==3 and min(pairs)[1]==r['candidate'])
            except (ValueError,TypeError,KeyError):pairs=[];rule=False
            evidence={}
            for label,v in cfg.get('supplemental_validation_evidence',{}).items():
                p=Path(v['path']);evidence[label]=p.exists() and sha(p)==v['sha256']
            (copies/path.name).write_bytes(path.read_bytes())
            selection_rows.append(dict(model=model,board=board,dataset=d,candidate=r['candidate'],receipt_found=True,
                                       receipt_path=str(path.relative_to(F)),receipt_sha256=sha(path),exact_suffix_receipt=path==exact,
                                       selection_rule_reproduces=bool(rule),validation_candidate_count=len(pairs),no_independent_validation=no_val,
                                       test_used_flag=cfg.get('test_used','NOT_RECORDED'),supplemental_hashes_verified=all(evidence.values()),
                                       complete_receipt_json=json.dumps(cfg,ensure_ascii=False)))
        else:selection_rows.append(dict(model=model,board=board,dataset=d,candidate=r['candidate'],receipt_found=False,
                                         receipt_path='',receipt_sha256='',exact_suffix_receipt=False,selection_rule_reproduces=False,
                                         validation_candidate_count=0,no_independent_validation=panel[d]['roles']['val']['rows']==0,
                                         test_used_flag='NOT_RECORDED',supplemental_hashes_verified=False,complete_receipt_json=''))
    csvfile('fit_and_score_checks_546.csv',fit_rows);csvfile('model_selection_checks_182.csv',selection_rows)
    external=[]
    for r in inputs['external_artifacts']:
        p=Path(r['remote_path']);exists=p.exists();actual=sha(p) if exists else ''
        external.append(dict(local_path=r['local_path'],remote_path=str(p),exists=exists,sha256=actual,expected_sha256=r['sha256'],matches=actual==r['sha256']))
    csvfile('external_and_biology_source_hashes.csv',external)
    summary=dict(section_scope='All12Methods sections; existing outputs only',panels=len(panels),role_files=len(role_rows),
                 all_role_shapes_hashes_axes_valid=all(r['shape_matches'] and r['byte_hash_matches'] and r['gene_axis_shared'] and r['finite_expression'] and r['unique_cell_ids'] for r in role_rows),
                 train_test_overlapping_datasets=[r['dataset'] for r in identity if r['train_test_overlap']],
                 train_validation_overlapping_datasets=[r['dataset'] for r in identity if r['train_validation_overlap']],
                 validation_test_overlapping_datasets=[r['dataset'] for r in identity if r['validation_test_overlap']],
                 fit_records=len(fit_rows),fit_hash_mismatches=[r for r in fit_rows if not r['fit_sha_matches']],
                 score_snapshot_mismatches=[r for r in fit_rows if not r['score_values_match_snapshot']],
                 source_hash_gaps=[r for r in fit_rows if not r['adapter_source_available']],
                 seed_identity_issues=[r for r in fit_rows if not r['recorded_seed_matches']],
                 candidate_identity_issues=[r for r in fit_rows if not r['recorded_candidate_matches']],
                 core_lease_issues=[r for r in fit_rows if not r['eight_core_lease']],
                 model_selection_groups=len(selection_rows),selection_receipts_found=sum(r['receipt_found'] for r in selection_rows),
                 selection_rule_issues=[r for r in selection_rows if not r['selection_rule_reproduces']],
                 external_artifacts=len(external),external_hash_mismatches=[r for r in external if not r['matches']],
                 new_model_fit_or_inference=False,original_files_modified=False,
                 strict_equal_compute_fairness='NOT_ESTABLISHED',pretraining_overlap='NOT_COMPREHENSIVELY_EXCLUDED')
    write('summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['fit_hash_mismatches','score_snapshot_mismatches','source_hash_gaps','seed_identity_issues','candidate_identity_issues','core_lease_issues','selection_rule_issues','external_hash_mismatches']},ensure_ascii=False))
    print(json.dumps({k:len(summary[k]) for k in ['fit_hash_mismatches','score_snapshot_mismatches','source_hash_gaps','seed_identity_issues','candidate_identity_issues','core_lease_issues','selection_rule_issues','external_hash_mismatches']}))
if __name__=='__main__':main()
