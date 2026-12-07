"""Recover source registries, actual fit settings and static candidate specifications."""
from pathlib import Path
import ast,csv,gzip,json,hashlib,collections,shutil,re
import pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[2];PROJECT=REPO.parent;STAGE8=PROJECT/'08_66套数据下载与24模型独立部署'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def main():
    sources=[STAGE8/'model_repository_registry.csv',STAGE8/'model_dependency_matrix.csv',STAGE8/'model_weight_registry.csv',STAGE8/'dataset_source_registry.csv',PROJECT/'09_Benchmark_Dataset_Selection_v1/Dataset_Selection_Final_Report.md',PROJECT/'13_Model_Deployment_Completion_v1/Model_Deployment_Registry.json']
    evidence=[]
    for p in sources:
        target=OUT/'source_records'/p.name;target.parent.mkdir(exist_ok=True);shutil.copy2(p,target);evidence.append(dict(path=str(p.relative_to(PROJECT)),copy=target.relative_to(OUT).as_posix(),sha256=sha(p)))
    repo=loadcsv(sources[0]);deps={r['model']:r for r in loadcsv(sources[1])};deploy={r['model']:r for r in json.loads(sources[-1].read_text(encoding='utf-8'))['models']}
    with gzip.open(REPO/'figures/source_data/recorded_compute_metadata.json.gz','rt',encoding='utf-8') as f:fits=json.load(f)['records']
    paths=list((REPO/'training_snapshot/code').glob('*.py'));lookup={sha(p):p for p in paths}
    models=[];info=[];specs=[];selected=[];adapters=[]
    for r in repo:
        m=r['model'];sub=[x for x in fits if x['model']==m];dd=deps[m];dep=deploy[m]
        models.append(dict(model=m,paper_doi=r['paper_doi'],paper_url=r['formal_paper_url'],official_repository='https://github.com/'+r['official_repository'],acquired_commit=r['commit'],deployment_commit=dep['source_commit'],source_acquisition_utc=r['source_utc'],historical_python=dd['python_installed'],historical_runtime_versions=dd['tested_runtime_versions'],environment_evidence_scope='Historical deployment snapshot; not a certified final per-fit environment lock',deployment_environment=dep['environment'],observed_backends='|'.join(sorted(set('CPU' if x['fit'].get('card') is None else 'CPU+NPU' for x in sub))),final_record_count=len(sub),final_runtime_version_complete='NOT_ESTABLISHED',pretrained_weights_used='scGPT features' if m=='CRISP' else 'SE600m, molecular and MAP-KG encoders' if m=='MAP' else 'No external learned weights found in audited fitting adapter; separately retain fixed priors',source_note=dep.get('limits','')))
        subset=sorted(set(x['fit'].get('adapter_sha256','') for x in sub));resolved=[]
        for h in subset:
            p=lookup.get(h);adapters.append(dict(model=m,adapter_sha256=h,exact_source=p.relative_to(REPO).as_posix() if p else '',exact_source_found=bool(p),records=sum(x['fit'].get('adapter_sha256')==h for x in sub)))
            if not p:continue
            resolved.append(p);tree=ast.parse(p.read_text(encoding='utf-8'));constants={}
            for node in ast.walk(tree):
                if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                    try:constants[node.targets[0].id]=ast.literal_eval(node.value)
                    except (ValueError,TypeError):pass
            found=[]
            for node in ast.walk(tree):
                if isinstance(node,ast.Subscript) and 'candidate' in ast.unparse(node.slice):
                    expression=ast.unparse(node)
                    class Replace(ast.NodeTransformer):
                        def __init__(self,c):self.c=c
                        def visit_Attribute(self,n):return ast.copy_location(ast.Constant(self.c),n) if n.attr=='candidate' else self.generic_visit(n)
                        def visit_Name(self,n):return ast.copy_location(ast.Constant(self.c),n) if n.id=='candidate' else n
                    values=[]
                    for c in range(3):
                        try:
                            expr=ast.fix_missing_locations(Replace(c).visit(ast.parse(expression,mode='eval')))
                            if any(isinstance(z,(ast.Call,ast.Attribute,ast.Lambda,ast.ListComp,ast.DictComp)) for z in ast.walk(expr)):raise ValueError('not literal arithmetic')
                            values.append(eval(compile(expr,'<static-candidate>','eval'),{'__builtins__':{}},constants))
                        except Exception:values.append('UNRESOLVED_EXPRESSION')
                    found.append(dict(model=m,adapter_sha256=h,source_path=p.relative_to(REPO).as_posix(),line=node.lineno,expression=expression,candidate0=json.dumps(values[0],ensure_ascii=False),candidate1=json.dumps(values[1],ensure_ascii=False),candidate2=json.dumps(values[2],ensure_ascii=False)))
            specs.extend(found)
        temporal=m in ['MIOFlow','PROFET','TIGON','scChronos','scNODE'];control_only=m in ['CellOracle','RegVelo']
        info.append(dict(model=m,fit_training_expression='Training control/WT only' if control_only else 'All permitted observed training stages' if temporal else 'Training control and observed intervention expression',validation_target_expression='Selection only when validation available',test_target_expression='Reserved for scoring; record/source review does not certify pretrained-data exclusion',query_control_access='Query sample count only in accepted conditional-generation path' if m in ['D-SPIN','scDiffusion'] else 'Expression or corresponding initial state via model-specific interface',intervention_or_context='Observed times and requested time' if temporal else dd['native_input'],external_pretrained_features='YES' if m in ['CRISP','MAP'] else 'NO_EXTERNAL_WEIGHTS_IDENTIFIED_IN_FIT_ADAPTER',regulatory_prior='YES' if m in ['CellOracle','RegVelo','GEARS'] else 'Model-specific annotations/identity as archived',pretraining_overlap_status='UNRESOLVED_ACCESSION_AND_SAMPLE_LEVEL' if m in ['CRISP','MAP'] else 'NOT_APPLICABLE_TO_EXTERNAL_PRETRAINED_WEIGHTS; development-data reuse is separate',development_exposure='TCDD, SciPlex explicitly used in official scVIDR examples; not developer-blind' if m=='scVIDR' else 'Not comprehensively excluded across source papers; registry records provenance, not independence',exact_adapter_hashes='|'.join(subset),evidence_scope='Final-fit hash-resolved adapter review; historical native_input used only as source descriptor'))
        for board,d in sorted(set((x['board'],x['dataset']) for x in sub)):
            ss=[x for x in sub if x['board']==board and x['dataset']==d]
            details=[]
            for x in ss:
                f=x['fit'];keep={k:v for k,v in f.items() if any(t in k.lower() for t in ['config','learning_rate','batch','hidden','architecture','layers','epoch','warmup','set_size','precision','weight_decay','native_foundation','variant','prior_sha','adapter_sha'])}
                details.append(dict(seed=x['seed'],candidate=x['candidate'],fit_sha256=x['fit_sha256'],parameters=keep))
            selected.append(dict(model=m,dataset=d,board=board,selected_candidates='|'.join(str(x) for x in sorted(set(x['candidate'] for x in ss))),repeats=len(ss),fit_settings_json=json.dumps(details,ensure_ascii=False),hpo_validation_triplet_receipt='NOT_INCLUDED_IN_LOCAL_CURRENT_SELECTION_ARCHIVE'))
    write('model_sources_and_environments_24.csv',models);write('information_access_matrix_24.csv',info);write('adapter_source_resolution.csv',adapters);write('candidate_specifications_from_exact_source.csv',specs);write('selected_configurations_182.csv',selected)
    dsreg={r['dataset_id']:r for r in loadcsv(STAGE8/'dataset_source_registry.csv')};panels=json.loads((OUT.parent/'methods_sources/core_panel_inventory.json').read_text(encoding='utf-8'));dsrows=[];splitrows=[]
    species={'D029':'Human','D036':'Human','D045':'Human','D007':'Human','D012':'Human','D015':'Mouse','D048':'Human','D054':'Human','D008':'Drosophila','D027':'Mouse','D046':'Mouse','D059':'Zebrafish','D065':'Human','D055':'Mouse','D060':'Zebrafish'}
    for p in panels:
        d=p['dataset'];m=p['manifest'];r=dsreg[d];shape=m.get('source_shape',[]);dsrows.append(dict(dataset=d,source_registry_name=r['dataset_name'],species=species[d],accession_or_source=r['original_entry'],source_urls=r['source_urls'],upstream_original_cell_count='NOT_RECOVERED',available_source_matrix_cells=shape[0] if isinstance(shape,list) and len(shape)==2 else 'UNRECORDED',available_source_matrix_genes=shape[1] if isinstance(shape,list) and len(shape)==2 else 'UNRECORDED',qc_retained_total='Not inferable from capped panel; distinguish source release and analysis sample',upstream_qc='Inherited source release; full original QC thresholds not reconstructed for every study',normalization=m.get('normalization',m.get('scale','UNRECORDED_IN_THIS_MANIFEST')),gene_selection=m.get('gene_selection','UNRECORDED_IN_THIS_MANIFEST'),task=m.get('task',''),limits=m.get('limits',''),tissue_celltype_status='Use explicit manifest task/source descriptors; additional exact cell-type metadata not assumed',donor_count=m.get('donor_count',m.get('independent_donor_count','UNRECORDED'))))
        for role,rp in p['roles'].items():
            groups=rp.get('group_values',[]);splitrows.append(dict(dataset=d,role=role,cells=rp.get('rows'),genes=rp.get('genes'),group_label_count=len(groups),group_labels_json=json.dumps(groups,ensure_ascii=False),independent_biological_units='ONLY_WHEN_UNIT_IDENTITY_VERIFIED; group counts are not automatically biological n',conditions_json=json.dumps(rp.get('labels',[]),ensure_ascii=False),sha256=rp.get('sha256','')))
    write('dataset_sources_15.csv',dsrows);write('dataset_splits_and_units.csv',splitrows)
    env=STAGE8/'evidence/remote_snapshots/20261104T162213Z/env_specs';locks=[]
    for p in env.glob('*/requirements-lock.txt'):
        target=OUT/'historical_environment_locks'/p.parent.name/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target);locks.append(dict(environment=p.parent.name,path=target.relative_to(OUT).as_posix(),sha256=sha(p),scope='Historical installation snapshot, not proof of final per-fit exact environment'))
    (OUT/'environment_lock_manifest.json').write_text(json.dumps(locks,indent=2),encoding='utf-8')
    (OUT/'registry_source_manifest.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(models=len(models),information_rows=len(info),dataset_rows=len(dsrows),selected_groups=len(selected),candidate_expression_rows=len(specs),exact_hashes_found=sum(x['exact_source_found'] for x in adapters),adapter_hashes=len(adapters),environment_locks=len(locks))))
if __name__=='__main__':main()
