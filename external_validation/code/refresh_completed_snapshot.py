"""Refresh external-only manifests from completed results and recorded dispositions."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    scope=read(ROOT/'model_scope.json');by_model={row['model']:row for row in scope}
    now=datetime.now(timezone.utc).isoformat()
    cases=[]
    temporal=read(ROOT/'results/temporal/summary.json')
    cases.append(dict(study='Jerber2021',errors='results/temporal/donor_scores.csv',native_summary='results/temporal/summary.json',
                      units_per_model_seed=12,unit_field='donor',native_fits=15,
                      scope='One external study;12 new test donors in3 held-out pools, observed-stage prediction'))
    for result in temporal['decisions']:
        by_model[result['model']].update(status='SCORED',formal_admission=True,training_started=True,
                                        completed_prediction_fits=3,completed_scored_fits=3,
                                        advantage_rule_passed=all(v>1 for v in result['seed_gains_pct']),
                                        seed_gains_pct=result['seed_gains_pct'],native_gate='Native prediction execution completed',
                                        remaining_gap='None for this fixed external panel; retain original negative result',status_as_of_utc=now)
    for slug in ('tcdd_cpa','tcdd_cellot','tcdd_scvidr','tcdd_scpilot','tcdd_chemcpa','tcdd_prnet','tcdd_cmonge','tcdd_dspin','tcdd_scdiffusion'):
        path=ROOT/'results'/slug/'summary.json'
        if not path.exists():continue
        result=read(path);model=result['model']
        cases.append(dict(study='TCDD2022',errors=f'results/{slug}/mouse_scores.csv',native_summary=f'results/{slug}/summary.json',
                          units_per_model_seed=15,unit_field='mouse',native_fits=9,folds=3,
                          scope='One original study;15 treated test mice,3 shared vehicle references, overlapping CV roles. Source study used in scVIDR development, not developer-blind for scVIDR.'))
        by_model[model].update(status='SCORED',formal_admission=True,training_started=True,
                              candidate_study='TCDD2022',biological_sample_count=18,
                              completed_prediction_fits=9,completed_scored_fits=9,
                              advantage_rule_passed=result['decision']=='PASS',seed_gains_pct=[r['gain_pct'] for r in result['seeds']],
                              native_gate='Native prediction execution completed',remaining_gap='None for this fixed external panel; retain model-specific scope and source-study development exposure',status_as_of_utc=now)
    human=ROOT/'results/fergusson_crisp/summary.json'
    if human.exists():
        result=read(human)
        cases.append(dict(study='Fergusson2025',errors='results/fergusson_crisp/donor_scores.csv',native_summary='results/fergusson_crisp/summary.json',
                          units_per_model_seed=6,unit_field='donor',native_fits=9,folds=3,
                          scope='Six paired human donors, eight celltypes equal within donor, overlapping CV roles. Previous CMonge outcomes known; official scGPT pretraining overlap unknown.'))
        by_model['CRISP'].update(status='SCORED',training_started=True,formal_admission=True,candidate_study='Fergusson2025',
                                biological_sample_count=6,completed_prediction_fits=9,completed_scored_fits=9,
                                advantage_rule_passed=result['decision']=='PASS',seed_gains_pct=[r['gain_pct'] for r in result['seeds']],
                                native_gate='Full original human panels and native512D scGPT on parity-approved Ascend, full native CPU PertAE completed',
                                remaining_gap='None for this fixed external panel; original CMonge outcomes and unknown scGPT pretraining exposure disclosed',status_as_of_utc=now)
    elif (ROOT/'sources/runtime/fergusson_crisp_run_status.json').exists():
        state=read(ROOT/'sources/runtime/fergusson_crisp_run_status.json')
        by_model['CRISP'].update(status=state['status'],training_started=True,formal_admission=True,
                                native_gate='Complete original human panels; native CPU/NPU scGPT parity passed, native PertAE fitting active',
                                completed_prediction_fits=sum(r['status']=='PREDICTION_COMPLETE' for r in state['completed']),
                                remaining_gap='Finish nine native human fits and retain six-donor/eight-celltype scoring hierarchy',status_as_of_utc=now)
    for path in (ROOT/'results/feasibility').glob('*not_run.json'):
        result=read(path)
        for model in result.get('models',[result.get('model')]):
            if model not in by_model:continue
            assert not by_model[model].get('training_started'), 'Never replace a fitted result with a not-run disposition'
            by_model[model].update(status=result.get('disposition','NOT_RUN_INPUT_UNAVAILABLE'),formal_admission=False,
                                  remaining_gap=result.get('missing_input',result.get('reason','See receipt')),
                                  disposition_evidence=str(path.relative_to(ROOT)),closed_this_round=True,status_as_of_utc=now)
    if not (ROOT/'results/tcdd_scpilot/summary.json').exists():
        by_model['scPILOT'].update(status='FORMAL_TRAINING',training_started=True,formal_admission=True,
                                  native_gate='Actual native full EGD gate passed; same observed-dose endpoints',
                                  remaining_gap='Finish nine fits and score with frozen baseline protocol',status_as_of_utc=now)
    for model,slug in [('CMonge','cmonge'),('D-SPIN','dspin'),('scDiffusion','scdiffusion')]:
        active=ROOT/f'sources/runtime/tcdd_{slug}_run_status.json'
        if active.exists() and not (ROOT/f'results/tcdd_{slug}/summary.json').exists():
            state=read(active)
            by_model[model].update(status=state['status'],training_started=True,formal_admission=True,
                                     candidate_study='TCDD2022',biological_sample_count=18,
                                     native_gate='Actual native execution on genuine observed TCDD labels; no invented TF knockout labels',
                                     remaining_gap='Finish nine TCDD fits and score; existing validations remain unchanged',
                                     status_as_of_utc=now)
    (ROOT/'model_scope.json').write_text(json.dumps(scope,indent=2)+'\n',encoding='utf-8')
    fields=list(dict.fromkeys(key for row in scope for key in row))
    with (ROOT/'model_scope.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        writer.writerows({key:json.dumps(value) if isinstance(value,(list,dict)) else value for key,value in row.items()} for row in scope)
    snapshot=dict(version=2,cases=cases,sha256={})
    for case in cases:
        for key in ('errors','native_summary'):
            name=case[key];snapshot['sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    (ROOT/'score_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(scored_models=sum(r['status']=='SCORED' for r in scope),
                          closed_not_run=sum(r.get('closed_this_round',False) for r in scope),
                          running=sum(r['status']=='FORMAL_TRAINING' for r in scope),
                          scored_native_fits=sum(c['native_fits'] for c in cases))))


if __name__=='__main__':main()
