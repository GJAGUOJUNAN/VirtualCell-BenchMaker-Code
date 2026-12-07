"""Overlay current follow-up on historical24model dispositions without editing them."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    with (ROOT.parent/'model_scope.csv').open(encoding='utf-8-sig',newline='') as f:original=list(csv.DictReader(f))
    with (ROOT/'results/fit_scores.csv').open(encoding='utf-8',newline='') as f:fits=list(csv.DictReader(f))
    by_model={}
    for row in fits:by_model.setdefault(row['model'],[]).append(row)
    rows=[]
    for old in original:
        model=old['model'];new=by_model.get(model,[]);prior=int(old.get('completed_scored_fits') or 0)
        if new:
            n=len(new);status='COMPLETE_SCORED' if n==3 else 'IN_PROGRESS_PARTIAL_SCORES';study='Shi2026 / Whole-brain CRISPR Atlas';reason=''
            passed=n==3 and min(float(r['gain_percent']) for r in new)>1
        elif model=='CellOracle':
            n=0;status='NOT_SUPPORTED_ON_FROZEN_TF3_PANEL';study='Shi2026 / Whole-brain CRISPR Atlas';reason='Native learned GRN rejected Lhx3 because regulatory connections were insufficient; original three-TF task retained as missing.';passed=None
        elif prior:
            n=prior;status='COMPLETE_SCORED';study=old.get('candidate_study','');reason=''
            passed=str(old.get('advantage_rule_passed','')).lower()=='true'
        else:
            n=0;status=old['status'];study=old.get('candidate_study','');reason=old.get('remaining_gap','');passed=None
        rows.append(dict(track=old['track'],model=model,study=study,external_status=status,scored_native_fits=n,completed_external_scoring=status=='COMPLETE_SCORED',
                         three_seed_advantage_rule_passed=passed,remaining_gap=reason,source_round='Genetic20261203' if new or model=='CellOracle' else 'PreviousFrozenExternalRound'))
    assert len(rows)==24 and len({r['model'] for r in rows})==24
    summary=dict(total_models_considered=24,models_with_complete_external_scoring=sum(r['completed_external_scoring'] for r in rows),
                 models_in_progress=[r['model'] for r in rows if r['external_status']=='IN_PROGRESS_PARTIAL_SCORES'],
                 models_with_unmet_native_or_data_requirements=[r['model'] for r in rows if not r['completed_external_scoring'] and r['external_status']!='IN_PROGRESS_PARTIAL_SCORES'],
                 completed_native_fit_scores=sum(r['scored_native_fits'] for r in rows),
                 models_meeting_numeric_advantage_rule=[r['model'] for r in rows if r['three_seed_advantage_rule_passed']],
                 historical_546_snapshot_modified=False,historical_105_external_scores_modified=False,
                 interpretation='Evaluation completion, native applicability and advantage over the strong baseline are separate statuses. Different native tasks/studies are not an absolute-MSE ranking.')
    out=ROOT/'results';out.mkdir(exist_ok=True)
    with (out/'all24_model_coverage.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'all24_coverage_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
