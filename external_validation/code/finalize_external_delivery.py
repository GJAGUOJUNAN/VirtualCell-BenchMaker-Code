"""Record completed external work after the new result payload is verified on GitHub."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
FIGURES = {'EV01': 'external_donor_prediction',
           'EV02': 'external_mouse_prediction_and_cost',
           'EV03': 'external_conditional_generation',
           'EV04': 'external_paired_human_donors'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    scope = read(ROOT / 'model_scope.json')
    scored = [r for r in scope if r['status'] == 'SCORED']
    omitted = [r for r in scope if r.get('closed_this_round')]
    assert len(scope) == len({r['model'] for r in scope}) == 24
    assert len(scored) == 15 and len(omitted) == 9
    assert all(r in scored or r in omitted for r in scope)
    assert all(not r['training_started'] for r in omitted)
    snapshot = read(ROOT / 'score_snapshot.json')
    assert sum(c['native_fits'] for c in snapshot['cases']) == 105
    for name, digest in snapshot['sha256'].items():
        assert sha(ROOT / name) == digest
    runtime = read(ROOT / 'sources/runtime/final_runtime_state.json')
    assert runtime['final_model_status'] == 'SCORED' and runtime['completed_crisp_fits'] == 9
    assert not runtime['active_external_python_scripts']
    sync = read(ROOT / 'sources/github_sync_status.json')
    assert sync['status'] == 'VERIFIED_EXTERNAL_RESULT_PAYLOAD'
    reproduction = read(REPO / 'output/external_validation/summary.json')
    assert reproduction['completed_scored_models'] == 15 and reproduction['scored_native_fits'] == 105
    assert reproduction['models_passing_criterion'] == 5
    outputs = {}
    for number, name in FIGURES.items():
        manifest = read(ROOT / f'figures/{number}_manifest.json')
        base = REPO if number == 'EV04' else ROOT
        for source, digest in manifest['sources'].items():
            assert sha(base / source) == digest
        for suffix in ('pdf', 'svg', 'png'):
            path = ROOT / f'figures/{number}_{name}.{suffix}'
            data = path.read_bytes()
            assert len(data) > 10000
            if suffix == 'pdf':
                assert data.startswith(b'%PDF-')
            elif suffix == 'png':
                assert data.startswith(b'\x89PNG\r\n\x1a\n')
            else:
                assert ET.fromstring(data).tag.endswith('svg')
            outputs[path.relative_to(ROOT).as_posix()] = dict(bytes=len(data), sha256=sha(path))
        assert (ROOT / f'figures/plot_{number.lower()}.py').exists()
    for name in ('研究进展报告_20261203.md', 'MODEL_DISPOSITIONS_20261203.md', 'figures/README.md'):
        assert (ROOT / name).stat().st_size > 1000
    now = datetime.now(timezone.utc).isoformat()
    result = dict(status='COMPLETE', scope='This independent external-validation extension only',
                  closed_utc=now, closeout_date_los_angeles='2026-12-03',
                  models_considered=24, models_scored=15, scored_native_fits=105,
                  numerical_rule_passes=[r['model'] for r in scored if r.get('advantage_rule_passed')],
                  models_closed_not_run=[r['model'] for r in omitted], remaining_native_jobs=0,
                  model_dispositions='model_scope.json',
                  criterion='Each computational seed has biological-unit macro MSE gain >1percent; not statistical significance or universal reliability',
                  earlier_context='Old Fergusson CMonge9fits are context inEV04 only, not included in105newfits',
                  actual_coverage='Temporal prediction, drug/stimulus prediction and observed-condition generation; no completed new genetic-intervention validation',
                  source_studies=['Jerber2021', 'TCDD2022', 'Fergusson2025'],
                  exposure='TCDD used in scVIDR development; earlier Fergusson CMonge outcomes known; official scGPT pretraining overlap unknown',
                  frozen_work='Original546scores, old validation, paused sample-efficiency and seven original figures unchanged. Pending frozen fairness audit is not certified by this closeout.',
                  figures=list(FIGURES), figure_formats=['Python', 'PDF', 'SVG', 'PNG600dpi', 'source_tables'],
                  render_review='figures/README.md',
                  score_snapshot_sha256=sha(ROOT/'score_snapshot.json'),
                  reproduced_summary_sha256=sha(REPO/'output/external_validation/summary.json'),
                  offline_reproduction='python external_validation/reproduce_scores.py',
                  replay_scope='Offline recomputation from archived per-unit errors. Full native training requires original data, repositories/environments, pretrained assets and retained checkpoints.',
                  verified_github_payload=sync['payload_commit'], github_sync_receipt='sources/github_sync_status.json',
                  runtime_receipt='sources/runtime/final_runtime_state.json',
                  recurring_work=(dict(status='DELETED', automation_id='automation-4', receipt='sources/automation_closeout.json')
                                  if (ROOT/'sources/automation_closeout.json').exists() else
                                  dict(status='DELETE_AFTER_DELIVERY', automation_id='automation-4')), artifacts=outputs)
    (ROOT / 'closeout.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status=result['status'], models_scored=15, native_fits=105,
                          closed_not_run=9, figures=4, remaining_native_jobs=0)))


if __name__ == '__main__':
    main()
