"""Collect completed native human fits and their measured costs, without refitting."""
import csv
import json
from pathlib import Path

from complete_tcdd_ranges import ROOT, REMOTE, connect


def main():
    client = connect()
    sftp = client.open_sftp()
    sftp.get_channel().settimeout(30)

    def get(relative):
        with sftp.open(REMOTE + '/' + relative, 'rb') as handle:
            return handle.read()

    try:
        state_bytes = get('fergusson_crisp_run_status.json')
        state = json.loads(state_bytes)
        assert state['status'] == 'SCORED' and len(state['completed']) == 9
        assert all(r['status'] == 'PREDICTION_COMPLETE' for r in state['completed'])
        output = ROOT / 'results/fergusson_crisp'
        metadata = output / 'fit_metadata'
        metadata.mkdir(parents=True, exist_ok=True)
        for name in ('summary.json', 'baseline_selection.json', 'celltype_scores.csv', 'donor_scores.csv'):
            (output / name).write_bytes(get('results/fergusson_crisp/' + name))
        summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
        assert summary['model'] == 'CRISP' and summary['native_fits'] == 9
        fields = ('model', 'dataset', 'fold', 'seed', 'backend', 'head_process_wall_seconds',
                  'training_seconds', 'native_optimizer_update_seconds', 'validation_seconds',
                  'cold_encoding_charge_seconds', 'charged_preparation_and_head_seconds',
                  'inference_seconds', 'peak_rss_kib', 'feature_process_peak_rss_kib',
                  'feature_peak_npu_allocated_bytes', 'feature_backend', 'steps', 'epochs', 'stop_reason')
        rows = []
        for result in state['completed']:
            fold, seed = result['fold'], result['seed']
            path = (f'runs/Fergusson2025_CRISP_v1/runs/budget/EVB_Fergusson2025_F{fold}_CRISP/'
                    f'repeat_c0_s{seed}/fit.json')
            content = get(path)
            (metadata / f'fold{fold}_s{seed}.json').write_bytes(content)
            fit = json.loads(content)
            receipt = fit['feature_receipt']
            assert fit['test_expression_loaded'] is False and len(fit['celltype_context']) == 8
            assert receipt['cells_removed'] == 0
            row = dict(fit, fold=fold, head_process_wall_seconds=result['wall_seconds'],
                       feature_process_peak_rss_kib=receipt['peak_rss_kib'],
                       feature_peak_npu_allocated_bytes=receipt['peak_npu_allocated_bytes'],
                       feature_backend=receipt['backend'])
            rows.append({name: row.get(name) for name in fields})
        with (output / 'recorded_costs.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        runtime = ROOT / 'sources/runtime'
        runtime.mkdir(exist_ok=True)
        (runtime / 'fergusson_crisp_run_status.json').write_bytes(state_bytes)
        (runtime / 'fergusson_crisp_pipeline_status.json').write_bytes(get('fergusson_crisp_pipeline_status.json'))
        print(json.dumps(dict(model='CRISP', scored_fits=9, decision=summary['decision'],
                              seed_gains_pct=[r['gain_pct'] for r in summary['seeds']])))
    finally:
        sftp.close()
        client.close()


if __name__ == '__main__':
    main()
