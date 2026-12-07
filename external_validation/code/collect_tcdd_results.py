"""Retrieve scored mouse endpoints and actual saved fit metadata without refitting."""
import argparse
import csv
import io
import json
from pathlib import Path
from complete_tcdd_ranges import ROOT, REMOTE, connect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--status', required=True)
    parser.add_argument('--result', required=True)
    args = parser.parse_args()
    client = connect()
    sftp = client.open_sftp(); sftp.get_channel().settimeout(30)
    def get(relative):
        with sftp.open(REMOTE + '/' + relative, 'rb') as handle:
            return handle.read()
    try:
        status_bytes = get(args.status)
        status = json.loads(status_bytes)
        assert status['status']=='SCORED' and len(status['completed'])==9
        output = ROOT / 'results' / args.result
        metadata = output / 'fit_metadata'; metadata.mkdir(parents=True, exist_ok=True)
        for name in ('summary.json','baseline_selection.json','mouse_scores.csv'):
            (output / name).write_bytes(get('results/' + args.result + '/' + name))
        summary = json.loads((output/'summary.json').read_text(encoding='utf-8'))
        assert summary['model']==args.model
        candidate = json.loads((ROOT/'protocol/design.json').read_text(encoding='utf-8'))['inherited_configurations'][args.model]['candidate']
        fits = []
        for fit in status['completed']:
            fold, seed = fit['fold'], fit['seed']
            relative = f"{args.work}/runs/budget/EVC_TCDD2022_F{fold}_{args.model}/repeat_c{candidate}_s{seed}/fit.json"
            content = get(relative)
            (metadata/f'fold{fold}_s{seed}.json').write_bytes(content)
            fits.append(dict(json.loads(content), fold=fold))
        fields = ('dataset','model','fold','seed','backend','card','training_seconds','validation_seconds',
                  'inference_seconds','peak_rss_kib','peak_npu_allocated_bytes','steps',
                  'original_process_wall_seconds','training_budget_cap_seconds','peak_training_rss_kib',
                  'exact_training_steps','last_recorded_training_iteration','recovery_process_peak_rss_kib',
                  'optimizer_updates_during_recovery','unavailable_cost_reason')
        with (output/'recorded_costs.csv').open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
            writer.writerows({name:row.get(name) for name in fields} for row in fits)
        runtime=ROOT/'sources/runtime';runtime.mkdir(exist_ok=True)
        (runtime/Path(args.status).name).write_bytes(status_bytes)
        if 'recovery' in args.status:
            slug={'CellOT':'cellot','chemCPA':'chemcpa','PRnet':'prnet'}[args.model]
            (runtime/f'tcdd_{slug}_original_failed_status.json').write_bytes(get(f'tcdd_{slug}_run_status.json'))
        print(json.dumps(dict(model=args.model,scored_fits=len(fits),decision=summary['decision'],
                              seed_gains_pct=[r['gain_pct'] for r in summary['seeds']])))
    finally:
        sftp.close();client.close()


if __name__=='__main__':main()
