"""Read the isolated CRISP queue state; never launch, alter or score a fit."""
from datetime import datetime, timezone
import json
from complete_tcdd_ranges import ROOT, REMOTE, connect


def main():
    client = connect()
    sftp = client.open_sftp()
    sftp.get_channel().settimeout(30)
    output = ROOT / 'sources/runtime'
    output.mkdir(exist_ok=True)

    def get(relative):
        try:
            with sftp.open(REMOTE + '/' + relative, 'rb') as handle:
                return handle.read()
        except FileNotFoundError:
            return None

    try:
        states = {}
        for name in ('fergusson_crisp_run_status.json', 'fergusson_crisp_pipeline_status.json'):
            content = get(name)
            if content is not None:
                (output / name).write_bytes(content)
                states[name] = json.loads(content)
        fits = []
        for seed in (11017, 22039, 33071):
            for fold in range(3):
                directory = f'runs/Fergusson2025_CRISP_v1/runs/budget/EVB_Fergusson2025_F{fold}_CRISP/repeat_c0_s{seed}'
                content = get(directory + '/status.json')
                if content is None:
                    continue
                row = json.loads(content)
                fits.append(dict(fold=fold, seed=seed, pid=row['pid'], status=row['status'],
                                 stage=row.get('stage'), epoch=row.get('epoch'), steps=row.get('steps'),
                                 error=row.get('error')))
        receipt = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
                       run_status=states.get('fergusson_crisp_run_status.json', {}).get('status'),
                       complete=len(states.get('fergusson_crisp_run_status.json', {}).get('completed', [])),
                       fits=fits, test_scores_read=False, mutations_on_server=False)
        (output / 'crisp_fit_progress.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(receipt))
    finally:
        sftp.close()
        client.close()


if __name__ == '__main__':
    main()
