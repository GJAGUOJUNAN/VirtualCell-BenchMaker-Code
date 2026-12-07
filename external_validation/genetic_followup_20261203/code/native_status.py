"""Compact read-only status for the new native queue."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--errors',action='store_true');args=ap.parse_args()
    for name in ['atlas_baselines_ready.json','native_dispatch_status.json']:
        path=ROOT/'sources'/name
        if path.exists():
            data=json.loads(path.read_text());print(json.dumps(dict(file=name,status=data.get('status'),scopes=data.get('scopes'),finished_models=len(data.get('finished',[])),errors=data.get('errors'))),flush=True)
    rows=[]
    for path in sorted((ROOT/'work').glob('*/runs/budget/*/*/status.json')):
        try:data=json.loads(path.read_text())
        except Exception:continue
        row={key:data.get(key) for key in ['model','seed','status','epoch','epochs','step','steps','stage','elapsed_seconds','best_validation_mse','pid','card']}
        row['work']=str(path.relative_to(ROOT));rows.append(row)
        if args.errors and data.get('error'):row['error']=data['error'][-3000:]
    print(json.dumps(dict(native_statuses=rows,completed_fit_files=len(list((ROOT/'work').glob('*/runs/budget/*/repeat*/fit.json'))))),flush=True)
    if args.errors:
        for path in sorted((ROOT/'logs').glob('*.result.json')):
            data=json.loads(path.read_text())
            if data['status']=='REVIEW_REQUIRED':
                log=Path(data['log']);print(json.dumps(dict(result=data,last_log_lines=log.read_text(errors='replace').splitlines()[-12:])),flush=True)

if __name__=='__main__':main()
