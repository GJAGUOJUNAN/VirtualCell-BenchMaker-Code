"""Read-only model/seed progress without repeating baseline tables or old probes."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    state=json.loads((ROOT/'sources/native_dispatch_status.json').read_text());rows=[]
    for model in state['models']:
        jobs=[r for r in state['jobs'] if r['model']==model];active=[]
        for job in jobs:
            if job['status']!='RUNNING':continue
            files=list(Path(job['work']).glob('runs/budget/*/repeat_c'+str(job['candidate'])+'_s'+str(job['seed'])+'*/status.json'))
            detail=json.loads(files[0].read_text()) if files else {}
            active.append(dict(seed=job['seed'],card=job['card'],stage=detail.get('stage'),step=detail.get('steps',detail.get('step')),epoch=detail.get('epoch'),native_status=detail.get('status')))
        rows.append(dict(model=model,complete=sum(j['status']=='COMPLETE' for j in jobs),pending=sum(j['status']=='PENDING' for j in jobs),running=active,review=sum(j['status']=='REVIEW_REQUIRED' for j in jobs)))
    print(json.dumps(dict(status=state['status'],completed_fits=sum(r['complete'] for r in rows),models=rows)),flush=True)

if __name__=='__main__':main()
