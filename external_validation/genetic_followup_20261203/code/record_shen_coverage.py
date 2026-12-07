"""Collect an eligibility failure as a data result, never as a model failure."""
import csv,hashlib,json
from datetime import datetime,timezone
from common import ROOT,REMOTE,connect

def main():
    client=connect();sftp=client.open_sftp()
    try:
        for name in ['shen_mouse_condition_coverage.csv','shen_QC.csv','shen_duplicate_symbols.json']:
            with sftp.open(REMOTE+'/sources/'+name,'rb') as stream:data=stream.read()
            (ROOT/'sources'/name).write_bytes(data)
    finally:sftp.close();client.close()
    rows=list(csv.DictReader((ROOT/'sources/shen_mouse_condition_coverage.csv').open(encoding='utf-8')))
    result=dict(status='NOT_ADMITTED_INSUFFICIENT_CONTROL_AND_TARGET_COVERAGE',source='GSE274058',
                reason='Original independent-mouse RNA was acquired; single-construct QC does not satisfy the prospectively locked mSafe and target coverage across all five mice.',
                coverage_rows=rows,coverage_sha256=hashlib.sha256((ROOT/'sources/shen_mouse_condition_coverage.csv').read_bytes()).hexdigest(),
                thresholds_relaxed=False,treated_genes_pooled_as_controls=False,model_training_started=False,model_failure=False,
                recorded_utc=datetime.now(timezone.utc).isoformat())
    (ROOT/'sources/Shen2026_eligibility_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
