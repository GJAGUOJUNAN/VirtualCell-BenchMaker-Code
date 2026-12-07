"""Compact read-only progress for the explicitly authorized follow-up."""
import json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    for name in ['shen_download_status.json','atlas_coverage_status.json']:
        path=ROOT/'sources'/name
        if not path.exists():continue
        row=json.loads(path.read_text())
        keep={k:row[k] for k in ['status','completed_segments','row_groups_done','total_row_groups','transferred_bytes','error'] if k in row}
        if 'files' in row:keep['files']={k:{a:v.get(a) for a in ['status','total_bytes','sha256','members'] if v.get(a) is not None} for k,v in row['files'].items()}
        print(json.dumps(dict(source=name,**keep)),flush=True)
    for name in ['shen_download.log','atlas_metadata.log']:
        path=ROOT/'logs'/name
        if path.exists():
            with path.open('rb') as f:f.seek(max(0,path.stat().st_size-1300));tail=f.read().decode(errors='replace')
            print(json.dumps(dict(log=name,tail=tail)),flush=True)

if __name__=='__main__':main()
