"""Bounded original-source range download; preserve segment caches and verify archives."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
FILES=[('GSM8442771','B1_1'),('GSM8442772','B1_2'),('GSM8442773','B2_1'),('GSM8442774','B2_2'),('GSM8442775','B3_1')]
BLOCK=4*1024*1024


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def request(url,start,end,etag=None):
    headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity','User-Agent':'VirtualCell-BenchMaker/public-source'}
    if etag:headers['If-Match']=etag
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=35) as response:
        cr=response.headers.get('Content-Range','');assert response.status==206 and cr.startswith(f'bytes {start}-{end}/'),cr
        data=response.read(end-start+2);assert len(data)==end-start+1
        return data,dict(response.headers)


def main():
    dest=ROOT/'raw/Shen2026';dest.mkdir(parents=True,exist_ok=True)
    (ROOT/'sources').mkdir(exist_ok=True)
    state=dict(status='DOWNLOADING_ORIGINAL_RNA',started_utc=datetime.now(timezone.utc).isoformat(),files={},completed_segments=0,
               model_training_started=False,test_expression_outcomes_used=False)
    status=ROOT/'sources/shen_download_status.json'
    def save():status.write_text(json.dumps(state,indent=2))
    tasks=[]
    for gsm,mouse in FILES:
        name=f'{gsm}_{mouse}_filtered_feature_bc_matrix.tar.gz'
        url=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8442nnn/{gsm}/suppl/{name}'
        data,headers=request(url,0,0);total=int(headers['Content-Range'].split('/')[-1]);etag=headers.get('ETag')
        folder=dest/(name+'.segments');folder.mkdir(exist_ok=True)
        state['files'][mouse]=dict(gsm=gsm,file=name,url=url,total_bytes=total,etag=etag,status='DOWNLOADING')
        for i in range(math.ceil(total/BLOCK)):
            start=i*BLOCK;end=min(total,start+BLOCK)-1;path=folder/f'{i:05d}.bin'
            if not path.exists() or path.stat().st_size!=end-start+1:tasks.append((mouse,url,etag,start,end,path))
    save()
    def part(task):
        mouse,url,etag,start,end,path=task
        for attempt in range(4):
            try:
                data,_=request(url,start,end,etag);temp=path.with_suffix('.part');temp.write_bytes(data);temp.replace(path)
                return dict(mouse=mouse,start=start,bytes=len(data))
            except Exception:
                if attempt==3:raise
                time.sleep(attempt+1)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for future in as_completed([pool.submit(part,t) for t in tasks]):
                result=future.result();state['completed_segments']+=1;save()
                if state['completed_segments']%10==0:print(json.dumps(dict(completed_segments=state['completed_segments'],total=len(tasks))),flush=True)
        for mouse,record in state['files'].items():
            path=dest/record['file'];segments=dest/(record['file']+'.segments')
            with path.open('wb') as target:
                for part_path in sorted(segments.glob('*.bin')):target.write(part_path.read_bytes())
            assert path.stat().st_size==record['total_bytes']
            with tarfile.open(path,'r:gz') as archive:
                members=[dict(name=m.name,bytes=m.size) for m in archive.getmembers() if m.isfile()]
                # Read every member to verify the complete gzip stream, not just its index.
                for member in archive.getmembers():
                    if member.isfile():
                        handle=archive.extractfile(member)
                        while handle.read(4*1024*1024):pass
            record.update(status='VERIFIED_ARCHIVE',sha256=sha(path),members=members)
            save()
        state.update(status='ORIGINAL_RNA_ARCHIVES_READY',completed_utc=datetime.now(timezone.utc).isoformat());save()
    except Exception as e:
        state.update(status='SOURCE_ACCESS_REVIEW_REQUIRED',error=repr(e));save();raise
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()
