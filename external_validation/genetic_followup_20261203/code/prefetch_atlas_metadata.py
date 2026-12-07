"""Warm missing HDF5 chunk-index pages in parallel, without editing the extraction.

Only immutable source bytes enter the existing cache. A separate temporary cache
and atomic publication avoid interfering with an in-flight extractor request.
No observations are paired or expression values interpreted by this helper.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json,os,time
import h5py,numpy as np,pandas as pd
from atlas_h5_ranges import ROOT,CachedHTTPFile

def main():
    selected=pd.read_csv(ROOT/'protocol/Atlas2026_selected_cells.csv')
    tree=json.loads((ROOT/'sources/atlas_h5ad_tree.json').read_text(encoding='utf-8'));sizes={Path(x['path']).name:x['size'] for x in tree}
    records=[];started=time.time()
    for name,part in selected.groupby('scp_name'):
        downloader=CachedHTTPFile(name+'.h5ad',sizes[name+'.h5ad']);realcache=downloader.cache
        downloader.cache=ROOT/'raw/atlas_parallel_metadata'/name;downloader.cache.mkdir(parents=True,exist_ok=True)
        positions=np.sort(part.row_in_shard.to_numpy(dtype=np.int64));complete=False
        for round_number in range(1,13):
            missing=set();handle=CachedHTTPFile(name+'.h5ad',sizes[name+'.h5ad'])
            def cached(block):
                p=realcache/f'{block:08d}.bin'
                if not p.exists():missing.add(block);raise FileNotFoundError(str(p))
                return p.read_bytes()
            handle.fetch_block=cached
            try:
                with h5py.File(handle,'r') as file:
                    ix=np.unique(np.r_[positions,positions+1]);values=file['X/indptr'][ix];pointers=dict(zip(ix,values));spans=[(int(pointers[i]),int(pointers[i+1])) for i in positions]
                    for key in ['data','indices']:
                        array=file['X/'+key];width=array.chunks[0];chunks={k for a,b in spans for k in range(a//width,(b-1)//width+1)}
                        for k in sorted(chunks):
                            try:array.id.get_chunk_info_by_coord((int(k*width),))
                            except Exception:
                                if not missing:raise
            except Exception:
                if not missing:raise
            if not missing:complete=True;break
            row=dict(shard=name,round=round_number,missing_metadata_pages=len(missing),elapsed_seconds=time.time()-started)
            print(json.dumps(row),flush=True);records.append(row)
            def fetch(block):
                target=realcache/f'{block:08d}.bin'
                if target.exists():return
                data=downloader.fetch_block(block);temp=target.with_suffix('.assistant.part');temp.write_bytes(data);temp.replace(target)
            with ThreadPoolExecutor(max_workers=12) as pool:
                for future in as_completed([pool.submit(fetch,k) for k in missing]):future.result()
        records.append(dict(shard=name,metadata_pages_ready=complete,transferred_bytes=downloader.transferred))
        (ROOT/'sources/atlas_metadata_prefetch_receipt.json').write_text(json.dumps(dict(records=records,elapsed_seconds=time.time()-started),indent=2),encoding='utf-8')
    print(json.dumps(dict(status='METADATA_CACHE_WARMED',records=records)),flush=True)

if __name__=='__main__':main()
