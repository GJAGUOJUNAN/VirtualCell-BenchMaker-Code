"""Coalesce adjacent required source byte blocks; publish exact immutable bytes.

This helper closes HDF5 before network threads start. It never constructs RNA
observations or alters the frozen cell/animal selection.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,threading,time
from pathlib import Path
import h5py,numpy as np,pandas as pd,requests
from atlas_h5_ranges import ROOT,CachedHTTPFile

def main():
    name='WB8588_2_2';tree=json.loads((ROOT/'sources/atlas_h5ad_tree.json').read_text(encoding='utf-8'));size=next(x['size'] for x in tree if x['path']=='h5ads/'+name+'.h5ad')
    selected=pd.read_csv(ROOT/'protocol/Atlas2026_selected_cells.csv');part=selected[selected.scp_name==name].sort_values('row_in_shard');positions=part.row_in_shard.to_numpy()
    handle=CachedHTTPFile(name+'.h5ad',size);cache=handle.cache;handle.fetch_block=lambda k:(cache/f'{k:08d}.bin').read_bytes();blocks=set();started=time.time()
    with h5py.File(handle,'r') as file:
        config=file.id.get_mdc_config();config.max_size=128*1024**2;config.min_size=64*1024**2;config.initial_size=64*1024**2;config.set_initial_size=1;file.id.set_mdc_config(config)
        observed=np.array([s.decode() for s in file['obs'][file['obs'].attrs['_index']][positions]]);assert np.array_equal(observed,part.cell_id.to_numpy())
        ix=np.unique(np.r_[positions,positions+1]);pointer=dict(zip(ix,file['X/indptr'][ix]));spans=[(int(pointer[i]),int(pointer[i+1])) for i in positions]
        for key in ['data','indices']:
            array=file['X/'+key];width=array.chunks[0]
            for k in sorted({k for a,b in spans for k in range(a//width,(b-1)//width+1)}):
                info=array.id.get_chunk_info_by_coord((int(k*width),));blocks.update(range(info.byte_offset//65536,(info.byte_offset+info.size-1)//65536+1))
    missing=[k for k in sorted(blocks) if not (cache/f'{k:08d}.bin').exists()];runs=[]
    for k in missing:
        if runs and k==runs[-1][-1]+1 and len(runs[-1])<32:runs[-1].append(k)
        else:runs.append([k])
    print(json.dumps(dict(stage='COALESCED_REQUIRED_RANGES',missing_blocks=len(missing),requests=len(runs))),flush=True)
    local=threading.local();results=[]
    def fetch(run):
        if all((cache/f'{k:08d}.bin').exists() for k in run):return dict(blocks=len(run),transferred=0)
        start=run[0]*65536;stop=min(size,(run[-1]+1)*65536)-1
        if not hasattr(local,'session'):local.session=requests.Session();local.url=None
        for attempt in range(3):
            try:
                with local.session.get(local.url or handle.url+f'?coalesced_epoch={int(time.time())}',headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},stream=True,timeout=(8,15)) as r:
                    r.raise_for_status();assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{stop}/');data=r.raw.read(stop-start+2);assert len(data)==stop-start+1;local.url=r.url
                for k in run:
                    target=cache/f'{k:08d}.bin';payload=data[(k-run[0])*65536:(k-run[0]+1)*65536]
                    if not target.exists():temp=target.with_suffix('.contiguous.part');temp.write_bytes(payload);temp.replace(target)
                return dict(blocks=len(run),transferred=len(data))
            except Exception as e:
                local.session.close();local.session=requests.Session();local.url=None
                if attempt==2:return dict(blocks=len(run),error=type(e).__name__)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch,run) for run in runs]):
            results.append(future.result())
            if len(results)%100==0:print(json.dumps(dict(completed_requests=len(results),planned_requests=len(runs))),flush=True)
    receipt=dict(status='CONTIGUOUS_RANGE_ASSIST_FINISHED',shard=name,requests=len(runs),planned_blocks=len(missing),transferred_bytes=sum(r.get('transferred',0) for r in results),failed_ranges=sum('error' in r for r in results),elapsed_seconds=time.time()-started,source_RNA_values_interpreted=False)
    (ROOT/'sources/atlas_contiguous_range_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
