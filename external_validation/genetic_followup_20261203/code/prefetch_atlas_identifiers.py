"""Parallel byte caching of HDF5 variable-length observation identifiers only."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,struct,time,zlib
from pathlib import Path
import h5py,numpy as np,pandas as pd
from atlas_h5_ranges import ROOT,CachedHTTPFile

def main():
    name='WB8588_2_2';selected=pd.read_csv(ROOT/'protocol/Atlas2026_selected_cells.csv');positions=np.sort(selected[selected.scp_name==name].row_in_shard.to_numpy())
    tree=json.loads((ROOT/'sources/atlas_h5ad_tree.json').read_text(encoding='utf-8'));size=next(x['size'] for x in tree if x['path']=='h5ads/'+name+'.h5ad')
    handle=CachedHTTPFile(name+'.h5ad',size);realcache=handle.cache;downloader=CachedHTTPFile(name+'.h5ad',size)
    downloader.cache=ROOT/'raw/atlas_identifier_download'/name;downloader.cache.mkdir(parents=True,exist_ok=True)
    handle.fetch_block=lambda k:(realcache/f'{k:08d}.bin').read_bytes()
    def fetch(k):
        target=realcache/f'{k:08d}.bin'
        if target.exists():return
        data=downloader.fetch_block(k);temp=target.with_suffix('.identifier.part');temp.write_bytes(data);temp.replace(target)
    def prefetch(blocks):
        missing=[k for k in sorted(set(blocks)) if not (realcache/f'{k:08d}.bin').exists()]
        print(json.dumps(dict(stage='IDENTIFIER_PAGES',missing_blocks=len(missing))),flush=True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            for future in as_completed([pool.submit(fetch,k) for k in missing]):future.result()
    def span(a,n):return range(a//65536,(a+n-1)//65536+1)
    started=time.time();heaps=set()
    with h5py.File(handle,'r') as file:
        ds=file['obs'][file['obs'].attrs['_index']];assert ds.chunks and ds.compression=='gzip' and not ds.shuffle and not ds.fletcher32
        assert ds.id.get_create_plist().get_nfilters()==1
        width=ds.chunks[0];chunks=np.unique(positions//width);blocks=set()
        for k in chunks:
            info=ds.id.get_chunk_info_by_coord((int(k*width),));blocks.update(span(int(info.byte_offset),int(info.size)))
        prefetch(blocks)
        for k in chunks:
            mask,raw=ds.id.read_direct_chunk((int(k*width),));assert mask==0;data=zlib.decompress(raw);assert len(data)==width*16
            for pos in positions[positions//width==k]:
                length,address,index=struct.unpack_from('<IQI',data,int(pos%width)*16);assert 0<length<512 and 0<address<size and index>0;heaps.add(address)
        prefetch(k for address in heaps for k in span(address,16))
        blocks=set()
        for address in heaps:
            handle.seek(address);header=handle.read(16);assert header[:4]==b'GCOL' and header[4]==1
            length=struct.unpack_from('<Q',header,8)[0];assert 4096<=length<=64*1024*1024;blocks.update(span(address,length))
        assert len(blocks)*65536<160*1024*1024
        prefetch(blocks)
        observed=np.array([s.decode() for s in ds[positions]])
        expected=selected[selected.scp_name==name].sort_values('row_in_shard').cell_id.to_numpy();assert np.array_equal(observed,expected)
    receipt=dict(status='ORIGINAL_OBSERVATION_IDENTITIES_VERIFIED',shard=name,cells=len(positions),heap_collections=len(heaps),transferred_bytes=downloader.transferred,elapsed_seconds=time.time()-started,RNA_values_read=False)
    (ROOT/'sources/atlas_identifier_prefetch_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
