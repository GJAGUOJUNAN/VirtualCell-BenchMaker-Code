"""Fetch HDF5 v1 chunk-index nodes in parallel, never their RNA chunk children.

The source sparse component arrays are rank one, hence their on-disk v1 chunk
keys have two uint32 fields and two uint64 offsets (including the byte axis).
Every followed node must have TREE/type1 and its expected decreasing level.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,struct,time
from pathlib import Path
from atlas_h5_ranges import ROOT,CachedHTTPFile

def main():
    tree=json.loads((ROOT/'sources/atlas_h5ad_tree.json').read_text(encoding='utf-8'));sizes={Path(x['path']).name:x['size'] for x in tree}
    receipt=[];started=time.time()
    for name in ['WB8588_2_1','WB8588_2_2','WB8588_2_3']:
        downloader=CachedHTTPFile(name+'.h5ad',sizes[name+'.h5ad']);realcache=downloader.cache
        downloader.cache=ROOT/'raw/atlas_btree_download'/name;downloader.cache.mkdir(parents=True,exist_ok=True)
        queue={};done=set();missing=set()
        for path in realcache.glob('*.bin'):
            b=path.read_bytes();start=0
            while True:
                i=b.find(b'TREE',start)
                if i<0:break
                start=i+4
                if i+64<len(b) and b[i+4]==1 and 0<b[i+5]<4 and 0<struct.unpack_from('<H',b,i+6)[0]<=64 and b[i+40:i+48]==bytes(8):
                    queue[int(path.stem)*65536+i]=b[i+5]
        roots=len(queue)
        def read(address,length):
            chunks=[]
            for k in range(address//65536,(address+length-1)//65536+1):
                p=realcache/f'{k:08d}.bin'
                if not p.exists():missing.add(k);return None
                chunks.append(p.read_bytes())
            return b''.join(chunks)[address%65536:address%65536+length]
        def fetch(k):
            target=realcache/f'{k:08d}.bin'
            if target.exists():return
            data=downloader.fetch_block(k);temp=target.with_suffix('.btree.part');temp.write_bytes(data);temp.replace(target)
        for round_number in range(1,9):
            missing.clear();changed=True
            while changed:
                changed=False
                for address,level in list(queue.items()):
                    if address in done:continue
                    b=read(address,24)
                    if b is None:continue
                    assert b[:4]==b'TREE' and b[4]==1 and b[5]==level,(name,address,b[:8])
                    entries=struct.unpack_from('<H',b,6)[0];assert 0<entries<=64
                    b=read(address,24+entries*32+24)
                    if b is None:continue
                    # Zero byte-axis offsets distinguish these rank-one chunk keys.
                    if not all(b[24+j*32+16:24+j*32+24]==bytes(8) for j in range(entries)):
                        # A cached unrelated higher-rank chunk tree is not one of
                        # the sparse rank-one component indexes; do not follow it.
                        done.add(address);changed=True;continue
                    if level:
                        for j in range(entries):
                            child=struct.unpack_from('<Q',b,24+j*32+24)[0];assert 0<child<downloader.size
                            assert queue.get(child,level-1)==level-1
                            queue[child]=level-1
                    done.add(address);changed=True
            row=dict(shard=name,round=round_number,known_nodes=len(queue),parsed_nodes=len(done),missing_blocks=len(missing));print(json.dumps(row),flush=True)
            if not missing:break
            assert len(missing)<10000,'Metadata bound; never fetch an entire expression matrix'
            with ThreadPoolExecutor(max_workers=12) as pool:
                for future in as_completed([pool.submit(fetch,k) for k in sorted(missing)]):future.result()
        receipt.append(dict(shard=name,initial_internal_nodes=roots,known_nodes=len(queue),parsed_nodes=len(done),source_bytes_transferred=downloader.transferred,RNA_values_interpreted=False))
        (ROOT/'sources/atlas_btree_prefetch_receipt.json').write_text(json.dumps(dict(records=receipt,elapsed_seconds=time.time()-started),indent=2),encoding='utf-8')
    print(json.dumps(dict(status='CHUNK_INDEX_CACHE_WARMED',records=receipt)),flush=True)

if __name__=='__main__':main()
