"""Immutable-revision HDF5 byte-range cache; no full-atlas download or ID assumptions."""
import io,json,time,urllib.request,threading
import requests
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REVISION='a7c65dc0a64da4bd47cf6ef5f4dec6c7ef745e87'


class CachedHTTPFile(io.RawIOBase):
    def __init__(self,name,size,block_size=65536):
        self.name=name;self.size=size;self.position=0;self.block_size=block_size;self.transferred=0
        self.url=f'https://huggingface.co/datasets/perturbai/wholebrain_crispr_atlas/resolve/{REVISION}/h5ads/{name}'
        self.cache=ROOT/'raw/atlas_h5ad_ranges'/name;self.cache.mkdir(parents=True,exist_ok=True)
        self.thread=threading.local();self.resolved_url=None;self.guard=threading.Lock()
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        assert 0<=self.position<=self.size;return self.position
    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)
    def fetch_block(self,block):
        start=block*self.block_size;stop=min(self.size,start+self.block_size)-1;path=self.cache/f'{block:08d}.bin'
        if path.exists():
            data=path.read_bytes();assert len(data)==stop-start+1;return data
        if not hasattr(self.thread,'session'):self.thread.session=requests.Session()
        for attempt in range(4):
            if getattr(self,'abort_event',None) is not None and self.abort_event.is_set():raise RuntimeError('Another extraction shard failed; cancel queued range requests')
            if path.exists():
                data=path.read_bytes();assert len(data)==stop-start+1;return data
            try:
                # Renew the public CDN redirect after transport errors. Never print
                # signed redirect URLs; reject non-range replies before body read.
                url=self.resolved_url or self.url+f'?range_cache_epoch={int(time.time())}'
                with self.thread.session.get(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},stream=True,timeout=(8,15)) as r:
                    if r.status_code==403:self.resolved_url=None;r.raise_for_status()
                    r.raise_for_status();assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{stop}/')
                    data=r.raw.read(stop-start+2);assert len(data)==stop-start+1;self.resolved_url=r.url
                break
            except Exception:
                self.resolved_url=None;self.thread.session.close();self.thread.session=requests.Session()
                if attempt==3:raise
                time.sleep(attempt+1)
        temp=path.with_suffix('.part');temp.write_bytes(data)
        for publication_attempt in range(8):
            if path.exists():
                assert path.read_bytes()==data,'Immutable source cache collision'
                temp.unlink(missing_ok=True);break
            try:temp.replace(path);break
            except PermissionError:
                if publication_attempt==7:raise
                time.sleep(.05*(publication_attempt+1))
        with self.guard:self.transferred+=len(data)
        return data
    def read(self,n=-1):
        end=self.size if n<0 else min(self.size,self.position+n);parts=[]
        while self.position<end:
            block=self.position//self.block_size;start=block*self.block_size;stop=min(self.size,start+self.block_size)-1
            data=self.fetch_block(block)
            length=min(end-self.position,stop-self.position+1);parts.append(data[self.position-start:self.position-start+length]);self.position+=length
        return b''.join(parts)


def main():
    import h5py
    tree=json.loads((ROOT/'sources/atlas_h5ad_tree.json').read_text(encoding='utf-8'))
    item=next(x for x in tree if x['path']=='h5ads/WB8588_4_1.h5ad')
    handle=CachedHTTPFile('WB8588_4_1.h5ad',item['size'])
    with h5py.File(handle,'r',rdcc_nbytes=16*1024*1024) as file:
        obsindex=file['obs'].attrs['_index'];varindex=file['var'].attrs['_index']
        def strings(ds):return [x.decode() if isinstance(x,bytes) else str(x) for x in ds]
        record=dict(status='H5AD_METADATA_READ',file=item['path'],source_file_bytes=item['size'],shape=[int(x) for x in file['X'].attrs['shape']],
                    encoding=str(file['X'].attrs['encoding-type']),
                    X_datasets={k:dict(shape=list(file['X'][k].shape),dtype=str(file['X'][k].dtype),chunks=file['X'][k].chunks) for k in file['X']},
                    obs_index=str(obsindex),var_index=str(varindex),first_cell=strings(file['obs'][obsindex][:1]),
                    first_genes=strings(file['var'][varindex][:5]),obs_fields=list(file['obs']),var_fields=list(file['var']),
                    transferred_bytes=handle.transferred,revision=REVISION,RNA_values_read=False)
    (ROOT/'sources/atlas_h5ad_access_gate.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record),flush=True)


if __name__=='__main__':main()
