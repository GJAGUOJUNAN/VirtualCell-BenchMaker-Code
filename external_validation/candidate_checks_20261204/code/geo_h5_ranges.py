"""Bounded, Last-Modified-pinned GEO HDF5 access. No full23GB download."""
import io
import json
from pathlib import Path
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[1]


class GEOHTTPFile(io.RawIOBase):
    def __init__(self, url, folder, bound=1024**3, block_size=262144):
        self.url = url
        self.cache = Path(folder)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.position = 0
        self.block_size = block_size
        self.transferred = 0
        self.bound = bound
        self.lock = threading.Lock()
        self.thread = threading.local()
        pin = self.cache / 'source.json'
        if pin.exists():
            record = json.loads(pin.read_text(encoding='utf-8'))
            assert record['url'] == url
            self.size = record['bytes']
            self.modified = record['last_modified']
        else:
            with requests.get(url, headers={'Range':'bytes=0-7','Accept-Encoding':'identity'}, stream=True, timeout=(8,20)) as response:
                response.raise_for_status()
                assert response.status_code == 206, 'Actual byte range support is required'
                assert response.headers['Content-Range'].startswith('bytes 0-7/')
                self.size = int(response.headers['Content-Range'].split('/')[1])
                self.modified = response.headers['Last-Modified']
                assert response.raw.read(9) == b'\x89HDF\r\n\x1a\n'
            pin.write_text(json.dumps(dict(url=url,bytes=self.size,last_modified=self.modified),indent=2),encoding='utf-8')
        expected_path=self.cache.parent/'single_cell_schema.json'
        if expected_path.exists():
            expected=json.loads(expected_path.read_text(encoding='utf-8'))
            assert expected['source_url']==url and expected['bytes']==self.size and expected['last_modified']==self.modified, 'Frozen GEO source changed; do not silently update the panel'

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self, offset, whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        assert 0<=self.position<=self.size
        return self.position
    def readinto(self, buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)
    def fetch_block(self, number):
        start=number*self.block_size;stop=min(self.size,start+self.block_size)-1
        path=self.cache/f'{number:08d}.bin'
        if path.exists():
            payload=path.read_bytes();assert len(payload)==stop-start+1;return payload
        with self.lock:
            assert self.transferred+stop-start+1<=self.bound, 'Bounded source inspection exceeded1GiB; leave for review'
        if not hasattr(self.thread,'session'):self.thread.session=requests.Session()
        for attempt in range(3):
            try:
                headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity','If-Range':self.modified}
                with self.thread.session.get(self.url,headers=headers,stream=True,timeout=(8,20)) as response:
                    response.raise_for_status();assert response.status_code==206
                    assert response.headers['Content-Range']==f'bytes {start}-{stop}/{self.size}'
                    assert response.headers['Last-Modified']==self.modified, 'Source changed during extraction'
                    payload=response.raw.read(stop-start+2);assert len(payload)==stop-start+1
                break
            except Exception:
                self.thread.session.close();self.thread.session=requests.Session()
                if attempt==2:raise
                time.sleep(attempt+1)
        with self.lock:
            if path.exists():assert path.read_bytes()==payload
            else:
                temp=path.with_suffix('.part');temp.write_bytes(payload);temp.replace(path);self.transferred+=len(payload)
        return payload
    def read(self, n=-1):
        end=self.size if n<0 else min(self.size,self.position+n);parts=[]
        while self.position<end:
            block=self.position//self.block_size;offset=self.position%self.block_size
            payload=self.fetch_block(block);length=min(end-self.position,len(payload)-offset)
            parts.append(payload[offset:offset+length]);self.position+=length
        return b''.join(parts)


def main():
    import h5py
    folder=ROOT/'sources/GSE306429'
    url='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE306nnn/GSE306429/suppl/GSE306429_combined_demuxed.h5ad'
    handle=GEOHTTPFile(url,folder/'h5_ranges')
    with h5py.File(handle,'r',rdcc_nbytes=32*1024**2) as file:
        record=dict(status='SINGLE_CELL_H5AD_SCHEMA_VERIFIED',source_url=url,bytes=handle.size,last_modified=handle.modified,
                    X_encoding=str(file['X'].attrs.get('encoding-type')),X_shape=list(map(int,file['X'].attrs.get('shape',file['X'].shape if isinstance(file['X'],h5py.Dataset) else []))),
                    obs_columns=list(file['obs']),var_columns=list(file['var']),layers=list(file['layers']),
                    transferred_bytes=handle.transferred,model_training_started=False)
    (folder/'single_cell_schema.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
