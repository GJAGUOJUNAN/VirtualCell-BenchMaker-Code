"""Read only metadata Parquet columns, retaining the true animal and guide hierarchy."""
from datetime import datetime,timezone
import hashlib,io,json,os,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
if (ROOT/'runtime/analysis_deps').exists():sys.path.insert(0,str(ROOT/'runtime/analysis_deps'))


class HTTPFile(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.position=0;self.bytes_read=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        assert 0<=self.position<=self.size;return self.position
    def read(self,n=-1):
        if n<0:n=self.size-self.position
        end=min(self.size,self.position+n);blocks=[]
        while self.position<end:
            stop=min(end,self.position+4*1024*1024)-1
            for attempt in range(4):
                try:
                    req=urllib.request.Request(self.url,headers={'Range':f'bytes={self.position}-{stop}','Accept-Encoding':'identity'})
                    with urllib.request.urlopen(req,timeout=40) as r:
                        assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {self.position}-{stop}/')
                        data=r.read(stop-self.position+2);assert len(data)==stop-self.position+1
                    break
                except Exception:
                    if attempt==3:raise
                    time.sleep(attempt+1)
            blocks.append(data);self.position=stop+1;self.bytes_read+=len(data)
        return b''.join(blocks)


def main():
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    api=json.loads((ROOT/'sources/atlas_api.json').read_text(encoding='utf-8'));revision=api['sha']
    tree=json.loads((ROOT/'sources/atlas_metadata_tree.json').read_text(encoding='utf-8'));item=next(r for r in tree if r['path']=='metadata/all_obs.parquet')
    url=f'https://huggingface.co/datasets/perturbai/wholebrain_crispr_atlas/resolve/{revision}/metadata/all_obs.parquet'
    path=ROOT/'sources/atlas_coverage_status.json';started=time.time()
    state=dict(status='READING_METADATA_COLUMNS',revision=revision,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
               RNA_expression_read=False,model_training_started=False)
    path.write_text(json.dumps(state,indent=2))
    remote=HTTPFile(url,item['size']);file=pq.ParquetFile(remote)
    names=file.schema_arrow.names;columns=['source','sample_label','batch','scp_name','gene_target','num_guides','predicted_group','passes_qc']
    assert set(columns)<=set(names),names
    counts=None
    for i in range(file.num_row_groups):
        table=file.read_row_group(i,columns=columns,use_threads=False)
        table=table.filter(pc.and_(table['passes_qc'],pc.equal(table['num_guides'],1)))
        summary=table.group_by(['source','sample_label','batch','scp_name','gene_target','predicted_group']).aggregate([('source','count')])
        import pyarrow as pa
        counts=summary if counts is None else pa.concat_tables([counts,summary])
        state.update(row_groups_done=i+1,total_row_groups=file.num_row_groups,transferred_bytes=remote.bytes_read)
        path.write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
    data=counts.to_pandas();data=data.groupby(['source','sample_label','batch','scp_name','gene_target','predicted_group'],as_index=False,dropna=False,observed=True)['source_count'].sum()
    data.to_csv(ROOT/'sources/atlas_animal_target_group_coverage.csv',index=False)
    source=data.groupby('source',as_index=False,observed=True).agg(cells=('source_count','sum'),samples=('sample_label','nunique'),targets=('gene_target','nunique'))
    source.to_csv(ROOT/'sources/atlas_mouse_summary.csv',index=False)
    result=dict(status='METADATA_COVERAGE_READY',revision=revision,source_url=url,source_file_bytes=item['size'],
                transferred_bytes=remote.bytes_read,animals_source_ids=len(source),source_ids=source.source.tolist(),
                selected_cells=int(data.source_count.sum()),scope='passes_qc and exactly1detected guide; no RNA outcomes or model scores used',
                animal_key='source',within_animal_key='sample_label',technical_keys=['batch','scp_name'],
                coverage_sha256=hashlib.sha256((ROOT/'sources/atlas_animal_target_group_coverage.csv').read_bytes()).hexdigest(),
                elapsed_seconds=time.time()-started,RNA_expression_read=False,model_training_started=False)
    (ROOT/'sources/atlas_coverage_receipt.json').write_text(json.dumps(result,indent=2));state.update(result);path.write_text(json.dumps(state,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
