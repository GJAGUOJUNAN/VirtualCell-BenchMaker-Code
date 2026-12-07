"""Extract only frozen cells from original H5AD CSR; verify every identity and RNA total."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import gc,hashlib,json,time,threading
from pathlib import Path
import h5py,numpy as np,pandas as pd
from scipy import sparse
from atlas_h5_ranges import ROOT,CachedHTTPFile,REVISION


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def decode(values):return np.array([x.decode() if isinstance(x,bytes) else str(x) for x in values],dtype=str)


def main():
    # h5py documents cyclic-GC hazards with Python file objects and service
    # threads. Explicit file contexts own closure; defer cyclic collection.
    gc.disable();abort_event=threading.Event();status_lock=threading.Lock()
    selected=pd.read_csv(ROOT/'protocol/Atlas2026_selected_cells.csv')
    protocol=json.loads((ROOT/'protocol/Atlas2026_cohort.json').read_text(encoding='utf-8'));assert protocol['model_training_started'] is False
    tree=json.loads((ROOT/'sources/atlas_h5ad_tree.json').read_text(encoding='utf-8'));sizes={Path(x['path']).name:x['size'] for x in tree}
    output=ROOT/'raw/Atlas2026_selected';output.mkdir(parents=True,exist_ok=True)
    status_path=ROOT/'sources/atlas_count_extraction_status.json'
    state=dict(status='EXTRACTING_LOCKED_ORIGINAL_COUNTS',started_utc=datetime.now(timezone.utc).isoformat(),planned_cells=len(selected),shards=[],model_training_started=False)
    def save():
        with status_lock:
            temp=status_path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(status_path)
    save()
    def worker_actual(name,part):
        receipt_path=output/(name+'_receipt.json')
        if receipt_path.exists():
            saved=json.loads(receipt_path.read_text(encoding='utf-8'));assert sha(output/(name+'_counts.npz'))==saved['counts_sha256'];assert sha(output/(name+'_identity.npz'))==saved['identity_sha256'];return saved
        part=part.sort_values('row_in_shard');positions=part.row_in_shard.to_numpy(dtype=np.int64)
        assert len(np.unique(positions))==len(positions)
        handle=CachedHTTPFile(name+'.h5ad',sizes[name+'.h5ad']);handle.abort_event=abort_event;started=time.time()
        with h5py.File(handle,'r',rdcc_nbytes=64*1024*1024,rdcc_nslots=100003) as file:
            config=file.id.get_mdc_config();config.max_size=128*1024**2;config.min_size=64*1024**2;config.initial_size=64*1024**2;config.set_initial_size=1;file.id.set_mdc_config(config)
            obskey=file['obs'].attrs['_index'];varkey=file['var'].attrs['_index'];observed=decode(file['obs'][obskey][positions])
            assert np.array_equal(observed,part.cell_id.to_numpy()),'Never pair metadata and RNA by assumed global row order'
            symbols=decode(file['var'][varkey][:]);gene_ids=decode(file['var']['gene_ids'][:])
            rna_cols=np.flatnonzero(np.char.startswith(gene_ids,'ENSMUSG'))
            assert len(rna_cols)==19070 and np.array_equal(rna_cols,np.arange(19070))
            pointers=file['X/indptr'];ix=np.unique(np.r_[positions,positions+1]);pointer_values=pointers[ix];pointer_map=dict(zip(ix,pointer_values))
            spans=[(int(pointer_map[i]),int(pointer_map[i+1])) for i in positions]
            blocks=set()
            for array in [file['X/data'],file['X/indices']]:
                chunk=int(array.chunks[0]);chunks={k for start,stop in spans for k in range(start//chunk,(stop-1)//chunk+1)}
                for k in chunks:
                    info=array.id.get_chunk_info_by_coord((k*chunk,));start=int(info.byte_offset);stop=start+int(info.size)-1
                    blocks.update(range(start//handle.block_size,stop//handle.block_size+1))
            progress=ROOT/'sources'/(name+'_extraction.json')
            progress.write_text(json.dumps(dict(stage='PREFETCHING_REQUIRED_CSR_CHUNKS',cells=len(part),blocks=len(blocks),transferred_bytes=handle.transferred)))
            pool=ThreadPoolExecutor(max_workers=6)
            try:
                completed=0;iterator=iter(sorted(blocks));pending={pool.submit(handle.fetch_block,k) for k in [next(iterator,None) for _ in range(12)] if k is not None}
                while pending:
                    from concurrent.futures import wait,FIRST_COMPLETED
                    ready,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in ready:
                        future.result();completed+=1;k=next(iterator,None)
                        if k is not None:pending.add(pool.submit(handle.fetch_block,k))
                    if completed//100!=(completed-len(ready))//100:progress.write_text(json.dumps(dict(stage='PREFETCHING_REQUIRED_CSR_CHUNKS',cells=len(part),blocks=len(blocks),completed=completed,transferred_bytes=handle.transferred)))
            except Exception:
                abort_event.set();pool.shutdown(wait=False,cancel_futures=True);raise
            else:pool.shutdown(wait=True)
            values=[];indices=[];indptr=[0]
            for start,stop in spans:
                columns=file['X/indices'][start:stop];v=file['X/data'][start:stop];keep=columns<19070;v=v[keep];columns=columns[keep]
                assert (v>=0).all() and np.array_equal(v,np.rint(v));values.append(v.astype(np.int32));indices.append(columns.astype(np.int32));indptr.append(indptr[-1]+len(v))
            counts=sparse.csr_matrix((np.concatenate(values),np.concatenate(indices),np.array(indptr,dtype=np.int64)),shape=(len(part),19070))
            # Author RNA UMI totals independently bind each extracted sparse row to its metadata.
            expected=file['obs/num_rna_umi'][positions]
            assert np.array_equal(np.asarray(counts.sum(1)).ravel(),expected),'Raw RNA totals differ from author metadata'
        path=output/(name+'_counts.npz');sparse.save_npz(path,counts)
        np.savez_compressed(output/(name+'_identity.npz'),cell_id=observed,genes=symbols[rna_cols],gene_ids=gene_ids[rna_cols])
        part.to_csv(output/(name+'_cells.csv'),index=False)
        receipt=dict(shard=name,status='VERIFIED_SELECTED_RAW_COUNTS',cells=len(part),genes=19070,revision=REVISION,
                     source_file_bytes=sizes[name+'.h5ad'],transferred_bytes=handle.transferred,counts_sha256=sha(path),
                     identity_sha256=sha(output/(name+'_identity.npz')),each_cell_ID_verified=True,each_RNA_UMI_total_verified=True,
                     original_integer_counts=True,whole_source_file_downloaded=False,elapsed_seconds=time.time()-started)
        receipt_path.write_text(json.dumps(receipt,indent=2),encoding='utf-8');progress.write_text(json.dumps(receipt,indent=2));return receipt
    def worker(name,part):
        try:return worker_actual(name,part)
        except Exception as e:
            state.update(status='EXTRACTION_REVIEW_REQUIRED',failed_shard=name,error=repr(e));save();abort_event.set()
            (ROOT/'sources'/(name+'_extraction_error.json')).write_text(json.dumps(dict(error=repr(e),shard=name,model_training_started=False),indent=2));raise
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for future in as_completed([pool.submit(worker,name,part.copy()) for name,part in selected.groupby('scp_name')]):
                result=future.result();state['shards'].append(result);save();print(json.dumps(result),flush=True)
        assert sum(r['cells'] for r in state['shards'])==len(selected)
        state.update(status='ORIGINAL_SELECTED_COUNTS_READY',completed_utc=datetime.now(timezone.utc).isoformat());save();print(json.dumps(state),flush=True)
    except Exception as e:state.update(status='EXTRACTION_REVIEW_REQUIRED',error=repr(e));save();raise


if __name__=='__main__':main()
