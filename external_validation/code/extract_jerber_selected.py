"""Fetch only frozen selected CSR rows from the original uncompressed HDF5 chunks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import urllib.error
import threading

import h5py
import numpy as np
from scipy.sparse import csr_matrix, save_npz
from inspect_jerber_ranges import ITEM, PublicRanges, ROOT


def main():
    plan_path = ROOT / "protocol/Jerber2021_selected_rows.json"
    selected = json.loads(plan_path.read_text())
    source_rows = np.array(sorted({row["source_row"] for row in selected}), dtype=int)
    assert len(source_rows) == 2400
    target = ROOT / "raw/Jerber2021/selected_ranges"
    target.mkdir(parents=True, exist_ok=True)
    started = time.time()
    reader = PublicRanges(ITEM["url"], ITEM["bytes"])
    intervals, mappings = [], {}
    with h5py.File(reader, "r") as handle:
        pointers = handle["X/indptr"][:]
        total_genes = len(handle["var"])
        for name in ("indices", "data"):
            dataset = handle["X/"+name]
            if dataset.id.get_create_plist().get_nfilters() != 0:
                raise ValueError("This direct reader requires original unfiltered HDF5 chunks")
            chunk = dataset.chunks[0]
            dtype = dataset.dtype
            chunks = {}
            if hasattr(dataset.id,"chunk_iter"):
                def collect(info):
                    chunks[int(info.chunk_offset[0])//chunk]=int(info.byte_offset)
                dataset.id.chunk_iter(collect)
                print(json.dumps(dict(chunk_layout=name,chunks=len(chunks),elapsed_seconds=time.time()-started)),flush=True)
            for row in source_rows:
                start,stop = int(pointers[row]),int(pointers[row+1])
                pieces = []
                while start < stop:
                    chunk_id = start//chunk
                    if chunk_id not in chunks:
                        info = dataset.id.get_chunk_info_by_coord((chunk_id*chunk,))
                        chunks[chunk_id] = info.byte_offset
                    end = min(stop,(chunk_id+1)*chunk)
                    offset = chunks[chunk_id]+(start-chunk_id*chunk)*dtype.itemsize
                    last = offset+(end-start)*dtype.itemsize
                    pieces.append((offset,last))
                    intervals.append((offset,last))
                    start=end
                mappings[name,int(row)] = dict(dtype=dtype.str, pieces=pieces)
            print(json.dumps(dict(layout_array=name,metadata_requests=reader.requests,metadata_bytes=reader.transferred_bytes,
                                  elapsed_seconds=time.time()-started)),flush=True)
    (ROOT / "sources/Jerber2021_selected_layout.json").write_text(json.dumps(
        dict(mappings={f"{name}:{row}":value for (name,row),value in mappings.items()},
             row_lengths={str(int(row)):int(pointers[row+1]-pointers[row]) for row in source_rows},
             measured_genes=total_genes,selected_rows_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest())))
    # Coalesce nearby ranges without changing which rows enter the analysis.
    groups = []
    for start,end in sorted(intervals):
        if groups and start <= groups[-1][1]+16384 and end-groups[-1][0] <= 1024*1024:
            groups[-1][1] = max(groups[-1][1],end)
        else:
            groups.append([start,end])
    range_plan = dict(source=ITEM, selected_rows_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                      selected_rows=len(source_rows), ranges=groups,
                      requested_bytes=sum(end-start for start,end in groups),
                      whole_source_checksum_verified=False,
                      note="Exact pinned public-file byte ranges. Other file bytes are not claimed downloaded or checksum verified.")
    (ROOT / "sources/Jerber2021_selected_range_plan.json").write_text(json.dumps(range_plan,indent=2))
    print(json.dumps({k:v for k,v in range_plan.items() if k not in ("source","ranges")}),flush=True)

    request_lock=threading.Lock()
    next_request=[0.]
    def fetch(bounds):
        first,last_exclusive = bounds
        path = target / f"{first}_{last_exclusive}.bin"
        if path.exists():
            assert path.stat().st_size == last_exclusive-first
            return bounds,path.read_bytes()
        for attempt in range(4):
            try:
                with request_lock:
                    time.sleep(max(0,next_request[0]-time.monotonic()))
                    next_request[0]=time.monotonic()+1.1
                public="https://zenodo.org/records/4333872/files/all_timepoints_subsampled.h5?download=1"
                req = urllib.request.Request(public,headers={"Range":f"bytes={first}-{last_exclusive-1}",
                                                               "User-Agent":"VirtualCell frozen-row data preparation"})
                with urllib.request.urlopen(req,timeout=45) as response:
                    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last_exclusive-1}/"):
                        raise ValueError("Source returned an unexpected byte range")
                    data=response.read()
                if len(data)!=last_exclusive-first:
                    raise ValueError("Incomplete row range")
                path.write_bytes(data)
                return bounds,data
            except urllib.error.HTTPError as exc:
                if attempt==3: raise
                if exc.code==429:
                    pause=max(60,int(exc.headers.get("Retry-After","60")))
                    with request_lock:
                        next_request[0]=max(next_request[0],time.monotonic()+pause)
                else: time.sleep(2)
            except Exception:
                if attempt==3: raise
                time.sleep(2)
    blocks = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch,bounds) for bounds in groups]
        for number,future in enumerate(as_completed(futures),1):
            bounds,data = future.result()
            blocks[tuple(bounds)] = data
            if number%100==0 or number==len(groups):
                print(json.dumps(dict(completed_ranges=number,total_ranges=len(groups),elapsed_seconds=time.time()-started)),flush=True)
    starts = np.array([bounds[0] for bounds in groups])

    def values(name,row):
        record=mappings[name,row]
        parts=[]
        for first,last in record["pieces"]:
            index=int(np.searchsorted(starts,first,side="right")-1)
            block_first,block_last=groups[index]
            assert block_first<=first<last<=block_last
            raw=blocks[block_first,block_last][first-block_first:last-block_first]
            parts.append(np.frombuffer(raw,dtype=record["dtype"]))
        return np.concatenate(parts)
    data,indices,indptr=[],[],[0]
    for row in source_rows:
        row_values=values("data",int(row))
        row_indices=values("indices",int(row))
        assert len(row_values)==len(row_indices)==int(pointers[row+1]-pointers[row])
        assert np.isfinite(row_values).all() and row_values.min(initial=0)>=0
        assert row_indices.min(initial=0)>=0 and row_indices.max(initial=0)<total_genes
        data.append(row_values)
        indices.append(row_indices)
        indptr.append(indptr[-1]+len(row_values))
    matrix=csr_matrix((np.concatenate(data),np.concatenate(indices),np.array(indptr)),shape=(len(source_rows),total_genes))
    output=ROOT / "raw/Jerber2021/selected_author_expression.npz"
    save_npz(output,matrix)
    np.save(ROOT / "raw/Jerber2021/selected_source_rows.npy",source_rows,allow_pickle=False)
    receipt=dict(matrix_shape=matrix.shape,source_selected_rows=len(source_rows),
                 selected_rows_sha256=range_plan["selected_rows_sha256"],source=ITEM,
                 selected_matrix_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 range_count=len(groups),requested_bytes=range_plan["requested_bytes"],
                 elapsed_seconds=time.time()-started,whole_source_checksum_verified=False,
                 values="Original author-normalized values preserved without further scaling",
                 model_training_or_test_scoring_performed=False)
    (ROOT / "sources/Jerber2021_selected_expression_receipt.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
