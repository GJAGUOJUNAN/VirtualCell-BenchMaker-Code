"""Obtain only prespecified original CSR rows; do not download the hundred-GB donor shards."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import threading
import urllib.request
import urllib.error

import h5py
import numpy as np
from scipy.sparse import csr_matrix, save_npz

from inspect_tcell_metadata import Ranges, ROOT, make_session, exact_range


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selection_path = ROOT / "protocol/Tcell2026_selected_rows.json"
    selection = json.loads(selection_path.read_text())
    cohort = json.loads((ROOT / "protocol/Tcell2026_cohort.json").read_text())
    assert cohort["status"] == "METADATA_COHORT_LOCKED_BEFORE_RNA_OUTCOMES_OR_FITTING"
    source_receipts = json.loads((ROOT / "sources/Tcell2026_metadata_receipt.json").read_text())["shards"]
    output = ROOT / "raw/Tcell2026/selected_counts"
    output.mkdir(parents=True, exist_ok=True)
    receipts = []
    for source in source_receipts:
        donor = source["donor"]
        receipt_path = output / (donor+"_receipt.json")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt["selection_sha256"] == sha(selection_path)
            assert sha(output/(donor+"_counts.npz")) == receipt["counts_sha256"]
            receipts.append(receipt); continue
        started = time.time()
        rows = np.array(sorted(row["source_row"] for row in selection if row["donor"] == donor), dtype=np.int64)
        assert len(rows) == len(set(rows)) == 640
        layout_path = output/(donor+"_layout.json")
        if layout_path.exists():
            layout = json.loads(layout_path.read_text())
            assert layout["selection_sha256"] == sha(selection_path)
        else:
            reader = Ranges(source["url"], source["source_bytes"], source["etag"], block=16*1024)
            mappings, intervals = {}, []
            with h5py.File(reader, "r") as handle:
                needed = np.unique(np.r_[rows, rows+1])
                pointer_values = handle["X/indptr"][needed]
                pointers = {int(index): int(value) for index, value in zip(needed, pointer_values)}
                lengths = {str(int(row)): int(pointers[row+1]-pointers[row]) for row in rows}
                shape = list(handle["X"].attrs["shape"])
                reader.block = 16*1024; reader.cache.clear()
                for name in ("indices", "data"):
                    dataset = handle["X/"+name]
                    assert dataset.id.get_create_plist().get_nfilters() == 0, "Never decode filtered chunks as raw bytes"
                    width, dtype = dataset.chunks[0], dataset.dtype
                    chunks = {}
                    for number, row in enumerate(rows):
                        first, last = int(pointers[row]), int(pointers[row+1])
                        pieces = []
                        while first < last:
                            chunk_id = first//width
                            if chunk_id not in chunks:
                                chunks[chunk_id] = int(dataset.id.get_chunk_info_by_coord((chunk_id*width,)).byte_offset)
                            stop = min(last, (chunk_id+1)*width)
                            start_byte = chunks[chunk_id]+(first-chunk_id*width)*dtype.itemsize
                            end_byte = start_byte+(stop-first)*dtype.itemsize
                            pieces.append([start_byte,end_byte]); intervals.append([start_byte,end_byte]); first=stop
                        mappings[f"{name}:{int(row)}"] = dict(dtype=dtype.str, pieces=pieces)
                        if (number+1)%160 == 0:
                            print(json.dumps(dict(donor=donor, stage="CHUNK_LAYOUT", array=name, rows=number+1,
                                                  seconds=time.time()-started)), flush=True)
            layout = dict(selection_sha256=sha(selection_path), mappings=mappings, intervals=intervals,
                          row_lengths=lengths, shape=list(map(int,shape)), source=source)
            layout_path.write_text(json.dumps(layout))
        groups = []
        for first,last in sorted(layout["intervals"]):
            if groups and first <= groups[-1][1]+16384 and last-groups[-1][0] <= 1024*1024:
                groups[-1][1] = max(groups[-1][1],last)
            else: groups.append([first,last])
        cache = ROOT / "raw/Tcell2026/expression_ranges" / donor
        cache.mkdir(parents=True, exist_ok=True)
        sessions=threading.local()

        def fetch(bounds):
            first,last = bounds
            path = cache/f"{first}_{last}.bin"
            if path.exists():
                data=path.read_bytes(); assert len(data)==last-first
                return tuple(bounds),data
            if not hasattr(sessions,'session'):sessions.session=make_session()
            data=exact_range(sessions.session,source['url'],source['etag'],first,last,source['source_bytes'])
            path.write_bytes(data);return tuple(bounds),data
        blocks={}
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures=[executor.submit(fetch,bounds) for bounds in groups]
            for number,future in enumerate(as_completed(futures),1):
                bounds,data=future.result(); blocks[bounds]=data
                if number%100==0 or number==len(groups):
                    print(json.dumps(dict(donor=donor, stage="EXACT_RNA_RANGES", ranges=number,total=len(groups),
                                          seconds=time.time()-started)),flush=True)
        starts=np.array([first for first,last in groups])

        def values(name,row):
            record=layout["mappings"][f"{name}:{int(row)}"]
            arrays=[]
            for first,last in record["pieces"]:
                index=int(np.searchsorted(starts,first,side="right")-1)
                start,end=groups[index]; assert start<=first<last<=end
                arrays.append(np.frombuffer(blocks[start,end][first-start:last-start],dtype=record["dtype"]))
            return np.concatenate(arrays)
        data,indices,indptr=[],[],[0]
        for row in rows:
            counts=values("data",row);columns=values("indices",row)
            assert len(counts)==len(columns)==layout["row_lengths"][str(int(row))]
            assert np.isfinite(counts).all() and np.all(counts>=0) and np.array_equal(counts,np.rint(counts))
            assert np.all(columns>=0) and np.all(columns<layout["shape"][1])
            data.append(counts);indices.append(columns);indptr.append(indptr[-1]+len(counts))
        matrix=csr_matrix((np.concatenate(data),np.concatenate(indices),np.array(indptr)),shape=(len(rows),layout["shape"][1]))
        path=output/(donor+"_counts.npz");save_npz(path,matrix);np.save(output/(donor+"_source_rows.npy"),rows)
        receipt=dict(donor=donor, selection_sha256=sha(selection_path), counts_sha256=sha(path), shape=list(matrix.shape),
                     source=source, exact_range_count=len(groups), source_bytes_requested=sum(last-first for first,last in groups),
                     values="Original nonnegative integer UMI counts, unchanged", whole_source_downloaded=False,
                     preparation_seconds=time.time()-started, completed_utc=datetime.now(timezone.utc).isoformat())
        receipt_path.write_text(json.dumps(receipt,indent=2));receipts.append(receipt)
        print(json.dumps(receipt),flush=True)
    (ROOT/"sources/Tcell2026_selected_counts_ready.json").write_text(json.dumps(dict(status="SELECTED_RAW_COUNTS_READY",
        independent_donors=4, selected_cells=2560, target_genes=cohort["target_genes"], donors=receipts),indent=2))


if __name__=="__main__": main()
