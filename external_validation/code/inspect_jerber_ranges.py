"""Inspect public HDF5 metadata by verified HTTP ranges; do not read expression outcomes."""
import collections
import io
import json
from pathlib import Path
import urllib.request
import urllib.error
import time

import h5py
import numpy as np

ROOT = Path("/data/gja/virtual_cell_external_validation_20261203")
ITEM = next(row for row in json.loads((ROOT / "sources/download_plan.json").read_text())["files"]
            if row["study"] == "Jerber2021")


class PublicRanges(io.RawIOBase):
    def __init__(self, url, size, block=16*1024):
        self.url, self.size, self.block = url, size, block
        self.position = 0
        self.cache = collections.OrderedDict()
        self.requests = 0
        self.transferred_bytes = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.size, self.position+length)
        pieces = []
        while self.position < end:
            block_id = self.position // self.block
            if block_id not in self.cache:
                start = block_id * self.block
                stop = min(self.size, start+self.block)-1
                disk = ROOT / "raw/Jerber2021/hdf_metadata_ranges" / f"{start}_{stop+1}.bin"
                full = ROOT / ITEM["path"]
                segment_id, segment_offset = divmod(start,4*1024*1024)
                segment = full.parent / (full.name+".segments") / f"{segment_id:06d}.bin"
                if full.exists():
                    with full.open("rb") as handle:
                        handle.seek(start)
                        data = handle.read(stop-start+1)
                elif segment.exists() and segment_offset+stop-start+1 <= segment.stat().st_size:
                    with segment.open("rb") as handle:
                        handle.seek(segment_offset)
                        data = handle.read(stop-start+1)
                elif disk.exists():
                    data=disk.read_bytes()
                else:
                    coarse_start=(start//(128*1024))*(128*1024)
                    coarse_stop=min(self.size,coarse_start+128*1024)
                    coarse=ROOT / "raw/Jerber2021/hdf_metadata_ranges" / f"{coarse_start}_{coarse_stop}.bin"
                    if coarse.exists() and stop<coarse_stop:
                        data=coarse.read_bytes()[start-coarse_start:stop-coarse_start+1]
                        self.cache[block_id]=data
                        if len(self.cache)>64:self.cache.popitem(last=False)
                        continue
                    public = "https://zenodo.org/records/4333872/files/all_timepoints_subsampled.h5?download=1"
                    req = urllib.request.Request(public, headers={"Range":f"bytes={start}-{stop}",
                                                                  "User-Agent":"VirtualCell source metadata inspection"})
                    for attempt in range(5):
                        try:
                            with urllib.request.urlopen(req, timeout=40) as response:
                                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{stop}/"):
                                    raise ValueError("Server did not honor the exact byte range")
                                data = response.read()
                            break
                        except urllib.error.HTTPError as exc:
                            if exc.code not in {429,500,502,503,504} or attempt==4: raise
                            pause=exc.headers.get("Retry-After", "60" if exc.code==429 else str(2**(attempt+1)))
                            time.sleep(max(1,int(pause) if pause.isdigit() else 60))
                        except (TimeoutError,urllib.error.URLError):
                            if attempt==4:raise
                            time.sleep(2**(attempt+1))
                    disk.parent.mkdir(parents=True,exist_ok=True)
                    disk.write_bytes(data)
                if len(data) != stop-start+1:
                    raise ValueError("Incomplete byte range")
                self.cache[block_id] = data
                self.requests += 1
                self.transferred_bytes += len(data)
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            chunk = self.cache[block_id]
            relative = self.position - block_id*self.block
            take = min(end-self.position, len(chunk)-relative)
            pieces.append(chunk[relative:relative+take])
            self.position += take
        return b"".join(pieces)


def describe(node):
    if isinstance(node, h5py.Dataset):
        return dict(shape=node.shape, dtype=str(node.dtype), chunks=node.chunks, compression=node.compression)
    return {key:describe(value) for key,value in node.items()}


def main():
    reader = PublicRanges(ITEM["url"], ITEM["bytes"])
    with h5py.File(reader, "r") as handle:
        result = dict(source=ITEM, container=describe(handle),
                      scope="Container and categorical metadata only; expression values not read")
    result.update(range_requests=reader.requests, transferred_bytes=reader.transferred_bytes,
                  whole_source_checksum_verified=False)
    (ROOT / "sources/Jerber2021_container.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
