"""Read original four-donor study metadata by exact S3 ranges, without reading RNA outcomes."""
from collections import Counter, OrderedDict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/"


def make_session():
    session=requests.Session()
    session.mount('https://',requests.adapters.HTTPAdapter(pool_connections=4,pool_maxsize=4,max_retries=0))
    return session


def exact_range(session,url,etag,start,stop,size):
    for attempt in range(5):
        try:
            response=session.get(url,headers={'Range':f'bytes={start}-{stop-1}','If-Match':etag,
                                 'User-Agent':'VirtualCell fixed-cohort original-source preparation'},timeout=35)
            if response.status_code in (429,500,502,503,504):
                if attempt==4:response.raise_for_status()
                pause=response.headers.get('Retry-After',str(2**(attempt+1)))
                time.sleep(int(pause) if pause.isdigit() else 60);continue
            if response.status_code!=206:raise ValueError(f'Unexpected source HTTP status{response.status_code}')
            assert response.headers.get('Content-Range')==f'bytes {start}-{stop-1}/{size}'
            assert response.headers.get('ETag','').strip('"')==etag.strip('"')
            data=response.content
            if len(data)!=stop-start:raise requests.ConnectionError('Incomplete exact source range')
            return data
        except requests.RequestException:
            if attempt==4:raise
            time.sleep(2**(attempt+1))


class Ranges(io.RawIOBase):
    def __init__(self, url, size, etag, block=256*1024):
        self.url, self.size, self.etag = url, size, etag
        self.position = 0
        self.block = block
        self.cache = OrderedDict()
        self.disk = ROOT / "raw/Tcell2026/ranges" / hashlib.sha256((url + etag).encode()).hexdigest()[:20]
        self.disk.mkdir(parents=True, exist_ok=True)
        self.network_bytes = 0
        self.requests = 0
        self.session=make_session()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data
        return len(data)

    def read(self, length=-1):
        if length < 0 or length > 32 * 1024 * 1024:
            raise ValueError("Only bounded metadata reads are permitted")
        end = min(self.size, self.position + length)
        chunks = []
        while self.position < end:
            block_id = self.position // self.block
            start, stop = block_id * self.block, min(self.size, (block_id + 1) * self.block)
            if block_id not in self.cache:
                path = self.disk / f"{start}_{stop}.bin"
                if path.exists():
                    value = path.read_bytes()
                else:
                    coarse_start = (start//(256*1024))*(256*1024)
                    coarse_end = min(self.size, coarse_start+256*1024)
                    coarse = self.disk / f"{coarse_start}_{coarse_end}.bin"
                    if self.block < 256*1024 and stop <= coarse_end and coarse.exists():
                        value = coarse.read_bytes()[start-coarse_start:stop-coarse_start]
                        self.cache[block_id] = value
                        if len(self.cache) > 64: self.cache.popitem(last=False)
                        continue
                    value=exact_range(self.session,self.url,self.etag,start,stop,self.size)
                    self.network_bytes += len(value); self.requests += 1
                    path.write_bytes(value)
                assert len(value) == stop - start
                self.cache[block_id] = value
                if len(self.cache) > 64: self.cache.popitem(last=False)
            value = self.cache[block_id]
            relative = self.position - start
            count = min(end-self.position, len(value)-relative)
            assert count > 0
            chunks.append(value[relative:relative+count]); self.position += count
        return b"".join(chunks)


def column(node):
    if isinstance(node, h5py.Group):
        assert "categories" in node and "codes" in node
        categories = node["categories"].asstr()[:]
        return node["codes"][:], categories
    values = node[:]
    if values.dtype.kind in ("S", "O", "U"):
        values = node.asstr()[:]
    categories, codes = np.unique(values, return_inverse=True)
    return codes, categories


def main():
    listing = ET.fromstring((ROOT / "sources/metadata/tcell_s3_listing.xml").read_bytes())
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    items = {row.find("s:Key", ns).text: dict(size=int(row.find("s:Size", ns).text), etag=row.find("s:ETag", ns).text)
             for row in listing.findall("s:Contents", ns)}
    output = ROOT / "raw/Tcell2026/metadata"
    output.mkdir(parents=True, exist_ok=True)
    receipts = []
    for donor in ("D1", "D2", "D3", "D4"):
        receipt_path = output / (donor + "_Rest_receipt.json")
        if receipt_path.exists():
            receipts.append(json.loads(receipt_path.read_text())); continue
        name = f"marson2025_data/{donor}_Rest.assigned_guide.h5ad"
        item = items[name]
        reader = Ranges(BASE + name, item["size"], item["etag"])
        started = time.time()
        arrays, categories = {}, {}
        with h5py.File(reader, "r") as handle:
            obs = handle["obs"]
            print(json.dumps(dict(donor=donor, obs_fields=list(obs), x_kind=type(handle["X"]).__name__,
                                  x_attributes={key: np.asarray(value).tolist() for key, value in handle["X"].attrs.items()})), flush=True)
            for field in ("low_quality", "guide_type", "guide_id", "perturbed_gene_name"):
                arrays[field], categories[field] = column(obs[field])
            gene_codes, gene_categories = column(handle["var/gene_name"])
            genes = [str(gene_categories[code]) if code >= 0 else "" for code in gene_codes]
        lengths = {len(values) for values in arrays.values()}
        assert len(lengths) == 1
        quality = np.array([bool(categories["low_quality"][code]) for code in arrays["low_quality"]])
        valid = ~quality
        gene_counts = Counter(str(categories["perturbed_gene_name"][code])
                              for code in arrays["perturbed_gene_name"][valid] if code >= 0)
        counts = {str(label): int(np.sum(valid & (arrays["guide_type"] == index)))
                  for index, label in enumerate(categories["guide_type"])}
        metadata_path = output / (donor + "_Rest_codes.npz")
        np.savez_compressed(metadata_path, **arrays)
        (output / (donor + "_Rest_categories.json")).write_text(json.dumps(
            {key: np.asarray(values).tolist() for key, values in categories.items()}, indent=2))
        (output / (donor + "_Rest_gene_counts.json")).write_text(json.dumps(gene_counts, sort_keys=True))
        (output / (donor + "_Rest_genes.json")).write_text(json.dumps(genes))
        receipt = dict(donor=donor, condition="Rest", url=reader.url, source_bytes=item["size"], etag=item["etag"],
                       cells=lengths.pop(), high_quality_cells=int(valid.sum()), guide_type_counts=counts,
                       measured_genes=len(genes), metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                       elapsed_seconds=time.time()-started, actual_network_bytes=reader.network_bytes,
                       network_requests=reader.requests, expression_values_read=False, models_run=False,
                       whole_source_downloaded=False, inspected_utc=datetime.now(timezone.utc).isoformat())
        receipt_path.write_text(json.dumps(receipt, indent=2)); receipts.append(receipt)
        print(json.dumps(receipt), flush=True)
    (ROOT / "sources/Tcell2026_metadata_receipt.json").write_text(json.dumps(dict(
        study="ZhuDann2026", doi="10.1016/j.cell.2026.08.002", accession="GSE314342", independent_donors=4,
        author_sample_metadata="sources/metadata/tcell_sample_metadata.csv", shards=receipts,
        admission="Native task, coverage and split still pending; no RNA outcomes or DE effects used for selection"), indent=2))


if __name__ == "__main__":
    main()
