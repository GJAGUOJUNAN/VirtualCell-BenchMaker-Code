"""Bounded official-source downloads for input feasibility, never model fitting."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
JOBS = [
    ('GSE147247', 'counts.tar', 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE147nnn/GSE147247/suppl/GSE147247_RAW.tar', 80_000_000),
    ('GSE142465', 'processed.tar', 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142465/suppl/GSE142465_RAW.tar', 50_000_000),
    ('GSE306429', 'combined_pseudobulk.h5ad', 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE306nnn/GSE306429/suppl/GSE306429_combined_pseudobulk.h5ad', 150_000_000),
    ('GSE147247', 'paper.xml', 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8327186/fullTextXML', 5_000_000),
]


def fetch(job):
    acc, name, url, bound = job
    folder = ROOT / 'sources' / acc
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    receipt_path = target.with_suffix(target.suffix + '.source.json')
    expected = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else None
    if not target.exists():
        partial = target.with_suffix(target.suffix + '.part')
        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=(8, 25)) as response:
                    response.raise_for_status()
                    size = 0
                    with partial.open('wb') as output:
                        for chunk in response.iter_content(262144):
                            size += len(chunk)
                            if size > bound:
                                raise ValueError('Predeclared metadata/input inspection size bound')
                            output.write(chunk)
                partial.replace(target)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    record = dict(accession=acc, file=name, url=url, bytes=target.stat().st_size,
                  sha256=hashlib.file_digest(target.open('rb'), 'sha256').hexdigest(),
                  accessed_utc=datetime.now(timezone.utc).isoformat(),
                  purpose='Input metadata/schema inspection; no model training')
    if expected is not None:
        assert expected['url']==url and expected['sha256']==record['sha256'] and expected['bytes']==record['bytes'], 'Frozen source differs; preserve original receipt and stop'
        return expected
    receipt_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(fetch, job) for job in JOBS]):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as error:
                print(json.dumps(dict(status='DOWNLOAD_FAILED', error=str(error))), flush=True)
