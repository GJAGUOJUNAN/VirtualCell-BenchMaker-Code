"""Save authoritative source metadata and file inventories before RNA outcomes are used."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT/'sources'
    output.mkdir(parents=True, exist_ok=True)
    urls = {
        'GSE274058_family.soft.gz': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE274nnn/GSE274058/soft/GSE274058_family.soft.gz',
        'GSE274058_suppl.html': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE274nnn/GSE274058/suppl/',
        'atlas_api.json': 'https://huggingface.co/api/datasets/perturbai/wholebrain_crispr_atlas',
        'atlas_metadata_tree.json': 'https://huggingface.co/api/datasets/perturbai/wholebrain_crispr_atlas/tree/main/metadata',
        'spatialperturbseq_tree.json': 'https://api.github.com/repos/kimberle9/spatialperturbseq/git/trees/master?recursive=1',
    }
    def fetch(item):
        name, url = item
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'VirtualCell-BenchMaker/source-metadata'})
            with urllib.request.urlopen(req, timeout=25) as response:
                data = response.read(4000000)
            (output/name).write_bytes(data)
            detail = None
            if name.endswith('.soft.gz'):
                lines = gzip.decompress(data).decode('utf-8').splitlines()
                detail = [s for s in lines if s.startswith(('!Series_title', '!Series_overall_design',
                            '!Series_supplementary_file', '^SAMPLE', '!Sample_title', '!Sample_supplementary_file'))]
            elif name == 'spatialperturbseq_tree.json':
                detail = [r['path'] for r in json.loads(data)['tree'] if r['type']=='blob']
            elif name == 'atlas_metadata_tree.json':
                detail = [dict(path=r['path'],size=r.get('size')) for r in json.loads(data)]
            elif name == 'atlas_api.json':
                obj = json.loads(data); detail = {k:obj.get(k) for k in ['sha','gated','private']}
            else:
                detail = data.decode('utf-8')[-3000:]
            return name, dict(url=url, status='METADATA_READ', bytes=len(data),
                              sha256=hashlib.sha256(data).hexdigest(), detail=detail)
        except Exception as e:
            return name, dict(url=url, status='ERROR',error=repr(e))
    receipts = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch,i) for i in urls.items()]):
            name,row=future.result();receipts[name]=row
            print(json.dumps(dict(source=name,**row)),flush=True)
    receipt = dict(checked_utc=datetime.now(timezone.utc).isoformat(), sources=receipts,
                   model_training_started=False, RNA_test_outcomes_read=False)
    (output/'discovery.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__': main()
