"""New-root paths; historical benchmark is read-only."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
CHECK=ROOT.parent/'candidate_checks_20261204'
REMOTE='/data/gja/virtual_cell_native_completion_20261204'
sys.path.insert(0,str(ROOT.parent/'code'))
if (ROOT.parent/'code/complete_tcdd_ranges.py').exists():
    from complete_tcdd_ranges import connect,execute

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')

def read(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as source:return dict(source)
