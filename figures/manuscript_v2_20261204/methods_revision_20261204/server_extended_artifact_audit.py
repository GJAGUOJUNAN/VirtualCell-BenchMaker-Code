"""Compare existing scientific artifacts, allowing collection paths to differ.

Read-only on original research folders. No model imports or inference.
"""
from pathlib import Path
import csv, hashlib, json

OUT=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison/results/methods_full_recheck_20261205')
ROOTS=[Path('/data/gja')/name for name in [
    'virtual_cell_external_validation_20261203',
    'virtual_cell_genetic_followup_20261203',
    'virtual_cell_native_completion_20261204',
    'virtual_cell_independent_validation_20261202',
    'virtual_cell_biological_validation_20261202']]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    inputs=json.loads(Path('/tmp/vc_extended_artifact_index.json').read_text())
    hash_paths={};json_content_paths={}
    for root in ROOTS:
        for p in root.rglob('*'):
            if not p.is_file() or p.suffix not in {'.json','.csv','.py','.npz','.gmt','.gz'}:continue
            relative=p.relative_to(root)
            if any(x in relative.parts for x in ['raw','assets','incoming','cache','__pycache__']):continue
            if p.stat().st_size>20_000_000:continue
            # Binary prediction exports outside the biology profile directory can be large.
            if p.suffix=='.npz' and 'profiles' not in relative.parts:continue
            hash_paths.setdefault(sha(p),[]).append(str(p))
            if p.suffix=='.json':
                try:
                    value=json.loads(p.read_text(encoding='utf-8-sig'))
                    canonical=hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
                    json_content_paths.setdefault(canonical,[]).append(str(p))
                except (ValueError,UnicodeError):pass
    rows=[]
    for r in inputs:
        p=Path(r['remote_path']);exists=p.exists()
        actual=sha(p) if exists else ''
        aliases=hash_paths.get(r['sha256'],[])
        semantic_aliases=json_content_paths.get(r.get('canonical_json_sha256',''),[])
        status=('EXACT_EXPECTED_PATH' if actual==r['sha256'] else
                'EXACT_COLLECTED_COPY_DIFFERENT_PATH' if aliases else
                'IDENTICAL_JSON_CONTENT' if semantic_aliases else
                'DIFFERENT_CONTENT_AT_EXPECTED_PATH' if exists else 'LOCAL_ONLY_NOT_ON_SERVER')
        rows.append(dict(**r,expected_path_exists=exists,actual_expected_path_sha256=actual,
                         status=status,matching_server_paths=json.dumps(aliases or semantic_aliases,ensure_ascii=False)))
    with (OUT/'extended_artifact_correspondence.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    from collections import Counter
    counts=dict(Counter(r['status'] for r in rows))
    summary=dict(artifacts=len(rows),counts=counts,server_hashes_indexed=len(hash_paths),
                 original_files_modified=False,new_model_execution=False)
    (OUT/'extended_artifact_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))

if __name__=='__main__':main()
