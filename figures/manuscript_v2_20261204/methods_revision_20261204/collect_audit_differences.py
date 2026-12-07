"""Copy differing existing artifacts into audit output, leaving originals untouched."""
from pathlib import Path
import csv,json,tarfile,subprocess
BASE=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison/results/methods_full_recheck_20261205')
rows=list(csv.DictReader((BASE/'extended_artifact_correspondence.csv').open(encoding='utf-8-sig')))
with tarfile.open('/tmp/vc_different_artifacts_20261205.tar.gz','w:gz') as t:
    for r in rows:
        if r['status']=='DIFFERENT_CONTENT_AT_EXPECTED_PATH':
            t.add(r['remote_path'],arcname=r['local_path'],recursive=False)
inventory={'collected_for_audit_only':True,'lscpu':subprocess.run(['lscpu'],capture_output=True,text=True,check=True).stdout}
(BASE/'hardware_inventory_20261205.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
print('Collected differing originals without changing them.')
